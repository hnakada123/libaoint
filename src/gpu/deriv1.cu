// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "deriv1_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDeriv1Tier2Threads = 128;
inline constexpr int kDeriv1SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32.0 KB

bool is_exact_symmetric_host_matrix_d1(const double* D, std::size_t nbf) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

bool host_buffers_overlap_d1(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_shell_block_norms_deriv1_gpu(const ShellBlockNorms& dn)
{
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1: ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    "libaoint::gpu::contract_2body_deriv1: ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

// ---------------------------------------------------------------------------
// Step 1: GPU DSchwarz-`d1` quartet screening kernel over a `(b_bra, b_ket)`
// window. Prunes single-atom quartets and quartets bounded below `0.5 * eff_cutoff`.
// ---------------------------------------------------------------------------
__global__ void deriv1_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_d1,
    double half_eff_cutoff,
    double abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int b_rel = idx / ket_win_count;
    const int k_rel = idx % ket_win_count;
    const int bp_idx = bra_bucket_off + bra_win_begin + b_rel;
    const int kp_idx = ket_bucket_off + ket_win_begin + k_rel;

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    if (ai >= 0 &&
        ai == shells[bp.j].atom &&
        ai == shells[kp.i].atom &&
        ai == shells[kp.j].atom) {
        return;
    }

    if (use_schwarz_d1 && half_eff_cutoff > 0.0) {
        const double bra_e_max = gpu_energy_bra_bound(
            bp.i, bp.j, nshells, pair_l1, row_l1_max, global_l1_max,
            abs_j_scale, abs_k_scale);
        if (!(bra_e_max > 0.0)) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * abs_ps * bra_e_max < half_eff_cutoff) return;
    }

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (!(l1_bnd > 0.0)) return;

    if (use_schwarz_d1 && half_eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * abs_ps * l1_bnd < half_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

// ---------------------------------------------------------------------------
// Block-parallel transposed single-axis `GpuAxisMode` (`dim_out`) ->
// `xl_cartesian` (`dim_cart`) transformation for `W -> T^T W`.
// ---------------------------------------------------------------------------
__device__ void transform_deriv1_axis_transpose_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst)
{
    const int dim_cart = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_cart * inner;
        for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += kDeriv1Tier2Threads) {
            const int c = (idx / inner) % dim_cart;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    // Disjoint `(o, in)` slice assignment across threads: zero atomics, zero races.
    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int num_slices = outer * inner;
    for (int slice = static_cast<int>(threadIdx.x);
         slice < num_slices;
         slice += kDeriv1Tier2Threads) {
        const int o = slice / inner;
        const int in = slice % inner;
        const double* s_blk = src + o * dim_out * inner;
        double* d_blk = dst + o * dim_cart * inner;

        for (int c = 0; c < dim_cart; ++c) {
            d_blk[c * inner + in] = 0.0;
        }
        for (int r = 0; r < dim_out; ++r) {
            const double sr = scale * s_blk[r * inner + in];
            if (sr == 0.0) continue;
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            for (int p = p0; p < p1; ++p) {
                const int col = csr.cols[p];
                d_blk[col * inner + in] = std::fma(csr.vals[p], sr, d_blk[col * inner + in]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Step 2a: Tier-1 Low-L (`L_total <= 3`, `ncart_4 <= 27`, `vrr_vol <= 36`)
// 1-thread-per-quartet Direct Rys `d1` contraction kernel.
// ---------------------------------------------------------------------------
__global__ void deriv1_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *d_num_tasks) return;

    const QuartetTask qt = tasks[tid];
    double w_buf0[27];
    double w_buf1[27];
    double vrr_buf[3 * 36];

    evaluate_and_contract_deriv1_serial_device(
        shell_pairs[qt.bra_pair_idx],
        shell_pairs[qt.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, natoms, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale,
        w_buf0, w_buf1, vrr_buf, d_grad);
}

// ---------------------------------------------------------------------------
// Step 2b: Tier-2 (`L_total > 3`, `l <= 5` `h` shells) 1-block-per-quartet
// cooperative transposed-weight Direct Rys `d1` contraction kernel.
// Static shared memory: `(3*1365 + 40 + 44)*8 + 8` = 32.7 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ void deriv1_tier2_block_rys_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    std::size_t cart_stride,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    double* __restrict__ d_vrr_scratch,
    double* __restrict__ d_grad)
{
    __shared__ double s_vrr[3 * kDeriv1SharedVrrMaxAxis];
    __shared__ double s_warp_red[4][10];
    __shared__ double s_t2[22];
    __shared__ double s_pw[22];
    __shared__ int s_total_roots;
    __shared__ int s_skip_quartet;

    const unsigned int n_tasks = *d_num_tasks;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp_id = static_cast<int>(threadIdx.x >> 5u);

    double* buf0 = d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* buf1 = d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
            atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
            continue;
        }

        const int l_arr[4] = {si.l, sj.l, sk.l, sl.l};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        // 1. Build quartet energy weights `W` (`[dim_i, dim_j, dim_k, dim_l]`) in `buf0`
        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int total_out = d0 * d123;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double my_w_l1 = 0.0;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < total_out;
             idx += kDeriv1Tier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;

            const double w = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                off_i + static_cast<std::size_t>(a),
                off_j + static_cast<std::size_t>(b),
                off_k + static_cast<std::size_t>(c),
                off_l + static_cast<std::size_t>(d),
                D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
            buf0[idx] = w;
            my_w_l1 += std::abs(w);
        }

        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (lane == 0) s_warp_red[warp_id][0] = my_w_l1;
        __syncthreads();

        if (threadIdx.x == 0) {
            const double w_l1 =
                s_warp_red[0][0] + s_warp_red[1][0] + s_warp_red[2][0] + s_warp_red[3][0];
            s_skip_quartet = !(w_l1 > 0.0) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip_quartet != 0) continue;

        // 2. Transposed 4-axis transformation `W -> W_cart = prescale * (T^T W)`
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };
        int dims[4] = {d0, d1, d2, d3};
        double* cur = buf0;
        double* nxt = buf1;
        bool scaled = false;

        for (int ax = 3; ax >= 0; --ax) {
            const int l_ax = l_arr[ax];
            const GpuAxisMode mode = m_arr[ax];
            if (l_ax == 0 || mode == GpuAxisMode::xl_cartesian ||
                (l_ax == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                continue;
            }
            int outer = 1, inner = 1;
            for (int q = 0; q < ax; ++q) outer *= dims[q];
            for (int q = ax + 1; q < 4; ++q) inner *= dims[q];
            transform_deriv1_axis_transpose_block_device(
                l_ax, mode, outer, inner, scaled ? 1.0 : prescale,
                *tables.fused_xform, cur, nxt);
            __syncthreads();
            dims[ax] = gpu_ncart(l_ax);
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        const int na = gpu_ncart(si.l);
        const int nb = gpu_ncart(sj.l);
        const int nc = gpu_ncart(sk.l);
        const int nd = gpu_ncart(sl.l);
        const int ncd = nc * nd;
        const int nbcd = nb * ncd;
        const int ncart4 = na * nbcd;

        if (!scaled && prescale != 1.0) {
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < ncart4;
                 idx += kDeriv1Tier2Threads) {
                cur[idx] *= prescale;
            }
            __syncthreads();
        }
        const double* w_cart = cur;

        // 3. Direct Rys `d1` contraction directly against `w_cart`
        const int la_ext = si.l + static_cast<int>(plan.ext_pos[0]);
        const int lb_ext = sj.l + static_cast<int>(plan.ext_pos[1]);
        const int lc_ext = sk.l + static_cast<int>(plan.ext_pos[2]);
        const int ld_ext = sl.l + static_cast<int>(plan.ext_pos[3]);

        const int s_j = la_ext + 1;
        const int s_k = (lb_ext + 1) * s_j;
        const int s_l = (lc_ext + 1) * s_k;
        const int vrr_vol = (ld_ext + 1) * s_l;  // <= 7*7*7*6 = 2058
        const int step_pos[4] = {1, s_j, s_k, s_l};

        double* vrr_base =
            (vrr_vol <= kDeriv1SharedVrrMaxAxis)
                ? s_vrr
                : (d_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * (3u * 2058u));
        double* vrr_x = vrr_base;
        double* vrr_y = vrr_base + vrr_vol;
        double* vrr_z = vrr_base + 2 * vrr_vol;

        const int nroots = (si.l + sj.l + sk.l + sl.l + 1) / 2 + 1;
        double my_acc[3][3]{};

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[4] = {
                    bp.two_alpha_a, bp.two_alpha_b,
                    kp.two_alpha_a, kp.two_alpha_b,
                };

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (threadIdx.x == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int tot_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (threadIdx.x < 3) {
                        const int ax = static_cast<int>(threadIdx.x);
                        double* dst_vrr = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            la_ext, lb_ext, lc_ext, ld_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart4;
                         idx += kDeriv1Tier2Threads) {
                        const double wv = w_cart[idx];
                        if (wv == 0.0) continue;

                        const int ia = idx / nbcd;
                        const int rem1 = idx % nbcd;
                        const int ib_c = rem1 / ncd;
                        const int rem2 = rem1 % ncd;
                        const int ic = rem2 / nd;
                        const int id = rem2 % nd;

                        const GpuCcaComp ca = gpu_cca_component(si.l, ia);
                        const GpuCcaComp cb = gpu_cca_component(sj.l, ib_c);
                        const GpuCcaComp cc = gpu_cca_component(sk.l, ic);
                        const GpuCcaComp cd = gpu_cca_component(sl.l, id);

                        const int ex = cd.lx * s_l + cc.lx * s_k + cb.lx * s_j + ca.lx;
                        const int ey = cd.ly * s_l + cc.ly * s_k + cb.ly * s_j + ca.ly;
                        const int ez = cd.lz * s_l + cc.lz * s_k + cb.lz * s_j + ca.lz;
                        const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                        const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                        const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                        const double ix0 = vrr_x[ex];
                        const double iy0 = vrr_y[ey];
                        const double iz0 = vrr_z[ez];

                        for (int m = 0; m < plan.n_act_pos; ++m) {
                            const int pos = plan.act_pos[m];
                            const int slot = plan.act_slot[m];
                            const int st = step_pos[pos];
                            const double ta = two_a[pos];

                            double dx = ta * vrr_x[ex + st];
                            if (pw_x[pos] > 0) {
                                dx -= static_cast<double>(pw_x[pos]) * vrr_x[ex - st];
                            }
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[pos] > 0) {
                                dy -= static_cast<double>(pw_y[pos]) * vrr_y[ey - st];
                            }
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[pos] > 0) {
                                dz -= static_cast<double>(pw_z[pos]) * vrr_z[ez - st];
                            }

                            my_acc[slot][0] = std::fma(wv, (dx * iy0) * iz0, my_acc[slot][0]);
                            my_acc[slot][1] = std::fma(wv, (ix0 * dy) * iz0, my_acc[slot][1]);
                            my_acc[slot][2] = std::fma(wv, (ix0 * iy0) * dz, my_acc[slot][2]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // 4. Block-reduce `my_acc[3][3]`, recover `skipped_group`, and atomicAdd to `d_grad`
        for (int s = 0; s < 3; ++s) {
            for (int ax = 0; ax < 3; ++ax) {
                const double v = warp_reduce_sum_f64(my_acc[s][ax]);
                if (lane == 0) s_warp_red[warp_id][3 * s + ax] = v;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            double block_acc[3][3]{};
            for (int s = 0; s < 3; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const int idx = 3 * s + ax;
                    block_acc[s][ax] =
                        s_warp_red[0][idx] + s_warp_red[1][idx] +
                        s_warp_red[2][idx] + s_warp_red[3][idx];
                }
            }
            finalize_and_scatter_quartet_deriv1_device(plan, block_acc, natoms, d_grad);
        }
        __syncthreads();
    }
}

}  // namespace

}  // namespace detail

void contract_2body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv1_range(
        ev, 0u, ev.num_bra_pairs(), D, grad_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void contract_2body_deriv1_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            "libaoint::gpu::contract_2body_deriv1: requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            "libaoint::gpu::contract_2body_deriv1: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1: cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            "libaoint::gpu::contract_2body_deriv1: bra pair range exceeds [0, num_bra_pairs()]");
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            ::libaoint::contract_2body_deriv1_range(
                ev, bra_pair_begin, bra_pair_end, D, grad_out,
                ws_impl.cpu_fallback_ws, j_scale, k_scale, cutoff, dnorms);
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::contract_2body_deriv1: only Coulomb and range-separated Coulomb "
            "operators (coulomb, erf_coulomb, erfc_coulomb, erfx_coulomb) are supported on GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    const int natoms = basis.natoms();
    if (natoms <= 0) return;
    const auto u_natoms = static_cast<std::size_t>(natoms);
    if (u_natoms > std::numeric_limits<std::size_t>::max() / 3u) {
        throw std::overflow_error(
            "libaoint::gpu::contract_2body_deriv1: gradient buffer size overflow");
    }
    const std::size_t ncoord_tot = 3u * u_natoms;
    if (grad_out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1: null grad_out buffer");
    }

    const std::size_t nbf = basis.nbf();
    if (nbf != 0 && nbf > std::numeric_limits<std::size_t>::max() / nbf) {
        throw std::overflow_error(
            "libaoint::gpu::contract_2body_deriv1: density matrix size overflow");
    }
    const std::size_t mat_elems = nbf * nbf;
    if (nbf > 0) {
        if (D == nullptr) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_2body_deriv1: null density matrix");
        }
        if (detail::host_buffers_overlap_d1(D, mat_elems, grad_out, ncoord_tot)) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_2body_deriv1: D and grad_out buffers must not overlap");
        }
    }

    std::fill_n(grad_out, ncoord_tot, 0.0);
    if (nbf == 0) return;
    if (zero_op || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const bool d_is_sym = detail::is_exact_symmetric_host_matrix_d1(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dn_ptr->nshells != nsh ||
            dn_ptr->nbf != nbf ||
            dn_ptr->pair_max.size() != n * n ||
            dn_ptr->pair_l1.size() != n * n ||
            dn_ptr->row_max.size() != n ||
            dn_ptr->row_l1_max.size() != n) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_2body_deriv1: ShellBlockNorms dimension mismatch");
        }
        detail::validate_shell_block_norms_deriv1_gpu(*dn_ptr);
    } else {
        local_dn = compute_shell_block_norms(basis, D);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));

    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_pair_max.upload(dn.pair_l1.data(), dn.pair_l1.size(), stream);
    ws_impl.d_row_max.upload(dn.row_l1_max.data(), dn.row_l1_max.size(), stream);
    ws_impl.d_grad.zero(ncoord_tot, stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::size_t tier2_cart_stride = 0;
    bool need_global_vrr = false;
    if (bcache.max_l >= 1 && (4 * bcache.max_l) > 3) {
        const int max_nc = detail::gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        ws_impl.d_block_cart_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        ws_impl.d_block_xform_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        // Max extended 1D VRR axis volume (<= 3 centers extended by +1):
        // `(max_l + 2)^3 * (max_l + 1)` (2058 for `max_l == 5`).
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > detail::kDeriv1SharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(max_tier2_blocks * 3u * 2058u);
        }
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double half_eff_cutoff = 0.5 * eff_cutoff;
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);
    const double max_global_efac = dn.global_energy_factor(j_scale, k_scale);

    for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (detail::kGpuMaxL + 1);
        const int lb = b_bra % (detail::kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
        const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];

            if (use_schwarz_d1) {
                const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);
                if (bkt_max_d1 * abs_ps * max_global_efac < half_eff_cutoff) {
                    continue;
                }
            }

            const int lc = b_ket / (detail::kGpuMaxL + 1);
            const int ld = b_ket % (detail::kGpuMaxL + 1);
            const int l_total = la + lb + lc + ld;

            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                const int k_cnt = std::min(ket_step, n_ket - k_win);
                for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                    const int b_cnt = std::min(bra_step, n_bra - b_win);
                    const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                    ws_impl.d_task_count.zero(1u, stream);
                    {
                        constexpr unsigned int kScrThreads = 256u;
                        const unsigned int scr_blocks =
                            (window_pairs + kScrThreads - 1u) / kScrThreads;
                        detail::deriv1_screen_bucket_window_kernel<<<
                            scr_blocks, kScrThreads, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bra_off, b_win, b_cnt,
                            ket_off, k_win, k_cnt,
                            bra_pair_begin, bra_pair_end,
                            bcache.nshells,
                            ws_impl.d_pair_max.data(),
                            ws_impl.d_row_max.data(),
                            dn.global_l1_max,
                            abs_j, abs_k,
                            use_schwarz_d1, half_eff_cutoff, abs_ps,
                            ket_s0, ket_s1,
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    if (l_total <= 3) {
                        constexpr unsigned int kT1Threads = 128u;
                        const unsigned int blocks =
                            (window_pairs + kT1Threads - 1u) / kT1Threads;
                        if (blocks > 0) {
                            detail::deriv1_tier1_kernel<<<blocks, kT1Threads, 0, stream>>>(
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                ws_impl.d_D.data(), d_is_sym, nullptr, true,
                                j_scale, k_scale,
                                ws_impl.d_grad.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    } else {
                        const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                        if (blocks > 0) {
                            detail::deriv1_tier2_block_rys_kernel<<<
                                blocks, detail::kDeriv1Tier2Threads, 0, stream>>>(
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                ws_impl.d_D.data(), d_is_sym, nullptr, true,
                                j_scale, k_scale,
                                tier2_cart_stride,
                                ws_impl.d_block_cart_scratch.data(),
                                ws_impl.d_block_xform_scratch.data(),
                                need_global_vrr ? ws_impl.d_block_vrr_scratch.data() : nullptr,
                                ws_impl.d_grad.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        }
    }

    ws_impl.d_grad.download(grad_out, ncoord_tot, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void contract_2body_deriv1_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    contract_2body_deriv1_uhf_range(
        ev, 0u, ev.num_bra_pairs(),
        D_alpha, D_beta, grad_out, ws,
        j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void contract_2body_deriv1_uhf_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            "libaoint::gpu::contract_2body_deriv1_uhf: requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            "libaoint::gpu::contract_2body_deriv1_uhf: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1_uhf: j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1_uhf: cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            "libaoint::gpu::contract_2body_deriv1_uhf: bra pair range exceeds [0, num_bra_pairs()]");
    }

    const int natoms = basis.natoms();
    const std::size_t nbf = basis.nbf();
    if (nbf != 0 && nbf > std::numeric_limits<std::size_t>::max() / nbf) {
        throw std::overflow_error(
            "libaoint::gpu::contract_2body_deriv1_uhf: density matrix size overflow");
    }
    const std::size_t mat_elems = nbf * nbf;
    if (mat_elems > std::numeric_limits<std::size_t>::max() / 2u) {
        throw std::overflow_error(
            "libaoint::gpu::contract_2body_deriv1_uhf: spin density buffer size overflow");
    }

    auto validate_dn_ptr = [&](const ShellBlockNorms* dn_ptr) {
        if (dn_ptr == nullptr) return;
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dn_ptr->nshells != nsh ||
            dn_ptr->nbf != nbf ||
            dn_ptr->pair_max.size() != n * n ||
            dn_ptr->pair_l1.size() != n * n ||
            dn_ptr->row_max.size() != n ||
            dn_ptr->row_l1_max.size() != n) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_2body_deriv1_uhf: ShellBlockNorms dimension mismatch");
        }
        detail::validate_shell_block_norms_deriv1_gpu(*dn_ptr);
    };
    validate_dn_ptr(dnorms_alpha);
    validate_dn_ptr(dnorms_beta);

    std::size_t ncoord_tot = 0;
    if (natoms > 0) {
        const auto u_natoms = static_cast<std::size_t>(natoms);
        if (u_natoms > std::numeric_limits<std::size_t>::max() / 3u) {
            throw std::overflow_error(
                "libaoint::gpu::contract_2body_deriv1_uhf: gradient buffer size overflow");
        }
        ncoord_tot = 3u * u_natoms;
        if (grad_out == nullptr) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_2body_deriv1_uhf: null grad_out buffer");
        }
        if (nbf > 0) {
            if (D_alpha == nullptr || D_beta == nullptr) {
                throw std::invalid_argument(
                    "libaoint::gpu::contract_2body_deriv1_uhf: null spin density matrix");
            }
            if (detail::host_buffers_overlap_d1(D_alpha, mat_elems, grad_out, ncoord_tot) ||
                detail::host_buffers_overlap_d1(D_beta, mat_elems, grad_out, ncoord_tot)) {
                throw std::invalid_argument(
                    "libaoint::gpu::contract_2body_deriv1_uhf: D_alpha/D_beta and grad_out must not overlap");
            }
        }
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            if (natoms <= 0) return;
            std::fill_n(grad_out, ncoord_tot, 0.0);
            if (nbf == 0 || zero_op || (j_scale == 0.0 && k_scale == 0.0) ||
                bra_pair_begin == bra_pair_end) {
                return;
            }
            if (j_scale != 0.0) {
                std::vector<double> d_tot(mat_elems, 0.0);
                for (std::size_t p = 0; p < mat_elems; ++p) {
                    d_tot[p] = D_alpha[p] + D_beta[p];
                }
                ::libaoint::contract_2body_deriv1_range(
                    ev, bra_pair_begin, bra_pair_end,
                    d_tot.data(), grad_out,
                    ws_impl.cpu_fallback_ws, j_scale, 0.0, cutoff, nullptr);
            }
            if (k_scale != 0.0) {
                std::vector<double> tmp(ncoord_tot, 0.0);
                ::libaoint::contract_2body_deriv1_range(
                    ev, bra_pair_begin, bra_pair_end,
                    D_alpha, tmp.data(),
                    ws_impl.cpu_fallback_ws, 0.0, k_scale, cutoff, dnorms_alpha);
                for (std::size_t c = 0; c < ncoord_tot; ++c) grad_out[c] += tmp[c];

                ::libaoint::contract_2body_deriv1_range(
                    ev, bra_pair_begin, bra_pair_end,
                    D_beta, tmp.data(),
                    ws_impl.cpu_fallback_ws, 0.0, k_scale, cutoff, dnorms_beta);
                for (std::size_t c = 0; c < ncoord_tot; ++c) grad_out[c] += tmp[c];
            }
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::contract_2body_deriv1_uhf: only Coulomb and range-separated Coulomb "
            "operators (coulomb, erf_coulomb, erfc_coulomb, erfx_coulomb) are supported on GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (natoms <= 0) return;
    std::fill_n(grad_out, ncoord_tot, 0.0);
    if (nbf == 0) return;
    if (zero_op || (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const bool da_is_sym = detail::is_exact_symmetric_host_matrix_d1(D_alpha, nbf);
    const bool db_is_sym =
        (D_beta == D_alpha) ? da_is_sym : detail::is_exact_symmetric_host_matrix_d1(D_beta, nbf);

    ShellBlockNorms local_dn_a;
    ShellBlockNorms local_dn_b;
    const ShellBlockNorms& dn_a =
        (dnorms_alpha != nullptr) ? *dnorms_alpha
                                  : (local_dn_a = compute_shell_block_norms(basis, D_alpha));
    const ShellBlockNorms& dn_b =
        (dnorms_beta != nullptr) ? *dnorms_beta
                                 : ((D_beta == D_alpha)
                                        ? dn_a
                                        : (local_dn_b = compute_shell_block_norms(basis, D_beta)));

    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    ShellBlockNorms dn;
    dn.nshells = nsh;
    dn.nbf = nbf;
    dn.pair_max.resize(n * n);
    dn.pair_l1.resize(n * n);
    dn.row_max.assign(n, 0.0);
    dn.row_l1_max.assign(n, 0.0);
    dn.global_max = 0.0;
    dn.global_l1_max = 0.0;
    for (std::size_t idx = 0; idx < n * n; ++idx) {
        dn.pair_max[idx] = dn_a.pair_max[idx] + dn_b.pair_max[idx];
        dn.pair_l1[idx] = dn_a.pair_l1[idx] + dn_b.pair_l1[idx];
        if (!std::isfinite(dn.pair_max[idx]) || !std::isfinite(dn.pair_l1[idx])) {
            throw std::overflow_error(
                "libaoint::gpu::contract_2body_deriv1_uhf: envelope ShellBlockNorms overflowed");
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double rmax = 0.0;
        double rl1 = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            rmax = std::max(rmax, dn.pair_max[i * n + j]);
            rl1 = std::max(rl1, dn.pair_l1[i * n + j]);
        }
        dn.row_max[i] = rmax;
        dn.row_l1_max[i] = rl1;
        dn.global_max = std::max(dn.global_max, rmax);
        dn.global_l1_max = std::max(dn.global_l1_max, rl1);
    }
    if (!(dn.global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));

    ws_impl.d_D.ensure(2u * mat_elems);
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        ws_impl.d_D.data(), D_alpha, mat_elems * sizeof(double),
        cudaMemcpyHostToDevice, stream));
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        ws_impl.d_D.data() + mat_elems, D_beta, mat_elems * sizeof(double),
        cudaMemcpyHostToDevice, stream));

    const double* d_Da_ptr = ws_impl.d_D.data();
    const double* d_Db_ptr = ws_impl.d_D.data() + mat_elems;

    ws_impl.d_pair_max.upload(dn.pair_l1.data(), dn.pair_l1.size(), stream);
    ws_impl.d_row_max.upload(dn.row_l1_max.data(), dn.row_l1_max.size(), stream);
    ws_impl.d_grad.zero(ncoord_tot, stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::size_t tier2_cart_stride = 0;
    bool need_global_vrr = false;
    if (bcache.max_l >= 1 && (4 * bcache.max_l) > 3) {
        const int max_nc = detail::gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        ws_impl.d_block_cart_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        ws_impl.d_block_xform_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > detail::kDeriv1SharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(max_tier2_blocks * 3u * 2058u);
        }
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double half_eff_cutoff = 0.5 * eff_cutoff;
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);
    const double max_global_efac = dn.global_energy_factor(j_scale, k_scale);

    for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (detail::kGpuMaxL + 1);
        const int lb = b_bra % (detail::kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
        const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];

            if (use_schwarz_d1) {
                const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);
                if (bkt_max_d1 * abs_ps * max_global_efac < half_eff_cutoff) {
                    continue;
                }
            }

            const int lc = b_ket / (detail::kGpuMaxL + 1);
            const int ld = b_ket % (detail::kGpuMaxL + 1);
            const int l_total = la + lb + lc + ld;

            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                const int k_cnt = std::min(ket_step, n_ket - k_win);
                for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                    const int b_cnt = std::min(bra_step, n_bra - b_win);
                    const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                    ws_impl.d_task_count.zero(1u, stream);
                    {
                        constexpr unsigned int kScrThreads = 256u;
                        const unsigned int scr_blocks =
                            (window_pairs + kScrThreads - 1u) / kScrThreads;
                        detail::deriv1_screen_bucket_window_kernel<<<
                            scr_blocks, kScrThreads, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bra_off, b_win, b_cnt,
                            ket_off, k_win, k_cnt,
                            bra_pair_begin, bra_pair_end,
                            bcache.nshells,
                            ws_impl.d_pair_max.data(),
                            ws_impl.d_row_max.data(),
                            dn.global_l1_max,
                            abs_j, abs_k,
                            use_schwarz_d1, half_eff_cutoff, abs_ps,
                            ket_s0, ket_s1,
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    if (l_total <= 3) {
                        constexpr unsigned int kT1Threads = 128u;
                        const unsigned int blocks =
                            (window_pairs + kT1Threads - 1u) / kT1Threads;
                        if (blocks > 0) {
                            detail::deriv1_tier1_kernel<<<blocks, kT1Threads, 0, stream>>>(
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                d_Da_ptr, da_is_sym, d_Db_ptr, db_is_sym,
                                j_scale, k_scale,
                                ws_impl.d_grad.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    } else {
                        const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                        if (blocks > 0) {
                            detail::deriv1_tier2_block_rys_kernel<<<
                                blocks, detail::kDeriv1Tier2Threads, 0, stream>>>(
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                d_Da_ptr, da_is_sym, d_Db_ptr, db_is_sym,
                                j_scale, k_scale,
                                tier2_cart_stride,
                                ws_impl.d_block_cart_scratch.data(),
                                ws_impl.d_block_xform_scratch.data(),
                                need_global_vrr ? ws_impl.d_block_vrr_scratch.data() : nullptr,
                                ws_impl.d_grad.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        }
    }

    ws_impl.d_grad.download(grad_out, ncoord_tot, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace libaoint::gpu
