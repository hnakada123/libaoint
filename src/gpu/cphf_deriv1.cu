// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for CPHF / CPKS 4-centre 2-electron skeleton Coulomb and
// Exchange 1st nuclear derivative AO matrices (`gpu::contract_fock_deriv1*`,
// `BraKet::xx_xx`, `deriv_order == 1`, `l <= 5`).

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "cphf_deriv1_kernels.cuh"
#include "deriv_hermite_common.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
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

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 1: DSchwarz-`d1` + coordinate-window quartet screening
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double third_eff_cutoff,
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
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai >= 0 && ai == aj && ai == ak && ai == al) return;

    const int atoms[4] = {ai, aj, ak, al};
    bool any_in_win = false;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto c_lo = static_cast<std::size_t>(3 * a);
            const auto c_hi = c_lo + 3u;
            if (c_hi > sub_c0 && c_lo < sub_c1) {
                any_in_win = true;
                break;
            }
        }
    }
    if (!any_in_win) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * abs_ps * bra_d_max < third_eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * abs_ps * dfac < third_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 5: Tier-1 (`L_total <= 2`, 1 thread = 1 quartet)
// `ncart_4 <= 9`, `vrr_vol <= 24`, static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    double cart_loc[9 * 9];
    double xform_loc[2 * 9];
    double vrr_loc[3 * 24];

    const QuartetTask task = tasks[tid];
    eval_and_scatter_fock_deriv1_quartet_batch_serial_device(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, sub_c0, sub_c1,
        ndens, D_batch, d_sym_flags, single_d_is_sym,
        cart_loc, xform_loc, vrr_loc,
        J_sub_out, K_sub_out);
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 6: Tier-2 (`L_total > 2, l <= 5`, 1 block = 1 quartet)
// Static shared memory: `3 * 1365 * 8 + 44 * 8 + 4` = 33,116 B (32.34 KB < 48 KB).
// ---------------------------------------------------------------------------
__device__ void scatter_fock_deriv1_ao_block_128_device(
    const GpuShellData& si,
    const GpuShellData& sj,
    const GpuShellData& sk,
    const GpuShellData& sl,
    double scale,
    std::size_t nbf,
    const double* __restrict__ ao_tensor,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ s_j_ab,
    double* __restrict__ J_plane,
    double* __restrict__ K_plane) noexcept
{
    const int d0 = si.dim_out;
    const int d1 = sj.dim_out;
    const int d2 = sk.dim_out;
    const int d3 = sl.dim_out;
    const int out_ab = d0 * d1;
    const int out_cd = d2 * d3;
    const int total_out = out_ab * out_cd;

    const auto off_i = static_cast<std::size_t>(si.bf_offset);
    const auto off_j = static_cast<std::size_t>(sj.bf_offset);
    const auto off_k = static_cast<std::size_t>(sk.bf_offset);
    const auto off_l = static_cast<std::size_t>(sl.bf_offset);

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            s_j_ab[ab] = 0.0;
        }
    }
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kCphfFockTier2Threads) {
        const double g = scale * ao_tensor[idx];
        if (g == 0.0) continue;

        const int ab = idx / out_cd;
        const int cd = idx % out_cd;
        const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
        const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
        const std::size_t kap = off_k + static_cast<std::size_t>(cd / d3);
        const std::size_t lam = off_l + static_cast<std::size_t>(cd % d3);

        if (J_plane != nullptr) {
            const double d_ij_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                         : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
            const double d_kl_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                         : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
            gpu_atomic_add_f64(s_j_ab + ab, g * d_kl_sum);
            gpu_atomic_add_f64(J_plane + kap * nbf + lam, g * d_ij_sum);
        }

        if (K_plane != nullptr) {
            gpu_atomic_add_f64(K_plane + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
            gpu_atomic_add_f64(K_plane + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
            gpu_atomic_add_f64(K_plane + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
            gpu_atomic_add_f64(K_plane + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
            if (!d_is_sym) {
                gpu_atomic_add_f64(K_plane + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
                gpu_atomic_add_f64(K_plane + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
                gpu_atomic_add_f64(K_plane + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
                gpu_atomic_add_f64(K_plane + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
            }
        }
    }
    __syncthreads();

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            const double v = s_j_ab[ab];
            if (v != 0.0) {
                const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
                const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
                gpu_atomic_add_f64(J_plane + mu * nbf + nu, v);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kCphfFockTier2Threads) void fock_deriv1_tier2_kernel(
    int la, int lb, int lc, int ld,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    std::size_t block_cart_stride,
    std::size_t block_xform_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch)
{
    __shared__ double s_vrr[3 * kCphfFockSharedVrrMaxAxis];
    __shared__ double s_t2[2 * 11];
    __shared__ double s_pw[2 * 11];
    __shared__ int s_total_roots;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nCD = nc * nd;
    const int nBCD = nb * nCD;
    const int ncart_4 = na * nBCD;
    const int nroots = (la + lb + lc + ld + 1) / 2 + 1;
    const std::size_t mat_elems = nbf * nbf;

    double* block_cart =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* block_xform =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_xform_stride;
    double* xform_tmp = block_xform;
    double* ao_skip = block_xform + ncart_4;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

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

        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool need_skip[3]{false, false, false};
        bool scatter_kept[3][3]{};
        bool need_ao_kept[3][3]{};
        bool any_axis_needed = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (skip_atom >= 0) {
                const auto xs = static_cast<std::size_t>(3 * skip_atom + ax);
                need_skip[ax] = (xs >= sub_c0 && xs < sub_c1);
            }
            for (int s = 0; s < n_kept; ++s) {
                if (atom_of_slot[s] >= 0) {
                    const auto xk = static_cast<std::size_t>(3 * atom_of_slot[s] + ax);
                    scatter_kept[s][ax] = (xk >= sub_c0 && xk < sub_c1);
                }
                need_ao_kept[s][ax] = scatter_kept[s][ax] || need_skip[ax];
                if (need_ao_kept[s][ax]) any_axis_needed = true;
            }
        }
        if (!any_axis_needed) continue;

        const int la_ext = la + static_cast<int>(plan.ext_pos[0]);
        const int lb_ext = lb + static_cast<int>(plan.ext_pos[1]);
        const int lc_ext = lc + static_cast<int>(plan.ext_pos[2]);
        const int ld_ext = ld + static_cast<int>(plan.ext_pos[3]);

        const int s_j = la_ext + 1;
        const int s_k = (lb_ext + 1) * s_j;
        const int s_l = (lc_ext + 1) * s_k;
        const int vrr_vol = (ld_ext + 1) * s_l;
        const int step_pos[4] = {1, s_j, s_k, s_l};

        double* vrr_base =
            (vrr_vol <= kCphfFockSharedVrrMaxAxis)
                ? s_vrr
                : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
        double* vrr_x = vrr_base;
        double* vrr_y = vrr_base + vrr_vol;
        double* vrr_z = vrr_base + 2 * vrr_vol;

        const int cart_kept_elems = 3 * n_kept * ncart_4;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < cart_kept_elems;
             idx += kCphfFockTier2Threads) {
            block_cart[idx] = 0.0;
        }
        __syncthreads();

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
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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

                for (int r = 0; r < total_roots; ++r) {
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            la_ext, lb_ext, lc_ext, ld_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int out_idx = static_cast<int>(threadIdx.x);
                         out_idx < ncart_4;
                         out_idx += kCphfFockTier2Threads) {
                        const int ia = out_idx / nBCD;
                        const int rem1 = out_idx % nBCD;
                        const int ib_c = rem1 / nCD;
                        const int rem2 = rem1 % nCD;
                        const int ic = rem2 / nd;
                        const int id = rem2 % nd;

                        const GpuCcaComp ca = gpu_cca_component(la, ia);
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        const GpuCcaComp cc = gpu_cca_component(lc, ic);
                        const GpuCcaComp cd = gpu_cca_component(ld, id);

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
                            if (pw_x[pos] > 0) dx -= static_cast<double>(pw_x[pos]) * vrr_x[ex - st];
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[pos] > 0) dy -= static_cast<double>(pw_y[pos]) * vrr_y[ey - st];
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[pos] > 0) dz -= static_cast<double>(pw_z[pos]) * vrr_z[ez - st];

                            double* b_x = block_cart + (3 * slot + 0) * ncart_4;
                            double* b_y = block_cart + (3 * slot + 1) * ncart_4;
                            double* b_z = block_cart + (3 * slot + 2) * ncart_4;
                            b_x[out_idx] = std::fma(dx * iy0, iz0, b_x[out_idx]);
                            b_y[out_idx] = std::fma(ix0 * dy, iz0, b_y[out_idx]);
                            b_z[out_idx] = std::fma(ix0 * iy0, dz, b_z[out_idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const int total_out = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };

        for (int ax = 0; ax < 3; ++ax) {
            if (need_skip[ax]) {
                for (int m = static_cast<int>(threadIdx.x);
                     m < total_out;
                     m += kCphfFockTier2Threads) {
                    ao_skip[m] = 0.0;
                }
                __syncthreads();
            }

            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;

                const double* cur = block_transform_naxis_scaled_device<4>(
                    l_arr, m_arr, 1.0, *tables.fused_xform,
                    block_cart + (3 * s + ax) * ncart_4, xform_tmp);

                if (scatter_kept[s][ax]) {
                    const std::size_t rel_x =
                        static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0;
                    const std::size_t sub_nc = sub_c1 - sub_c0;
                    for (std::size_t dm = 0; dm < ndens; ++dm) {
                        const double* D_dm = D_batch + dm * mat_elems;
                        const bool sym_dm =
                            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
                        const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                        scatter_fock_deriv1_ao_block_128_device(
                            si, sj, sk, sl, scale, nbf, cur, D_dm, sym_dm, s_vrr,
                            (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                            (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
                    }
                }
                if (need_skip[ax]) {
                    for (int m = static_cast<int>(threadIdx.x);
                         m < total_out;
                         m += kCphfFockTier2Threads) {
                        ao_skip[m] -= cur[m];
                    }
                    __syncthreads();
                }
            }

            if (need_skip[ax]) {
                const std::size_t rel_x =
                    static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0;
                const std::size_t sub_nc = sub_c1 - sub_c0;
                for (std::size_t dm = 0; dm < ndens; ++dm) {
                    const double* D_dm = D_batch + dm * mat_elems;
                    const bool sym_dm =
                        (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
                    const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                    scatter_fock_deriv1_ao_block_128_device(
                        si, sj, sk, sl, scale, nbf, ao_skip, D_dm, sym_dm, s_vrr,
                        (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                        (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 4: 128-thread block-cooperative AO-Hermite `fock_deriv1`
// (`la, lb, lc, ld <= 4`, `0 B` global DRAM scratch, factorized `J` & `K`,
// `< 47.2 KB` static shared memory).
// ---------------------------------------------------------------------------
inline constexpr int kCphfHermiteBufCap = 2025;
inline constexpr int kCphfHermiteScratchCap = 1140;  // >= max(nherm(17)=1140, 3*351=1053)

struct CphfPlaneTarget {
    int n = 0;
    int rel_plane[2]{0, 0};
    double scale[2]{0.0, 0.0};
};

__device__ LIBAOINT_GPU_FORCEINLINE void add_cphf_plane_target_device(
    int atom,
    int ax,
    double coeff,
    std::size_t sub_c0,
    std::size_t sub_c1,
    CphfPlaneTarget& tgt) noexcept
{
    if (atom < 0 || coeff == 0.0) return;
    const auto coord = static_cast<std::size_t>(3 * atom + ax);
    if (coord < sub_c0 || coord >= sub_c1) return;
    const int rel = static_cast<int>(coord - sub_c0);
    for (int i = 0; i < tgt.n; ++i) {
        if (tgt.rel_plane[i] == rel) {
            tgt.scale[i] += coeff;
            return;
        }
    }
    if (tgt.n < 2) {
        tgt.rel_plane[tgt.n] = rel;
        tgt.scale[tgt.n] = coeff;
        ++tgt.n;
    }
}

__device__ inline void scatter_cphf_factorized_operator_tile_block_device(
    int tid,
    int op_kind,  // 0..2: CM_x/y/z, 3..5: D1_x/y/z
    const CphfPlaneTarget& tgt,
    int p0,
    int p_cnt,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair& op,
    const double* __restrict__ g_e_out,
    const double* __restrict__ s_e_ax,
    int d1_flag,
    int d2_flag,
    const GpuSmallAxisCsr& s_csr1,
    const GpuSmallAxisCsr& s_csr2,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_S,
    std::size_t nbf,
    std::size_t sub_nc,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_red4) noexcept
{
    if (tgt.n <= 0) return;
    if (tgt.n == 1 && tgt.scale[0] == 0.0) return;
    if (tgt.n == 2 && tgt.scale[0] == 0.0 && tgt.scale[1] == 0.0) return;

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);
    const std::size_t mat_elems = nbf * nbf;

    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;

    double* s_J_out = s_J_acc;
    double* s_J_in = s_J_acc + 225;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const double* Ex = s_e_ax;
    const double* Ey = s_e_ax + kGenHermiteEAxisSize;
    const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        const bool want_j = (J_sub_out != nullptr);
        const bool want_k = (K_sub_out != nullptr);
        const int k_passes = (want_k && !d_is_sym) ? 2 : 1;

        for (int kp = 0; kp < k_passes; ++kp) {
            const bool trD = (kp != 0);
            const bool do_j = want_j && !trD;

            if (do_j) {
                for (int i = tid; i < dim_out; i += 128) s_J_out[i] = 0.0;
                for (int i = tid; i < dim_in; i += 128) s_J_in[i] = 0.0;
            }
            if (want_k) {
                for (int i = tid; i < nK; i += 128) s_K[i] = 0.0;
            }
            __syncthreads();

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (op_kind < 3) {
                    int p_sh = -1;
                    if (op_kind == 0 && tp > 0) p_sh = gpu_hermite_index(tp - 1, up, vp);
                    if (op_kind == 1 && up > 0) p_sh = gpu_hermite_index(tp, up - 1, vp);
                    if (op_kind == 2 && vp > 0) p_sh = gpu_hermite_index(tp, up, vp - 1);
                    if (p_sh < 0) continue;
                    const double* src = g_e_out + p_sh * dim_out;
                    for (int ao = tid; ao < dim_out; ao += 128) s_e_row[ao] = gpu_ldg(src + ao);
                } else {
                    const int dax = op_kind - 3;
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];
                        double sum = 0.0;
                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + (dax == 0 ? 1 : 0) < tp ||
                                    sy + (dax == 1 ? 1 : 0) < up ||
                                    sz + (dax == 2 ? 1 : 0) < vp) {
                                    continue;
                                }
                                const double ex = (dax == 0)
                                    ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false)
                                    : Ex[gen_hermite_e_offset(ix, jx, tp)];
                                if (ex == 0.0) continue;
                                const double ey = (dax == 1)
                                    ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false)
                                    : Ey[gen_hermite_e_offset(iy, jy, up)];
                                if (ey == 0.0) continue;
                                const double ez = (dax == 2)
                                    ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false)
                                    : Ez[gen_hermite_e_offset(iz, jz, vp)];
                                sum = std::fma((v1 * s_csr2.val[p2]) * (ex * ey), ez, sum);
                            }
                        }
                        s_e_row[ao] = pref * sum;
                    }
                }
                __syncthreads();

                const double* s_S_row = s_S + r_p * dim_in;

                if (do_j) {
                    double my_v = 0.0;
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                        const double d_in_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                            : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                        my_v = std::fma(s_S_row[ai], d_in_s, my_v);
                    }
                    double my_u = 0.0;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                        const double d_out_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                            : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                        my_u = std::fma(s_e_row[ao], d_out_s, my_u);
                    }
                    my_v = warp_reduce_sum_f64(my_v);
                    my_u = warp_reduce_sum_f64(my_u);
                    if (lane == 0) {
                        s_red4[wid] = my_v;
                        s_red4[4 + wid] = my_u;
                    }
                    __syncthreads();
                    const double v_tot = s_red4[0] + s_red4[1] + s_red4[2] + s_red4[3];
                    const double u_tot = s_red4[4] + s_red4[5] + s_red4[6] + s_red4[7];
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        s_J_out[ao] = std::fma(s_e_row[ao], v_tot, s_J_out[ao]);
                    }
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        s_J_in[ai] = std::fma(s_S_row[ai], u_tot, s_J_in[ai]);
                    }
                    __syncthreads();
                }

                if (want_k) {
                    for (int idx = tid; idx < nK; idx += 128) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    __syncthreads();

                    for (int idx = tid; idx < nK; idx += 128) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_cb[b], kv);
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_ca[a], kv);
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_db[b], kv);
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_da[a], kv);
                        }
                        s_K[idx] += kv;
                    }
                    __syncthreads();
                }
            }

            for (int ti = 0; ti < tgt.n; ++ti) {
                const double sc = tgt.scale[ti];
                if (sc == 0.0) continue;
                const std::size_t p_off =
                    (dm * sub_nc + static_cast<std::size_t>(tgt.rel_plane[ti])) * mat_elems;
                if (do_j) {
                    double* J = J_sub_out + p_off;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double val = sc * s_J_out[ao];
                        if (val != 0.0) {
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                            gpu_atomic_add_f64(J + mu * nbf + nu, val);
                        }
                    }
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        const double val = sc * s_J_in[ai];
                        if (val != 0.0) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                            gpu_atomic_add_f64(J + kap * nbf + lam, val);
                        }
                    }
                }
                if (want_k) {
                    double* K = K_sub_out + p_off;
                    for (int idx = tid; idx < nK; idx += 128) {
                        const double val = sc * s_K[idx];
                        if (val == 0.0) continue;
                        std::size_t r_o = 0, r_i = 0;
                        if (idx < n_ca) {
                            r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                            r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                            r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                            r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                            r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                        }
                        const std::size_t row = trD ? r_i : r_o;
                        const std::size_t col = trD ? r_o : r_i;
                        gpu_atomic_add_f64(K + row * nbf + col, val);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline void eval_fock_deriv1_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_d1,
    bool diff_second_shell,
    const CphfPlaneTarget cm_tgt[3],
    const CphfPlaneTarget d1_tgt[3],
    std::size_t nbf,
    std::size_t sub_nc,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_G,
    double* __restrict__ s_red8) noexcept
{
    const bool any_cm = (cm_tgt[0].n > 0) || (cm_tgt[1].n > 0) || (cm_tgt[2].n > 0);
    const bool any_d1 = want_d1 && ((d1_tgt[0].n > 0) || (d1_tgt[1].n > 0) || (d1_tgt[2].n > 0));
    if (!any_cm && !any_d1) return;

    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int dim_out = so1.dim_out * so2.dim_out;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    if (any_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kCphfHermiteBufCap / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<128>(
                    tid, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncthreads();
            }

            if (any_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_scratch + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }

            if (any_cm) {
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_cphf_factorized_operator_tile_block_device(
                        tid, ax, cm_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                        J_sub_out, K_sub_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
            if (any_d1) {
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_cphf_factorized_operator_tile_block_device(
                        tid, 3 + ax, d1_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                        J_sub_out, K_sub_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 2) void fock_deriv1_hermite_block_kernel(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
{
    __shared__ double s_S[kCphfHermiteBufCap];
    __shared__ double s_scratch[kCphfHermiteScratchCap];
    __shared__ double s_T[900];
    __shared__ double s_K[900];
    __shared__ double s_e_row[225];
    __shared__ double s_J_acc[450];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_G[20];
    __shared__ double s_red8[8];
    __shared__ CphfPlaneTarget s_cm_tgt[2][3];
    __shared__ CphfPlaneTarget s_d1_tgt[2][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite24, s_tuv);
    }
    __syncthreads();

    const std::size_t sub_nc = sub_c1 - sub_c0;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        int n_passes = 1;
        bool pass_ket_outer[2]{false, true};
        bool pass_want_d1[2]{false, false};
        bool pass_diff2[2]{false, false};

        if (tid == 0) {
            for (int p = 0; p < 2; ++p) {
                for (int ax = 0; ax < 3; ++ax) {
                    s_cm_tgt[p][ax] = CphfPlaneTarget{};
                    s_d1_tgt[p][ax] = CphfPlaneTarget{};
                }
            }
            if (bra_same && ket_same) {
                const bool bra_outer = (bp_entry.nprim_pairs <= kp_entry.nprim_pairs);
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(
                        bra_outer ? atoms[0] : atoms[2], ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(
                        bra_outer ? atoms[2] : atoms[0], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                }
            } else if (!bra_same && ket_same) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(atoms[2], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(a_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else if (bra_same && !ket_same) {
                const int a_diff = diff2_ket ? atoms[3] : atoms[2];
                const int a_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(atoms[0], ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(a_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else if (self_pair) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(a_diff, ax, +(2.0 * scale), sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(a_oth, ax, -(2.0 * scale), sub_c0, sub_c1, s_d1_tgt[0][ax]);
                }
            } else {
                const int b_diff = diff2_bra ? atoms[1] : atoms[0];
                const int b_oth = diff2_bra ? atoms[0] : atoms[1];
                const int k_diff = diff2_ket ? atoms[3] : atoms[2];
                const int k_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_plane_target_device(b_oth, ax, +scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(k_oth, ax, -scale, sub_c0, sub_c1, s_cm_tgt[0][ax]);
                    add_cphf_plane_target_device(b_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(b_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[0][ax]);
                    add_cphf_plane_target_device(k_diff, ax, +scale, sub_c0, sub_c1, s_d1_tgt[1][ax]);
                    add_cphf_plane_target_device(k_oth, ax, -scale, sub_c0, sub_c1, s_d1_tgt[1][ax]);
                }
            }
        }
        __syncthreads();

        if (bra_same && ket_same) {
            pass_ket_outer[0] = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
            pass_want_d1[0] = false;
        } else if (!bra_same && ket_same) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else if (bra_same && !ket_same) {
            pass_ket_outer[0] = true;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_ket;
        } else if (self_pair) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else {
            n_passes = 2;
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
            pass_ket_outer[1] = true;
            pass_want_d1[1] = true;
            pass_diff2[1] = diff2_ket;
        }

        for (int pass = 0; pass < n_passes; ++pass) {
            const bool ko = pass_ket_outer[pass];
            eval_fock_deriv1_outer_pass_block_device(
                tid,
                ko ? kp_entry : bp_entry,
                ko ? bp_entry : kp_entry,
                ko ? ket_e_base : bra_e_base,
                ko ? bra_e_base : ket_e_base,
                ko ? sk : si,
                ko ? sl : sj,
                ko ? si : sk,
                ko ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                pass_want_d1[pass], pass_diff2[pass],
                s_cm_tgt[pass], s_d1_tgt[pass],
                nbf, sub_nc, ndens, D_batch, d_sym_flags, single_d_is_sym,
                J_sub_out, K_sub_out, s_tuv, s_csr1, s_csr2,
                s_S, s_scratch, s_e_row, s_J_acc, s_T, s_K, s_G, s_red8);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Directional 1st nuclear derivative (VJP) kernels for `contract_fock_deriv1_vjp*`
// Static shared memory strictly < 48 KB across all kernels.
// ---------------------------------------------------------------------------
__global__ void build_vjp_coord_envelope_kernel(
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ d_v_batch,
    double* __restrict__ d_v_env,
    double* __restrict__ d_v_max)
{
    __shared__ double s_max[256];
    const int tid = static_cast<int>(threadIdx.x);
    double local_max = 0.0;
    for (std::size_t x = static_cast<std::size_t>(tid); x < ncoords; x += 256u) {
        double m = 0.0;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double val = std::abs(d_v_batch[dm * ncoords + x]);
            if (!std::isfinite(val) || val > m) m = val;
        }
        d_v_env[x] = m;
        if (!std::isfinite(m) || m > local_max) local_max = m;
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double a = s_max[tid];
            const double b = s_max[tid + stride];
            if (!std::isfinite(b) || b > a) s_max[tid] = b;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_v_max = s_max[0];
    }
}

__global__ void fock_deriv1_vjp_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double host_global_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    const double* __restrict__ d_v_env,
    const double* __restrict__ d_v_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double eff_cutoff,
    double abs_ps,
    double bucket_max_d1,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    const double v_max = *d_v_max;
    if (v_max == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        if (bucket_max_d1 * (48.0 * v_max * global_l1_max) * abs_ps < eff_cutoff) {
            return;
        }
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int b_rel = idx / ket_win_count;
    const int k_rel = idx % ket_win_count;
    const int bp_idx = bra_bucket_off + bra_win_begin + b_rel;
    const int kp_idx = ket_bucket_off + ket_win_begin + k_rel;

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai == aj && aj == ak && ak == al) return;
    if (ai < 0 && aj < 0 && ak < 0 && al < 0) return;

    const int atoms[4] = {ai, aj, ak, al};
    double v_quartet_l1 = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto base = static_cast<std::size_t>(3 * a);
            v_quartet_l1 += d_v_env[base + 0u] + d_v_env[base + 1u] + d_v_env[base + 2u];
        }
    }
    if (v_quartet_l1 == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * (12.0 * v_max) * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * v_quartet_l1 * abs_ps * dfac < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ void fock_deriv1_vjp_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    double cart_loc[9 * 9];
    double xform_loc[2 * 9];
    double vrr_loc[3 * 24];

    const QuartetTask task = tasks[tid];
    eval_and_scatter_fock_deriv1_vjp_quartet_batch_serial_device(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, ncoords,
        ndens, D_batch, v_coords_batch, d_sym_flags, single_d_is_sym,
        cart_loc, xform_loc, vrr_loc,
        J_vjp_out, K_vjp_out);
}

__global__ __launch_bounds__(kCphfFockTier2Threads) void fock_deriv1_vjp_tier2_kernel(
    int la, int lb, int lc, int ld,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out,
    std::size_t block_cart_stride,
    std::size_t block_xform_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch)
{
    __shared__ double s_vrr[3 * kCphfFockSharedVrrMaxAxis];
    __shared__ double s_t2[2 * 11];
    __shared__ double s_pw[2 * 11];
    __shared__ int s_total_roots;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nCD = nc * nd;
    const int nBCD = nb * nCD;
    const int ncart_4 = na * nBCD;
    const int nroots = (la + lb + lc + ld + 1) / 2 + 1;
    const std::size_t mat_elems = nbf * nbf;

    double* block_cart =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* block_xform =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_xform_stride;
    double* xform_tmp = block_xform;
    double* dir_cart = block_xform + ncart_4;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool any_nonzero_v = false;
        for (std::size_t dm = 0; dm < ndens && !any_nonzero_v; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            for (int s = 0; s < n_kept && !any_nonzero_v; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    if (vs != vskip) {
                        any_nonzero_v = true;
                        break;
                    }
                }
            }
        }
        if (!any_nonzero_v) continue;

        const int la_ext = la + static_cast<int>(plan.ext_pos[0]);
        const int lb_ext = lb + static_cast<int>(plan.ext_pos[1]);
        const int lc_ext = lc + static_cast<int>(plan.ext_pos[2]);
        const int ld_ext = ld + static_cast<int>(plan.ext_pos[3]);

        const int s_j = la_ext + 1;
        const int s_k = (lb_ext + 1) * s_j;
        const int s_l = (lc_ext + 1) * s_k;
        const int vrr_vol = (ld_ext + 1) * s_l;
        const int step_pos[4] = {1, s_j, s_k, s_l};

        double* vrr_base =
            (vrr_vol <= kCphfFockSharedVrrMaxAxis)
                ? s_vrr
                : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
        double* vrr_x = vrr_base;
        double* vrr_y = vrr_base + vrr_vol;
        double* vrr_z = vrr_base + 2 * vrr_vol;

        const int cart_kept_elems = 3 * n_kept * ncart_4;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < cart_kept_elems;
             idx += kCphfFockTier2Threads) {
            block_cart[idx] = 0.0;
        }
        __syncthreads();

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
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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

                for (int r = 0; r < total_roots; ++r) {
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            la_ext, lb_ext, lc_ext, ld_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int out_idx = static_cast<int>(threadIdx.x);
                         out_idx < ncart_4;
                         out_idx += kCphfFockTier2Threads) {
                        const int ia = out_idx / nBCD;
                        const int rem1 = out_idx % nBCD;
                        const int ib_c = rem1 / nCD;
                        const int rem2 = rem1 % nCD;
                        const int ic = rem2 / nd;
                        const int id = rem2 % nd;

                        const GpuCcaComp ca = gpu_cca_component(la, ia);
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        const GpuCcaComp cc = gpu_cca_component(lc, ic);
                        const GpuCcaComp cd = gpu_cca_component(ld, id);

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
                            if (pw_x[pos] > 0) dx -= static_cast<double>(pw_x[pos]) * vrr_x[ex - st];
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[pos] > 0) dy -= static_cast<double>(pw_y[pos]) * vrr_y[ey - st];
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[pos] > 0) dz -= static_cast<double>(pw_z[pos]) * vrr_z[ez - st];

                            double* b_x = block_cart + (3 * slot + 0) * ncart_4;
                            double* b_y = block_cart + (3 * slot + 1) * ncart_4;
                            double* b_z = block_cart + (3 * slot + 2) * ncart_4;
                            b_x[out_idx] = std::fma(dx * iy0, iz0, b_x[out_idx]);
                            b_y[out_idx] = std::fma(ix0 * dy, iz0, b_y[out_idx]);
                            b_z[out_idx] = std::fma(ix0 * iy0, dz, b_z[out_idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            double w[3][3]{};
            bool dm_active = false;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    w[s][ax] = vs - vskip;
                    if (w[s][ax] != 0.0) dm_active = true;
                }
            }
            if (!dm_active) continue;

            for (int m = static_cast<int>(threadIdx.x);
                 m < ncart_4;
                 m += kCphfFockTier2Threads) {
                double acc = 0.0;
                for (int s = 0; s < n_kept; ++s) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const double ws = w[s][ax];
                        if (ws != 0.0) {
                            acc = std::fma(ws, block_cart[(3 * s + ax) * ncart_4 + m], acc);
                        }
                    }
                }
                dir_cart[m] = acc;
            }
            __syncthreads();

            const double* cur = block_transform_naxis_scaled_device<4>(
                l_arr, m_arr, 1.0, *tables.fused_xform, dir_cart, xform_tmp);

            const double* D_dm = D_batch + dm * mat_elems;
            const bool sym_dm =
                (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
            scatter_fock_deriv1_ao_block_128_device(
                si, sj, sk, sl, scale, nbf, cur, D_dm, sym_dm, s_vrr,
                (J_vjp_out != nullptr) ? (J_vjp_out + dm * mat_elems) : nullptr,
                (K_vjp_out != nullptr) ? (K_vjp_out + dm * mat_elems) : nullptr);
        }
    }
}

struct CphfVjpTarget {
    int n = 0;
    int coord[2]{0, 0};
    double scale[2]{0.0, 0.0};
};

__device__ LIBAOINT_GPU_FORCEINLINE void add_cphf_vjp_target_device(
    int atom,
    int ax,
    double coeff,
    CphfVjpTarget& tgt) noexcept
{
    if (atom < 0 || coeff == 0.0) return;
    const int c = 3 * atom + ax;
    for (int i = 0; i < tgt.n; ++i) {
        if (tgt.coord[i] == c) {
            tgt.scale[i] += coeff;
            return;
        }
    }
    if (tgt.n < 2) {
        tgt.coord[tgt.n] = c;
        tgt.scale[tgt.n] = coeff;
        ++tgt.n;
    }
}

__device__ LIBAOINT_GPU_FORCEINLINE bool cphf_vjp_target_has_nonzero_weight_device(
    const CphfVjpTarget& tgt,
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ v_coords_batch) noexcept
{
    if (tgt.n <= 0) return false;
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* v_dm = v_coords_batch + dm * ncoords;
        double w_op = 0.0;
        for (int ti = 0; ti < tgt.n; ++ti) {
            w_op = std::fma(tgt.scale[ti], gpu_ldg(v_dm + tgt.coord[ti]), w_op);
        }
        if (w_op != 0.0) return true;
    }
    return false;
}

__device__ inline void scatter_cphf_vjp_factorized_operator_tile_block_device(
    int tid,
    int op_kind,
    const CphfVjpTarget& tgt,
    int p0,
    int p_cnt,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair& op,
    const double* __restrict__ g_e_out,
    const double* __restrict__ s_e_ax,
    int d1_flag,
    int d2_flag,
    const GpuSmallAxisCsr& s_csr1,
    const GpuSmallAxisCsr& s_csr2,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_S,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_red4) noexcept
{
    if (tgt.n <= 0) return;

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);
    const std::size_t mat_elems = nbf * nbf;

    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;

    double* s_J_out = s_J_acc;
    double* s_J_in = s_J_acc + 225;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const double* Ex = s_e_ax;
    const double* Ey = s_e_ax + kGenHermiteEAxisSize;
    const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* v_dm = v_coords_batch + dm * ncoords;
        double w_op = 0.0;
        for (int ti = 0; ti < tgt.n; ++ti) {
            w_op = std::fma(tgt.scale[ti], gpu_ldg(v_dm + tgt.coord[ti]), w_op);
        }
        if (w_op == 0.0) continue;

        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        const bool want_j = (J_vjp_out != nullptr);
        const bool want_k = (K_vjp_out != nullptr);
        const int k_passes = (want_k && !d_is_sym) ? 2 : 1;

        for (int kp = 0; kp < k_passes; ++kp) {
            const bool trD = (kp != 0);
            const bool do_j = want_j && !trD;

            if (do_j) {
                for (int i = tid; i < dim_out; i += 128) s_J_out[i] = 0.0;
                for (int i = tid; i < dim_in; i += 128) s_J_in[i] = 0.0;
            }
            if (want_k) {
                for (int i = tid; i < nK; i += 128) s_K[i] = 0.0;
            }
            __syncthreads();

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (op_kind < 3) {
                    int p_sh = -1;
                    if (op_kind == 0 && tp > 0) p_sh = gpu_hermite_index(tp - 1, up, vp);
                    if (op_kind == 1 && up > 0) p_sh = gpu_hermite_index(tp, up - 1, vp);
                    if (op_kind == 2 && vp > 0) p_sh = gpu_hermite_index(tp, up, vp - 1);
                    if (p_sh < 0) continue;
                    const double* src = g_e_out + p_sh * dim_out;
                    for (int ao = tid; ao < dim_out; ao += 128) s_e_row[ao] = gpu_ldg(src + ao);
                } else {
                    const int dax = op_kind - 3;
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];
                        double sum = 0.0;
                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + (dax == 0 ? 1 : 0) < tp ||
                                    sy + (dax == 1 ? 1 : 0) < up ||
                                    sz + (dax == 2 ? 1 : 0) < vp) {
                                    continue;
                                }
                                const double ex = (dax == 0)
                                    ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false)
                                    : Ex[gen_hermite_e_offset(ix, jx, tp)];
                                if (ex == 0.0) continue;
                                const double ey = (dax == 1)
                                    ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false)
                                    : Ey[gen_hermite_e_offset(iy, jy, up)];
                                if (ey == 0.0) continue;
                                const double ez = (dax == 2)
                                    ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false)
                                    : Ez[gen_hermite_e_offset(iz, jz, vp)];
                                sum = std::fma((v1 * s_csr2.val[p2]) * (ex * ey), ez, sum);
                            }
                        }
                        s_e_row[ao] = pref * sum;
                    }
                }
                __syncthreads();

                const double* s_S_row = s_S + r_p * dim_in;

                if (do_j) {
                    double my_v = 0.0;
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                        const double d_in_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                            : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                        my_v = std::fma(s_S_row[ai], d_in_s, my_v);
                    }
                    double my_u = 0.0;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                        const double d_out_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                            : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                        my_u = std::fma(s_e_row[ao], d_out_s, my_u);
                    }
                    my_v = warp_reduce_sum_f64(my_v);
                    my_u = warp_reduce_sum_f64(my_u);
                    if (lane == 0) {
                        s_red4[wid] = my_v;
                        s_red4[4 + wid] = my_u;
                    }
                    __syncthreads();
                    const double v_tot = s_red4[0] + s_red4[1] + s_red4[2] + s_red4[3];
                    const double u_tot = s_red4[4] + s_red4[5] + s_red4[6] + s_red4[7];
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        s_J_out[ao] = std::fma(s_e_row[ao], v_tot, s_J_out[ao]);
                    }
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        s_J_in[ai] = std::fma(s_S_row[ai], u_tot, s_J_in[ai]);
                    }
                    __syncthreads();
                }

                if (want_k) {
                    for (int idx = tid; idx < nK; idx += 128) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    __syncthreads();

                    for (int idx = tid; idx < nK; idx += 128) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_cb[b], kv);
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_ca[a], kv);
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_db[b], kv);
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_da[a], kv);
                        }
                        s_K[idx] += kv;
                    }
                    __syncthreads();
                }
            }

            if (do_j) {
                double* J = J_vjp_out + dm * mat_elems;
                for (int ao = tid; ao < dim_out; ao += 128) {
                    const double val = w_op * s_J_out[ao];
                    if (val != 0.0) {
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                        gpu_atomic_add_f64(J + mu * nbf + nu, val);
                    }
                }
                for (int ai = tid; ai < dim_in; ai += 128) {
                    const double val = w_op * s_J_in[ai];
                    if (val != 0.0) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                        gpu_atomic_add_f64(J + kap * nbf + lam, val);
                    }
                }
            }
            if (want_k) {
                double* K = K_vjp_out + dm * mat_elems;
                for (int idx = tid; idx < nK; idx += 128) {
                    const double val = w_op * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0, r_i = 0;
                    if (idx < n_ca) {
                        r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                        r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                        r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    }
                    const std::size_t row = trD ? r_i : r_o;
                    const std::size_t col = trD ? r_o : r_i;
                    gpu_atomic_add_f64(K + row * nbf + col, val);
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline void eval_fock_deriv1_vjp_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_d1,
    bool diff_second_shell,
    const CphfVjpTarget cm_tgt[3],
    const CphfVjpTarget d1_tgt[3],
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_G,
    double* __restrict__ s_red8) noexcept
{
    bool cm_act[3]{false, false, false};
    bool d1_act[3]{false, false, false};
    for (int ax = 0; ax < 3; ++ax) {
        cm_act[ax] = cphf_vjp_target_has_nonzero_weight_device(
            cm_tgt[ax], ndens, ncoords, v_coords_batch);
        if (want_d1) {
            d1_act[ax] = cphf_vjp_target_has_nonzero_weight_device(
                d1_tgt[ax], ndens, ncoords, v_coords_batch);
        }
    }
    const bool any_cm = cm_act[0] || cm_act[1] || cm_act[2];
    const bool any_d1 = want_d1 && (d1_act[0] || d1_act[1] || d1_act[2]);
    if (!any_cm && !any_d1) return;

    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int dim_out = so1.dim_out * so2.dim_out;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    if (any_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kCphfHermiteBufCap / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<128>(
                    tid, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncthreads();
            }

            if (any_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_scratch + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }

            if (any_cm) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (!cm_act[ax]) continue;
                    scatter_cphf_vjp_factorized_operator_tile_block_device(
                        tid, ax, cm_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, ncoords, ndens, D_batch, v_coords_batch,
                        d_sym_flags, single_d_is_sym,
                        J_vjp_out, K_vjp_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
            if (any_d1) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (!d1_act[ax]) continue;
                    scatter_cphf_vjp_factorized_operator_tile_block_device(
                        tid, 3 + ax, d1_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, ncoords, ndens, D_batch, v_coords_batch,
                        d_sym_flags, single_d_is_sym,
                        J_vjp_out, K_vjp_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128, 2) void fock_deriv1_vjp_hermite_block_kernel(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_vjp_out,
    double* __restrict__ K_vjp_out)
{
    __shared__ double s_S[kCphfHermiteBufCap];
    __shared__ double s_scratch[kCphfHermiteScratchCap];
    __shared__ double s_T[900];
    __shared__ double s_K[900];
    __shared__ double s_e_row[225];
    __shared__ double s_J_acc[450];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_G[20];
    __shared__ double s_red8[8];
    __shared__ CphfVjpTarget s_cm_tgt[2][3];
    __shared__ CphfVjpTarget s_d1_tgt[2][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite24, s_tuv);
    }
    __syncthreads();

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        int n_passes = 1;
        bool pass_ket_outer[2]{false, true};
        bool pass_want_d1[2]{false, false};
        bool pass_diff2[2]{false, false};

        if (tid == 0) {
            for (int p = 0; p < 2; ++p) {
                for (int ax = 0; ax < 3; ++ax) {
                    s_cm_tgt[p][ax] = CphfVjpTarget{};
                    s_d1_tgt[p][ax] = CphfVjpTarget{};
                }
            }
            if (bra_same && ket_same) {
                const bool bra_outer = (bp_entry.nprim_pairs <= kp_entry.nprim_pairs);
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_vjp_target_device(
                        bra_outer ? atoms[0] : atoms[2], ax, +scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(
                        bra_outer ? atoms[2] : atoms[0], ax, -scale, s_cm_tgt[0][ax]);
                }
            } else if (!bra_same && ket_same) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_vjp_target_device(a_oth, ax, +scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(atoms[2], ax, -scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(a_diff, ax, +scale, s_d1_tgt[0][ax]);
                    add_cphf_vjp_target_device(a_oth, ax, -scale, s_d1_tgt[0][ax]);
                }
            } else if (bra_same && !ket_same) {
                const int a_diff = diff2_ket ? atoms[3] : atoms[2];
                const int a_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_vjp_target_device(a_oth, ax, +scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(atoms[0], ax, -scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(a_diff, ax, +scale, s_d1_tgt[0][ax]);
                    add_cphf_vjp_target_device(a_oth, ax, -scale, s_d1_tgt[0][ax]);
                }
            } else if (self_pair) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_vjp_target_device(a_diff, ax, +(2.0 * scale), s_d1_tgt[0][ax]);
                    add_cphf_vjp_target_device(a_oth, ax, -(2.0 * scale), s_d1_tgt[0][ax]);
                }
            } else {
                const int b_diff = diff2_bra ? atoms[1] : atoms[0];
                const int b_oth = diff2_bra ? atoms[0] : atoms[1];
                const int k_diff = diff2_ket ? atoms[3] : atoms[2];
                const int k_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_vjp_target_device(b_oth, ax, +scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(k_oth, ax, -scale, s_cm_tgt[0][ax]);
                    add_cphf_vjp_target_device(b_diff, ax, +scale, s_d1_tgt[0][ax]);
                    add_cphf_vjp_target_device(b_oth, ax, -scale, s_d1_tgt[0][ax]);
                    add_cphf_vjp_target_device(k_diff, ax, +scale, s_d1_tgt[1][ax]);
                    add_cphf_vjp_target_device(k_oth, ax, -scale, s_d1_tgt[1][ax]);
                }
            }
        }
        __syncthreads();

        if (bra_same && ket_same) {
            pass_ket_outer[0] = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
            pass_want_d1[0] = false;
        } else if (!bra_same && ket_same) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else if (bra_same && !ket_same) {
            pass_ket_outer[0] = true;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_ket;
        } else if (self_pair) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else {
            n_passes = 2;
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
            pass_ket_outer[1] = true;
            pass_want_d1[1] = true;
            pass_diff2[1] = diff2_ket;
        }

        for (int pass = 0; pass < n_passes; ++pass) {
            const bool ko = pass_ket_outer[pass];
            eval_fock_deriv1_vjp_outer_pass_block_device(
                tid,
                ko ? kp_entry : bp_entry,
                ko ? bp_entry : kp_entry,
                ko ? ket_e_base : bra_e_base,
                ko ? bra_e_base : ket_e_base,
                ko ? sk : si,
                ko ? sl : sj,
                ko ? si : sk,
                ko ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                pass_want_d1[pass], pass_diff2[pass],
                s_cm_tgt[pass], s_d1_tgt[pass],
                nbf, ncoords, ndens, D_batch, v_coords_batch,
                d_sym_flags, single_d_is_sym,
                J_vjp_out, K_vjp_out, s_tuv, s_csr1, s_csr2,
                s_S, s_scratch, s_e_row, s_J_acc, s_T, s_K, s_G, s_red8);
        }
        __syncthreads();
    }
}

}  // namespace

}  // namespace detail

namespace {

void contract_fock_deriv1_batch_coord_range_common(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* kCaller)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(kCaller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const int natoms = basis.natoms();
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(std::max(0, natoms)), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t per_dens_out_elems = detail::checked_mul_size(ncoords_sub, mat_elems, kCaller);
    const std::size_t total_out_elems = detail::checked_mul_size(ndens, per_dens_out_elems, kCaller);
    const std::size_t total_d_elems = detail::checked_mul_size(ndens, mat_elems, kCaller);
    const bool want_J = (J_deriv_batch_out != nullptr);
    const bool want_K = (K_deriv_batch_out != nullptr);

    if (total_out_elems > 0) {
        if (!want_J && !want_K) {
            throw std::invalid_argument(
                std::string(kCaller) + ": at least one of J_deriv_out or K_deriv_out must be non-null");
        }
        if (D_batch == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null density matrix D");
        }
        if ((want_J && detail::buffers_overlap(
                           D_batch, total_d_elems, J_deriv_batch_out, total_out_elems)) ||
            (want_K && detail::buffers_overlap(
                           D_batch, total_d_elems, K_deriv_batch_out, total_out_elems)) ||
            (want_J && want_K &&
             detail::buffers_overlap(
                 J_deriv_batch_out, total_out_elems, K_deriv_batch_out, total_out_elems))) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D, J_deriv_out, and K_deriv_out buffers must not overlap");
        }
        detail::validate_host_finite(D_batch, total_d_elems, "D", kCaller);
    }

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr != nullptr) {
        detail::validate_shell_block_norms(*dn_ptr, basis, kCaller);
    }

    if (total_out_elems > 0) {
        if (want_J) std::fill_n(J_deriv_batch_out, total_out_elems, 0.0);
        if (want_K) std::fill_n(K_deriv_batch_out, total_out_elems, 0.0);
    }

    if (basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_fock_deriv1_batch_coord_range_gpu(
            ev, coord_begin, coord_end, ndens, D_batch,
            J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope);
        return;
    }

    if (total_out_elems == 0 || zero_op) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    if (dn_ptr == nullptr) {
        local_dn = (ndens == 1u)
            ? compute_shell_block_norms(basis, D_batch)
            : compute_batch_shell_block_norms(basis, ndens, D_batch);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    std::vector<std::uint8_t> h_sym_flags(ndens, 0u);
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        h_sym_flags[dm] =
            detail::is_exact_symmetric_host_matrix(D_batch + dm * mat_elems, nbf) ? 1u : 0u;
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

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

    detail::GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);
    double* d_pair_max = driver_scope.upload(dn.pair_l1.data(), dn.pair_l1.size());
    double* d_row_max = driver_scope.upload(dn.row_l1_max.data(), dn.row_l1_max.size());

    constexpr int kMaxTaskChunk = 262144;
    detail::QuartetTask* d_tasks =
        driver_scope.alloc<detail::QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    constexpr std::size_t kMaxTier2CartScratchDoubles = 16u * 1024u * 1024u;

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);
    const unsigned int max_hermite_blocks =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    double* d_vrr_scr = nullptr;
    const bool need_rys_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > detail::kCphfFockSharedVrrMaxAxis) {
            d_vrr_scr = driver_scope.alloc<double>(
                static_cast<std::size_t>(max_sm_blocks) * 3u * 2058u);
        }
    }

    const detail::AmBucketStats bkt_stats = detail::compute_am_bucket_stats(bcache);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double third_eff_cutoff = eff_cutoff / 3.0;
    const double max_global_fock_fac = 4.0 * dn.global_l1_max;

    // Bounded 256 MB VRAM windowing across `(ndens, ncoords_sub)`
    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxDeviceOutDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        detail::GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);
        double* d_D_sub = dens_scope.upload(D_batch + d0 * mat_elems, cur_nd * mat_elems);
        std::uint8_t* d_sym_buf = dens_scope.upload(h_sym_flags.data() + d0, cur_nd);
        const bool single_sym = (h_sym_flags[d0] != 0u);
        const std::uint8_t* d_sym_ptr = (cur_nd > 1u) ? d_sym_buf : nullptr;

        const std::size_t coords_per_win =
            std::max<std::size_t>(1u, kMaxDeviceOutDoubles / (cur_nd * mat_elems));

        for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
            const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
            const std::size_t sub_nc = sub_c1 - sub_c0;
            const std::size_t per_d_win_elems = sub_nc * mat_elems;
            const std::size_t win_elems = cur_nd * per_d_win_elems;

            detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
            double* d_J_win = want_J ? win_scope.zero<double>(win_elems) : nullptr;
            double* d_K_win = want_K ? win_scope.zero<double>(win_elems) : nullptr;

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
                    if (bkt_stats.min_tri[static_cast<std::size_t>(b_ket)] >
                        bkt_stats.max_tri[static_cast<std::size_t>(b_bra)]) {
                        continue;
                    }
                    const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                    const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];

                    if (use_schwarz_d1) {
                        const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);
                        if (bkt_max_d1 * abs_ps * max_global_fock_fac < third_eff_cutoff) {
                            continue;
                        }
                    }

                    const int lc = b_ket / (detail::kGpuMaxL + 1);
                    const int ld = b_ket % (detail::kGpuMaxL + 1);
                    const int l_total = la + lb + lc + ld;
                    const int max_l4 = std::max({la, lb, lc, ld});
                    const bool use_hermite_bkt = have_e_tilde && (max_l4 <= 4) && (l_total > 2);

                    detail::GpuScratchScope bkt_scope(ws_impl.scratch_arena, stream);
                    std::size_t bkt_cart_stride = 0;
                    std::size_t bkt_xform_stride = 0;
                    double* d_bkt_cart = nullptr;
                    double* d_bkt_xform = nullptr;
                    unsigned int max_bkt_blocks = max_sm_blocks;
                    if (!use_hermite_bkt && l_total > 2) {
                        const std::size_t ncart_4 =
                            static_cast<std::size_t>(detail::gpu_ncart(la)) *
                            static_cast<std::size_t>(detail::gpu_ncart(lb)) *
                            static_cast<std::size_t>(detail::gpu_ncart(lc)) *
                            static_cast<std::size_t>(detail::gpu_ncart(ld));
                        bkt_cart_stride = 9u * ncart_4;
                        bkt_xform_stride = 2u * ncart_4;
                        const std::size_t mem_blocks =
                            std::max<std::size_t>(4u, kMaxTier2CartScratchDoubles / bkt_cart_stride);
                        if (mem_blocks < max_bkt_blocks) {
                            max_bkt_blocks = static_cast<unsigned int>(mem_blocks);
                        }
                        d_bkt_cart = bkt_scope.alloc<double>(
                            static_cast<std::size_t>(max_bkt_blocks) * bkt_cart_stride);
                        d_bkt_xform = bkt_scope.alloc<double>(
                            static_cast<std::size_t>(max_bkt_blocks) * bkt_xform_stride);
                    }

                    const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                    const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

                    const int ket_step = std::min(n_ket, 4096);
                    const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                    for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                        const int k_cnt = std::min(ket_step, n_ket - k_win);
                        for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                            const int b_cnt = std::min(bra_step, n_bra - b_win);
                            const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                            bkt_scope.memset_zero(d_task_count, 1u);
                            {
                                constexpr unsigned int kScrThreads = 256u;
                                const unsigned int scr_blocks =
                                    (window_pairs + kScrThreads - 1u) / kScrThreads;
                                detail::fock_deriv1_screen_bucket_window_kernel<<<
                                    scr_blocks, kScrThreads, 0, stream>>>(
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bra_off, b_win, b_cnt,
                                    ket_off, k_win, k_cnt,
                                    sub_c0, sub_c1,
                                    bcache.nshells,
                                    d_pair_max,
                                    d_row_max,
                                    dn.global_l1_max,
                                    want_J, want_K,
                                    use_schwarz_d1,
                                    third_eff_cutoff,
                                    abs_ps,
                                    ket_s0, ket_s1,
                                    d_tasks,
                                    d_task_count);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }

                            if (use_hermite_bkt) {
                                const int max_pair_ord1 = std::max(la + lb, lc + ld) + 1;
                                const unsigned int blocks =
                                    std::min(window_pairs, max_hermite_blocks);
                                if (blocks > 0) {
                                    detail::fock_deriv1_hermite_block_kernel<<<
                                        blocks, 128u, 0, stream>>>(
                                        max_pair_ord1,
                                        d_tasks,
                                        d_task_count,
                                        bcache.d_shell_pairs.data(),
                                        bcache.d_shells.data(),
                                        bcache.d_prim_pairs.data(),
                                        bcache.d_pair_e_offsets.data(),
                                        bcache.d_e_tilde.data(),
                                        rsh, prescale, tables_view,
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win);
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                            } else if (l_total <= 2) {
                                constexpr unsigned int kT1Threads = 128u;
                                const unsigned int t1_blocks =
                                    (window_pairs + kT1Threads - 1u) / kT1Threads;
                                if (t1_blocks > 0) {
                                    detail::fock_deriv1_tier1_kernel<<<
                                        t1_blocks, kT1Threads, 0, stream>>>(
                                        d_tasks,
                                        d_task_count,
                                        bcache.d_shell_pairs.data(),
                                        bcache.d_shells.data(),
                                        bcache.d_prim_pairs.data(),
                                        rsh, prescale, tables_view,
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win);
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                            } else {
                                const unsigned int blocks = std::min(window_pairs, max_bkt_blocks);
                                if (blocks > 0) {
                                    detail::fock_deriv1_tier2_kernel<<<
                                        blocks, detail::kCphfFockTier2Threads, 0, stream>>>(
                                        la, lb, lc, ld,
                                        d_tasks,
                                        d_task_count,
                                        bcache.d_shell_pairs.data(),
                                        bcache.d_shells.data(),
                                        bcache.d_prim_pairs.data(),
                                        rsh, prescale, tables_view,
                                        nbf, sub_c0, sub_c1,
                                        cur_nd, d_D_sub, d_sym_ptr, single_sym,
                                        d_J_win,
                                        d_K_win,
                                        bkt_cart_stride,
                                        bkt_xform_stride,
                                        d_bkt_cart,
                                        d_bkt_xform,
                                        d_vrr_scr);
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                            }
                        }
                    }
                }
            }

            if (want_J) {
                detail::launch_symmetrize_folded_fock_batch(
                    cur_nd * sub_nc, nbf, d_J_win, nullptr, stream);
                for (std::size_t dm = 0; dm < cur_nd; ++dm) {
                    win_scope.copy_d2h(
                        J_deriv_batch_out +
                            ((d0 + dm) * ncoords_sub + (sub_c0 - coord_begin)) * mat_elems,
                        d_J_win + dm * per_d_win_elems,
                        per_d_win_elems);
                }
            }
            if (want_K) {
                for (std::size_t dm = 0; dm < cur_nd; ++dm) {
                    if (h_sym_flags[d0 + dm] != 0u) {
                        detail::launch_symmetrize_folded_fock_batch(
                            sub_nc, nbf, d_K_win + dm * per_d_win_elems, nullptr, stream);
                    }
                    win_scope.copy_d2h(
                        K_deriv_batch_out +
                            ((d0 + dm) * ncoords_sub + (sub_c0 - coord_begin)) * mat_elems,
                        d_K_win + dm * per_d_win_elems,
                        per_d_win_elems);
                }
            }
        }
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

void contract_fock_deriv1(
    const Evaluator& ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    contract_fock_deriv1_coord_range(
        ev, 0u, ncoords, D, J_deriv_out, K_deriv_out, ws, cutoff, dnorms);
}

void contract_fock_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_fock_deriv1_batch_coord_range_common(
        ev, coord_begin, coord_end, 1u, D, J_deriv_out, K_deriv_out, ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_deriv1_coord_range");
}

void contract_fock_deriv1_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    contract_fock_deriv1_batch_coord_range(
        ev, 0u, ncoords, ndens, D_batch,
        J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope);
}

void contract_fock_deriv1_batch_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    contract_fock_deriv1_batch_coord_range_common(
        ev, coord_begin, coord_end, ndens, D_batch,
        J_deriv_batch_out, K_deriv_batch_out, ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_deriv1_batch_coord_range");
}

namespace detail {

void rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    const double* v_coords_or_d_v,
    double* J_vjp_or_d_J,
    double* K_vjp_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(caller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords =
        checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t total_d_elems = checked_mul_size(ndens, mat_elems, caller);
    const std::size_t total_v_elems = checked_mul_size(ndens, ncoords, caller);
    const bool want_J = (J_vjp_or_d_J != nullptr);
    const bool want_K = (K_vjp_or_d_K != nullptr);

    if (total_d_elems > 0) {
        if (!want_J && !want_K) {
            throw std::invalid_argument(
                std::string(caller) + ": at least one of J_vjp_out or K_vjp_out must be non-null");
        }
        if (D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null density matrix D");
        }
    }
    if (total_v_elems > 0 && v_coords_or_d_v == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null v_coords buffer");
    }
    if (total_d_elems > 0) {
        if ((want_J && buffers_overlap(D_or_d_D, total_d_elems, J_vjp_or_d_J, total_d_elems)) ||
            (want_K && buffers_overlap(D_or_d_D, total_d_elems, K_vjp_or_d_K, total_d_elems)) ||
            (want_J && want_K &&
             buffers_overlap(J_vjp_or_d_J, total_d_elems, K_vjp_or_d_K, total_d_elems)) ||
            (total_v_elems > 0 && want_J &&
             buffers_overlap(v_coords_or_d_v, total_v_elems, J_vjp_or_d_J, total_d_elems)) ||
            (total_v_elems > 0 && want_K &&
             buffers_overlap(v_coords_or_d_v, total_v_elems, K_vjp_or_d_K, total_d_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    }
    if (!io_is_device) {
        if (total_d_elems > 0) validate_host_finite(D_or_d_D, total_d_elems, "D", caller);
        if (total_v_elems > 0) validate_host_finite(v_coords_or_d_v, total_v_elems, "v_coords", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }
    if (basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_fock_deriv1_vjp_batch_gpu(
            ev, ndens, D_or_d_D, v_coords_or_d_v,
            J_vjp_or_d_J, K_vjp_or_d_K,
            io_is_device, ws, cutoff, dnorms_envelope, caller);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (total_d_elems > 0) {
        if (io_is_device) {
            if (want_J) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_vjp_or_d_J, 0, total_d_elems * sizeof(double), stream));
            }
            if (want_K) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_vjp_or_d_K, 0, total_d_elems * sizeof(double), stream));
            }
        } else {
            if (want_J) std::fill_n(J_vjp_or_d_J, total_d_elems, 0.0);
            if (want_K) std::fill_n(K_vjp_or_d_K, total_d_elems, 0.0);
        }
    }

    if (total_d_elems == 0 || total_v_elems == 0 || zero_op) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    double host_v_max = 0.0;
    if (!io_is_device) {
        for (std::size_t i = 0; i < total_v_elems; ++i) {
            host_v_max = std::max(host_v_max, std::abs(v_coords_or_d_v[i]));
        }
        if (!(host_v_max > 0.0)) return;
    }

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr == nullptr && !io_is_device) {
        local_dn = (ndens == 1u)
            ? compute_shell_block_norms(basis, D_or_d_D)
            : compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        dn_ptr = &local_dn;
    }
    if (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0)) return;

    std::vector<std::uint8_t> h_sym_flags;
    if (!io_is_device) {
        h_sym_flags.assign(ndens, 0u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym_flags[dm] =
                is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));
    if (bcache.nshells == 0) return;

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);

    const double* d_pair_max_all = nullptr;
    const double* d_row_max_all = nullptr;
    double host_global_l1_max = 0.0;
    bool have_host_norms = (dn_ptr != nullptr);
    if (have_host_norms) {
        host_global_l1_max = dn_ptr->global_l1_max;
        d_pair_max_all = driver_scope.upload(dn_ptr->pair_l1.data(), dn_ptr->pair_l1.size());
        d_row_max_all = driver_scope.upload(dn_ptr->row_l1_max.data(), dn_ptr->row_l1_max.size());
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    constexpr std::size_t kMaxTier2CartScratchDoubles = 16u * 1024u * 1024u;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);
    const unsigned int max_hermite_blocks =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    double* d_vrr_scr = nullptr;
    const bool need_rys_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > kCphfFockSharedVrrMaxAxis) {
            d_vrr_scr = driver_scope.alloc<double>(
                static_cast<std::size_t>(max_sm_blocks) * 3u * 2058u);
        }
    }

    const AmBucketStats bkt_stats = compute_am_bucket_stats(bcache);
    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);

    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxDeviceOutDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        const std::size_t chunk_mat_elems = cur_nd * mat_elems;
        const std::size_t chunk_v_elems = cur_nd * ncoords;

        GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);

        const double* d_D_sub = nullptr;
        const double* d_v_sub = nullptr;
        double* d_J_sub = nullptr;
        double* d_K_sub = nullptr;
        std::uint8_t* d_sym_buf = nullptr;

        if (io_is_device) {
            d_D_sub = D_or_d_D + d0 * mat_elems;
            d_v_sub = v_coords_or_d_v + d0 * ncoords;
            d_J_sub = want_J ? (J_vjp_or_d_J + d0 * mat_elems) : nullptr;
            d_K_sub = want_K ? (K_vjp_or_d_K + d0 * mat_elems) : nullptr;
            d_sym_buf = dens_scope.alloc<std::uint8_t>(cur_nd);
            launch_detect_device_sym_flags(cur_nd, nbf, d_D_sub, d_sym_buf, stream);
        } else {
            d_D_sub = dens_scope.upload(D_or_d_D + d0 * mat_elems, chunk_mat_elems);
            d_v_sub = dens_scope.upload(v_coords_or_d_v + d0 * ncoords, chunk_v_elems);
            d_J_sub = want_J ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_K_sub = want_K ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_sym_buf = dens_scope.upload(h_sym_flags.data() + d0, cur_nd);
        }

        const double* d_pair_max = d_pair_max_all;
        const double* d_row_max = d_row_max_all;
        const double* d_global_l1_max_opt = nullptr;
        if (!have_host_norms) {
            const int nsh = bcache.nshells;
            const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
            double* d_pm = dens_scope.alloc<double>(n2);
            double* d_rm = dens_scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
            d_pair_max = d_pm;
            d_row_max = d_rm;
            d_global_l1_max_opt = d_rm + nsh;
            launch_compute_device_shell_l1_norms(
                nsh, nbf, cur_nd, bcache.d_shells.data(), d_D_sub, nullptr,
                d_pm, d_rm, d_rm + nsh, stream);
        }

        double* d_v_env = dens_scope.alloc<double>(ncoords);
        double* d_v_max = dens_scope.alloc<double>(1u);
        build_vjp_coord_envelope_kernel<<<1u, 256u, 0, stream>>>(
            cur_nd, ncoords, d_v_sub, d_v_env, d_v_max);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);
            const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
            const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                if (bkt_stats.min_tri[static_cast<std::size_t>(b_ket)] >
                    bkt_stats.max_tri[static_cast<std::size_t>(b_bra)]) {
                    continue;
                }
                const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];
                const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);

                if (use_schwarz_d1 && !io_is_device && have_host_norms) {
                    if (bkt_max_d1 * (48.0 * host_v_max * host_global_l1_max) * abs_ps <
                        eff_cutoff) {
                        continue;
                    }
                }

                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;
                const int max_l4 = std::max({la, lb, lc, ld});
                const bool use_hermite_bkt = have_e_tilde && (max_l4 <= 4) && (l_total > 2);

                GpuScratchScope bkt_scope(ws_impl.scratch_arena, stream);
                std::size_t bkt_cart_stride = 0;
                std::size_t bkt_xform_stride = 0;
                double* d_bkt_cart = nullptr;
                double* d_bkt_xform = nullptr;
                unsigned int max_bkt_blocks = max_sm_blocks;
                if (!use_hermite_bkt && l_total > 2) {
                    const std::size_t ncart_4 =
                        static_cast<std::size_t>(gpu_ncart(la)) *
                        static_cast<std::size_t>(gpu_ncart(lb)) *
                        static_cast<std::size_t>(gpu_ncart(lc)) *
                        static_cast<std::size_t>(gpu_ncart(ld));
                    bkt_cart_stride = 9u * ncart_4;
                    bkt_xform_stride = 2u * ncart_4;
                    const std::size_t mem_blocks =
                        std::max<std::size_t>(4u, kMaxTier2CartScratchDoubles / bkt_cart_stride);
                    if (mem_blocks < max_bkt_blocks) {
                        max_bkt_blocks = static_cast<unsigned int>(mem_blocks);
                    }
                    d_bkt_cart = bkt_scope.alloc<double>(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_cart_stride);
                    d_bkt_xform = bkt_scope.alloc<double>(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_xform_stride);
                }

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

                const int ket_step = std::min(n_ket, 4096);
                const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                    const int k_cnt = std::min(ket_step, n_ket - k_win);
                    for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                        const int b_cnt = std::min(bra_step, n_bra - b_win);
                        const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                        bkt_scope.memset_zero(d_task_count, 1u);
                        {
                            constexpr unsigned int kScrThreads = 256u;
                            const unsigned int scr_blocks =
                                (window_pairs + kScrThreads - 1u) / kScrThreads;
                            fock_deriv1_vjp_screen_bucket_window_kernel<<<
                                scr_blocks, kScrThreads, 0, stream>>>(
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bra_off, b_win, b_cnt,
                                ket_off, k_win, k_cnt,
                                bcache.nshells,
                                d_pair_max,
                                d_row_max,
                                host_global_l1_max,
                                d_global_l1_max_opt,
                                d_v_env,
                                d_v_max,
                                want_J, want_K,
                                use_schwarz_d1,
                                eff_cutoff,
                                abs_ps,
                                bkt_max_d1,
                                ket_s0, ket_s1,
                                d_tasks,
                                d_task_count);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (use_hermite_bkt) {
                            const int max_pair_ord1 = std::max(la + lb, lc + ld) + 1;
                            const unsigned int blocks =
                                std::min(window_pairs, max_hermite_blocks);
                            if (blocks > 0) {
                                fock_deriv1_vjp_hermite_block_kernel<<<
                                    blocks, 128u, 0, stream>>>(
                                    max_pair_ord1,
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    bcache.d_pair_e_offsets.data(),
                                    bcache.d_e_tilde.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (l_total <= 2) {
                            constexpr unsigned int kT1Threads = 128u;
                            const unsigned int t1_blocks =
                                (window_pairs + kT1Threads - 1u) / kT1Threads;
                            if (t1_blocks > 0) {
                                fock_deriv1_vjp_tier1_kernel<<<
                                    t1_blocks, kT1Threads, 0, stream>>>(
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else {
                            const unsigned int blocks = std::min(window_pairs, max_bkt_blocks);
                            if (blocks > 0) {
                                fock_deriv1_vjp_tier2_kernel<<<
                                    blocks, kCphfFockTier2Threads, 0, stream>>>(
                                    la, lb, lc, ld,
                                    d_tasks,
                                    d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, ncoords,
                                    cur_nd, d_D_sub, d_v_sub,
                                    d_sym_buf, /*single_d_is_sym=*/true,
                                    d_J_sub,
                                    d_K_sub,
                                    bkt_cart_stride,
                                    bkt_xform_stride,
                                    d_bkt_cart,
                                    d_bkt_xform,
                                    d_vrr_scr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    }
                }
            }
        }

        if (want_J) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_J_sub, nullptr, stream);
        }
        if (want_K) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_K_sub, d_sym_buf, stream);
        }
        if (!io_is_device) {
            if (want_J) dens_scope.copy_d2h(J_vjp_or_d_J + d0 * mat_elems, d_J_sub, chunk_mat_elems);
            if (want_K) dens_scope.copy_d2h(K_vjp_or_d_K + d0 * mat_elems, d_K_sub, chunk_mat_elems);
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace detail

void contract_fock_deriv1_vjp(
    const Evaluator& ev,
    const double* D,
    const double* v_coords,
    double* J_vjp_out,
    double* K_vjp_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        /*ndens=*/1u,
        D, v_coords,
        J_vjp_out, K_vjp_out,
        /*io_is_device=*/false,
        ws, cutoff, dnorms,
        "libaoint::gpu::contract_fock_deriv1_vjp");
}

void contract_fock_deriv1_vjp_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    const double* v_coords_batch,
    double* J_vjp_batch_out,
    double* K_vjp_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
        ev,
        ndens,
        D_batch, v_coords_batch,
        J_vjp_batch_out, K_vjp_batch_out,
        /*io_is_device=*/false,
        ws, cutoff, dnorms_envelope,
        "libaoint::gpu::contract_fock_deriv1_vjp_batch");
}

}  // namespace libaoint::gpu
