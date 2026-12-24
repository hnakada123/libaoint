// SPDX-License-Identifier: Apache-2.0
//
// Unified CUDA GPU 4-centre 2nd nuclear derivative Hessian contraction driver
// (RHF & UHF, host & zero-copy device I/O) with Tier-1 (`L_total <= 2`,
// 1-thread/quartet) and Tier-2 (`L_total > 2`, 128-thread cooperative
// block/quartet) transposed-weight Direct Rys evaluation.

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "deriv2_kernels.cuh"
#include "deriv_driver_common.hpp"
#include "deriv_hermite_common.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDeriv2Tier2Threads = 128;

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE double max3_f64_device(
    double a, double b, double c) noexcept
{
    const double ab = (a > b) ? a : b;
    return (ab > c) ? ab : c;
}

__global__ void deriv2_screen_bucket_window_kernel(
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
    const double* __restrict__ d_global_l1_max_opt,
    double host_global_l1_max,
    double bkt_max_d2_scaled_ps,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_d2,
    double eff_cutoff,
    double scaled_abs_ps,  // 16.0 * abs(prescale)
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    double ket_bucket_max_s2,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? *d_global_l1_max_opt : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    if (use_schwarz_d2 && eff_cutoff > 0.0) {
        const double max_global_efac =
            4.0 * (abs_j_scale + abs_k_scale) * global_l1_max * global_l1_max;
        if (bkt_max_d2_scaled_ps * max_global_efac < eff_cutoff) return;
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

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

    if (use_schwarz_d2 && eff_cutoff > 0.0) {
        const double bra_e_max = gpu_energy_bra_bound(
            bp.i, bp.j, nshells, pair_l1, row_l1_max, global_l1_max,
            abs_j_scale, abs_k_scale);
        if (!(bra_e_max > 0.0)) return;
        const double bra_max_d2 = max3_f64_device(
            bp.max_d2_norm * ket_bucket_max_s0,
            bp.max_d1_norm * ket_bucket_max_s1,
            bp.schwarz_norm * ket_bucket_max_s2);
        if (bra_max_d2 * scaled_abs_ps * bra_e_max < eff_cutoff) return;
    }

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (!(l1_bnd > 0.0)) return;

    if (use_schwarz_d2 && eff_cutoff > 0.0) {
        const double q_bound_d2 = max3_f64_device(
            bp.max_d2_norm * kp.schwarz_norm,
            bp.max_d1_norm * kp.max_d1_norm,
            bp.schwarz_norm * kp.max_d2_norm);
        if (q_bound_d2 * scaled_abs_ps * l1_bnd < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

template <int La, int Lb, int Lc, int Ld>
struct Deriv2Tier1Config {
    static constexpr int kNCart4 =
        gpu_ncart(La) * gpu_ncart(Lb) * gpu_ncart(Lc) * gpu_ncart(Ld);
    static constexpr int kVrrCap = deriv2_max_vrr_vol(La, Lb, Lc, Ld);
    static constexpr bool kSharedIz = (3 * kVrrCap + kNCart4 <= 188);
    static constexpr int kVrrAxesInSmem = kSharedIz ? 3 : 2;
    static constexpr int kStride = (kVrrAxesInSmem * kVrrCap + kNCart4) | 1;
    static constexpr unsigned int kThreads = (kStride <= 95) ? 64u : 32u;
    static constexpr int kMinBlocks = (kThreads * kStride * 8 <= 30720) ? 3 : 2;
    static_assert(kThreads * kStride * sizeof(double) <= 49152u,
                  "Tier-1 deriv2 static shared memory must stay <= 48 KB");
};

template <int La, int Lb, int Lc, int Ld>
__global__ __launch_bounds__(
    Deriv2Tier1Config<La, Lb, Lc, Ld>::kThreads,
    Deriv2Tier1Config<La, Lb, Lc, Ld>::kMinBlocks)
void deriv2_tier1_fast_kernel(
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
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    using Cfg = Deriv2Tier1Config<La, Lb, Lc, Ld>;
    __shared__ double s_pool[Cfg::kThreads][Cfg::kStride];

    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *d_num_tasks) return;

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    double* my_slot = s_pool[threadIdx.x];
    double* my_iz_opt = Cfg::kSharedIz ? (my_slot + 2 * Cfg::kVrrCap) : nullptr;
    double* my_w = my_slot + Cfg::kVrrAxesInSmem * Cfg::kVrrCap;

    const QuartetTask qt = tasks[tid];
    evaluate_and_contract_deriv2_tier1_static_device<La, Lb, Lc, Ld>(
        shell_pairs[qt.bra_pair_idx],
        shell_pairs[qt.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, natoms, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale,
        my_slot, my_iz_opt, my_w, d_hess);
}

template <int La, int Lb, int Lc, int Ld>
inline void launch_deriv2_tier1_if_match(
    int la, int lb, int lc, int ld,
    unsigned int max_tasks,
    cudaStream_t stream,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* d_Da,
    const double* d_Db,
    const std::uint8_t* d_sym,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* d_hess)
{
    if (la != La || lb != Lb || lc != Lc || ld != Ld || max_tasks == 0u) return;
    constexpr unsigned int kThreads = Deriv2Tier1Config<La, Lb, Lc, Ld>::kThreads;
    const unsigned int blocks = (max_tasks + kThreads - 1u) / kThreads;
    deriv2_tier1_fast_kernel<La, Lb, Lc, Ld><<<blocks, kThreads, 0, stream>>>(
        d_tasks, d_num_tasks, d_shell_pairs, d_shells, d_prim_pairs,
        rsh, prescale, tables, nbf, natoms,
        d_Da, d_Db, d_sym, host_da_sym, host_db_sym, j_scale, k_scale, d_hess);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_deriv2_tier1_dispatch(
    int la, int lb, int lc, int ld,
    unsigned int max_tasks,
    cudaStream_t stream,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* d_Da,
    const double* d_Db,
    const std::uint8_t* d_sym,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* d_hess)
{
#define LIBAOINT_TRY_D2_T1(A, B, C, D_AM) \
    launch_deriv2_tier1_if_match<A, B, C, D_AM>( \
        la, lb, lc, ld, max_tasks, stream, d_tasks, d_num_tasks, \
        d_shell_pairs, d_shells, d_prim_pairs, rsh, prescale, tables, \
        nbf, natoms, d_Da, d_Db, d_sym, host_da_sym, host_db_sym, j_scale, k_scale, d_hess)

    LIBAOINT_TRY_D2_T1(0, 0, 0, 0);
    LIBAOINT_TRY_D2_T1(1, 0, 0, 0); LIBAOINT_TRY_D2_T1(0, 1, 0, 0);
    LIBAOINT_TRY_D2_T1(0, 0, 1, 0); LIBAOINT_TRY_D2_T1(0, 0, 0, 1);
    LIBAOINT_TRY_D2_T1(2, 0, 0, 0); LIBAOINT_TRY_D2_T1(0, 2, 0, 0);
    LIBAOINT_TRY_D2_T1(0, 0, 2, 0); LIBAOINT_TRY_D2_T1(0, 0, 0, 2);
    LIBAOINT_TRY_D2_T1(1, 1, 0, 0); LIBAOINT_TRY_D2_T1(1, 0, 1, 0); LIBAOINT_TRY_D2_T1(1, 0, 0, 1);
    LIBAOINT_TRY_D2_T1(0, 1, 1, 0); LIBAOINT_TRY_D2_T1(0, 1, 0, 1); LIBAOINT_TRY_D2_T1(0, 0, 1, 1);

#undef LIBAOINT_TRY_D2_T1
}

__global__ void deriv2_tier2_block_rys_kernel(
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
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    std::size_t cart_stride,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    double* __restrict__ d_hess)
{
    __shared__ double s_vrr[3 * kMaxDeriv2VrrAxis];
    __shared__ double s_warp_red[4][kMaxDeriv2KeptTri];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;
    __shared__ int s_skip_quartet;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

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
        const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0 || plan.n_kept_tri <= 0) continue;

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
             idx += kDeriv2Tier2Threads) {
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

        const double* w_cart = block_transform_4axis_transpose_device(
            si.l, sj.l, sk.l, sl.l,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, buf0, buf1);

        const int na = gpu_ncart(si.l);
        const int nb = gpu_ncart(sj.l);
        const int nc = gpu_ncart(sk.l);
        const int nd = gpu_ncart(sl.l);
        const int ncd = nc * nd;
        const int nbcd = nb * ncd;
        const int ncart4 = na * nbcd;

        const int la_ext = si.l + static_cast<int>(plan.ext_pos[0]);
        const int lb_ext = sj.l + static_cast<int>(plan.ext_pos[1]);
        const int lc_ext = sk.l + static_cast<int>(plan.ext_pos[2]);
        const int ld_ext = sl.l + static_cast<int>(plan.ext_pos[3]);

        const int s_j = la_ext + 1;
        const int s_k = (lb_ext + 1) * s_j;
        const int s_l = (lc_ext + 1) * s_k;
        const int vrr_vol = (ld_ext + 1) * s_l;
        const int step_pos[4] = {1, s_j, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + vrr_vol;
        double* vrr_z = s_vrr + 2 * vrr_vol;

        const int nroots = (si.l + sj.l + sk.l + sl.l + 2) / 2 + 1;
        double my_hess[kMaxDeriv2KeptTri]{};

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
                         idx += kDeriv2Tier2Threads) {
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

                        accumulate_cart_deriv2_kept_hess_device(
                            plan, wv, vrr_x, vrr_y, vrr_z, ex, ey, ez,
                            step_pos, pw_x, pw_y, pw_z, two_a, my_hess);
                    }
                    __syncthreads();
                }
            }
        }

        for (int t = 0; t < plan.n_kept_tri; ++t) {
            const double v = warp_reduce_sum_f64(my_hess[t]);
            if (lane == 0) s_warp_red[warp_id][t] = v;
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            double block_hess[kMaxDeriv2KeptTri];
            for (int t = 0; t < plan.n_kept_tri; ++t) {
                block_hess[t] =
                    s_warp_red[0][t] + s_warp_red[1][t] +
                    s_warp_red[2][t] + s_warp_red[3][t];
            }
            finalize_and_scatter_quartet_deriv2_device(plan, block_hess, natoms, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. 2-Warp (`64` threads = 2 quartets/block) AO-Hermite `deriv2` kernel
//    (`la..ld <= 2`, `dim_bra * dim_ket <= 625`, packed SMEM `s_H_warp[2][45]`,
//     `< 47.2 KB` shared memory -> 2 blocks/SM!).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv2WarpBufCap = 650;
inline constexpr int kDeriv2WarpD1InCap = 350;
inline constexpr int kDeriv2WarpScratchCap = 1056;

__device__ inline void eval_deriv2_outer_pass_warp_w_device(
    int lane,
    bool ket_outer,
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
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double* __restrict__ s_H) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2WarpBufCap / dim_in;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const double op_cx = o_pp[io].center[0];
        const double op_cy = o_pp[io].center[1];
        const double op_cz = o_pp[io].center[2];
        const double op_zeta = o_pp[io].zeta;
        const double op_hinv = o_pp[io].half_inv;
        const double op_pref = o_pp[io].pref;
        const double op_ta1 = o_pp[io].two_alpha_a;
        const double op_ta2 = o_pp[io].two_alpha_b;
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - i_pp[ii].center[0],
                    op_cy - i_pp[ii].center[1],
                    op_cz - i_pp[ii].center[2],
                };
                const double ip_zeta = i_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<32>(
                    lane, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncwarp(kFullMask);
            }

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * kGenHermiteEAxisSize);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    if (tp >= 2) my_cm6[0] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 2, up, vp) * dim_out + ao), u_val, my_cm6[0]);
                    if (tp >= 1 && up >= 1) my_cm6[1] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up - 1, vp) * dim_out + ao), u_val, my_cm6[1]);
                    if (tp >= 1 && vp >= 1) my_cm6[2] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up, vp - 1) * dim_out + ao), u_val, my_cm6[2]);
                    if (up >= 2) my_cm6[3] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 2, vp) * dim_out + ao), u_val, my_cm6[3]);
                    if (up >= 1 && vp >= 1) my_cm6[4] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 1, vp - 1) * dim_out + ao), u_val, my_cm6[4]);
                    if (vp >= 2) my_cm6[5] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up, vp - 2) * dim_out + ao), u_val, my_cm6[5]);
                }

                if (want_d_out) {
                    const double uv = op_pref * u_val;
                    double d2_6[6], dcm_9[9];
                    eval_pair_csr_d2_and_cm_device(
                        ao / do2, ao % do2, tp, up, vp,
                        d1_f, d2_f, op_ta1, op_ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                        d2_6, dcm_9);
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < 6; ++k) my_oa2_6[k] = std::fma(uv, d2_6[k], my_oa2_6[k]);
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < 9; ++k) my_oacm[k] = std::fma(uv, dcm_9[k], my_oacm[k]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    if (want_cm) {
        double* dst_cm = s_H + kDeriv2HOffCm;
        for (int k = 0; k < 6; ++k) {
            const double v = warp_reduce_sum_f64(my_cm6[k]);
            if (lane == 0) dst_cm[k] = v;
        }
    }
    if (want_d_out) {
        double* dst_aa = s_H + (ket_outer ? kDeriv2HOffKaa : kDeriv2HOffBaa);
        double* dst_acm = s_H + (ket_outer ? kDeriv2HOffKacm : kDeriv2HOffBacm);
        for (int k = 0; k < 6; ++k) {
            const double v = warp_reduce_sum_f64(my_oa2_6[k]);
            if (lane == 0) dst_aa[k] = v;
        }
        for (int k = 0; k < 9; ++k) {
            const double v = warp_reduce_sum_f64(my_oacm[k]);
            if (lane == 0) dst_acm[k] = v;
        }
    }
    __syncwarp(kFullMask);
}

__device__ inline void eval_deriv2_cross_pass_warp_w_device(
    int lane,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr_b1,
    const GpuAxisCsrL3& s_csr_b2,
    const GpuAxisCsrL3& s_csr_k1,
    const GpuAxisCsrL3& s_csr_k2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double* __restrict__ s_H) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do2 = sb2.dim_out;
    const int dim_out = sb1.dim_out * do2;
    const int di2 = sk2.dim_out;
    const int dim_in = sk1.dim_out * di2;

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2WarpBufCap / dim_in3;
    const int q_tile = kDeriv2WarpD1InCap / dim_in3;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[9]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const double op_cx = b_pp[io].center[0];
        const double op_cy = b_pp[io].center[1];
        const double op_cz = b_pp[io].center[2];
        const double op_zeta = b_pp[io].zeta;
        const double op_hinv = b_pp[io].half_inv;
        const double op_pref = b_pp[io].pref;
        const double op_ta1 = b_pp[io].two_alpha_a;
        const double op_ta2 = b_pp[io].two_alpha_b;

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - k_pp[ii].center[0],
                    op_cy - k_pp[ii].center[1],
                    op_cz - k_pp[ii].center[2],
                };
                const double ip_zeta = k_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                double* s_ket_e_ax = s_scratch + nh_r;
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        k_pp[ii].half_inv,
                        k_pp[ii].minus_first[lane], k_pp[ii].minus_second[lane],
                        s_ket_e_ax + lane * kDeriv2KetD1AxisStride);
                }
                __syncwarp(kFullMask);

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = k_pp[ii].pref;
                const double kta1 = k_pp[ii].two_alpha_a;
                const double kta2 = k_pp[ii].two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = lane; idx < d1_tot; idx += 32) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        eval_pair_csr_d1_3_device(
                            ai / di2, ai % di2, tq, uq, vq,
                            kd1, kd2, kta1, kta2, Kx, Ky, Kz, s_csr_k1, s_csr_k2,
                            sum0, sum1, sum2);
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncwarp(kFullMask);

                    accumulate_hermite_cross_stage1_4wide_device<32>(
                        lane, p0, p_cnt, q0, q_cnt, dim_in, s_tuv, s_scratch, s_D1_in, s_S);
                    __syncwarp(kFullMask);
                }
            }

            double* s_e_ax = s_scratch;
            if (lane < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op_hinv,
                    b_pp[io].minus_first[lane], b_pp[io].minus_second[lane],
                    s_e_ax + lane * kGenHermiteEAxisSize);
            }
            __syncwarp(kFullMask);

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row0 = s_S + r_p * dim_in;
                const double* s_row1 = s_row0 + s_stride;
                const double* s_row2 = s_row1 + s_stride;
                const double* w_ao = s_W + ao * dim_in;
                double u0 = 0.0, u1 = 0.0, u2 = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const double wv = w_ao[ai];
                    u0 = std::fma(wv, s_row0[ai], u0);
                    u1 = std::fma(wv, s_row1[ai], u1);
                    u2 = std::fma(wv, s_row2[ai], u2);
                }
                if (u0 == 0.0 && u1 == 0.0 && u2 == 0.0) continue;

                const int p = p0 + r_p;
                double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                eval_pair_csr_d1_3_device(
                    ao / do2, ao % do2,
                    static_cast<int>(s_tuv[p][0]),
                    static_cast<int>(s_tuv[p][1]),
                    static_cast<int>(s_tuv[p][2]),
                    bd1, bd2, op_ta1, op_ta2, Ex, Ey, Ez, s_csr_b1, s_csr_b2,
                    dx_s, dy_s, dz_s);

                const double uv0 = op_pref * u0;
                const double uv1 = op_pref * u1;
                const double uv2 = op_pref * u2;
                my_cross[0] = std::fma(uv0, dx_s, my_cross[0]);
                my_cross[3] = std::fma(uv0, dy_s, my_cross[3]);
                my_cross[6] = std::fma(uv0, dz_s, my_cross[6]);
                my_cross[1] = std::fma(uv1, dx_s, my_cross[1]);
                my_cross[4] = std::fma(uv1, dy_s, my_cross[4]);
                my_cross[7] = std::fma(uv1, dz_s, my_cross[7]);
                my_cross[2] = std::fma(uv2, dx_s, my_cross[2]);
                my_cross[5] = std::fma(uv2, dy_s, my_cross[5]);
                my_cross[8] = std::fma(uv2, dz_s, my_cross[8]);
            }
            __syncwarp(kFullMask);
        }
    }

    double* dst_x = s_H + kDeriv2HOffCross;
    for (int k = 0; k < 9; ++k) {
        const double v = warp_reduce_sum_f64(my_cross[k]);
        if (lane == 0) dst_x[k] = v;
    }
    __syncwarp(kFullMask);
}

__global__ __launch_bounds__(64, 2) void deriv2_hermite_2warp_w_kernel(
    int max_pair_ord2,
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
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S_warp[2][kDeriv2WarpBufCap];
    __shared__ double s_W_warp[2][625];
    __shared__ double s_D1_in_warp[2][kDeriv2WarpD1InCap];
    __shared__ double s_scratch_warp[2][kDeriv2WarpScratchCap];
    __shared__ double s_G_warp[2][16];
    __shared__ double s_H_warp[2][kDeriv2SharedHElems];
    __shared__ GpuAxisCsrL3 s_csr_tab[3][4];
    __shared__ std::uint8_t s_tuv[84][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 12) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord2, *tables.hermite12, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 2u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 2u;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_D1_in = s_D1_in_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];
    double* s_H = s_H_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const int di_b = sj.dim_out;
        const int di_d = sl.dim_out;
        const int dim_bra = si.dim_out * di_b;
        const int dim_ket = sk.dim_out * di_d;
        const int tot_w = dim_bra * dim_ket;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double my_w_l1 = 0.0;
        for (int idx = lane; idx < tot_w; idx += 32) {
            const int ab = idx / dim_ket;
            const int cd = idx % dim_ket;
            const std::size_t mu = off_i + static_cast<std::size_t>(ab / di_b);
            const std::size_t nu = off_j + static_cast<std::size_t>(ab % di_b);
            const std::size_t kap = off_k + static_cast<std::size_t>(cd / di_d);
            const std::size_t lam = off_l + static_cast<std::size_t>(cd % di_d);
            const double wv = compute_uhf_quartet_energy_weight_elem_device(
                nbf, mu, nu, kap, lam,
                D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
            s_W[idx] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (!(__shfl_sync(kFullMask, my_w_l1, 0) > 0.0)) continue;

        for (int idx = lane; idx < kDeriv2SharedHElems; idx += 32) s_H[idx] = 0.0;
        __syncwarp(kFullMask);

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            eval_deriv2_outer_pass_warp_w_device(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d_out, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, s_H);
        }

        if (self_pair && !bra_same && lane == 0) {
            for (int k = 0; k < 6; ++k) s_H[kDeriv2HOffKaa + k] = s_H[kDeriv2HOffBaa + k];
            for (int k = 0; k < 9; ++k) s_H[kDeriv2HOffKacm + k] = s_H[kDeriv2HOffBacm + k];
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_warp_w_device(
                lane, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                diff2_bra, diff2_ket,
                s_tuv,
                s_csr_tab[si.l][si.axis_mode & 3],
                s_csr_tab[sj.l][sj.axis_mode & 3],
                s_csr_tab[sk.l][sk.axis_mode & 3],
                s_csr_tab[sl.l][sl.axis_mode & 3],
                s_W, s_S, s_D1_in, s_scratch, s_G, s_H);
        }

        for (int idx = lane; idx < 144; idx += 32) s_S[idx] = 0.0;
        __syncwarp(kFullMask);

        if (lane == 0) {
            assemble_and_scatter_deriv2_quartet_hess_device(
                atoms, bra_same, ket_same, diff2_bra, diff2_ket,
                s_H, s_S, s_S + 144, natoms, d_hess);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 4. 128-thread block-cooperative AO-Hermite `deriv2` kernel (`la..ld <= 4`,
//    `L_r <= 18`, `0 B` DRAM scratch, packed SMEM `s_H[45]`, `< 47.5 KB` SMEM).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv2BlockBufCap = 2400;
inline constexpr int kDeriv2BlockScratchCap = 2112;
inline constexpr int kDeriv2BlockD1InCap = 900;

__device__ inline void eval_deriv2_outer_pass_block_device(
    int tid,
    bool ket_outer,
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
    std::size_t nbf,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k,
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double* __restrict__ s_H) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

    if (want_d_out && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2BlockBufCap / dim_in;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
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

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d_out ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                compute_factorized_energy_u_row_coop_device<128>(
                    tid, s_S + r_p * dim_in,
                    do1, do2, di1, di2,
                    off_o1, off_o2, off_i1, off_i2,
                    nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                    c_j, c_k_sym, c_k_gen, has_j, has_k,
                    s_T, s_u_row, vj_shared);

                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    const int p_xx = (tp >= 2) ? gpu_hermite_index(tp - 2, up, vp) : -1;
                    const int p_xy = (tp >= 1 && up >= 1) ? gpu_hermite_index(tp - 1, up - 1, vp) : -1;
                    const int p_xz = (tp >= 1 && vp >= 1) ? gpu_hermite_index(tp - 1, up, vp - 1) : -1;
                    const int p_yy = (up >= 2) ? gpu_hermite_index(tp, up - 2, vp) : -1;
                    const int p_yz = (up >= 1 && vp >= 1) ? gpu_hermite_index(tp, up - 1, vp - 1) : -1;
                    const int p_zz = (vp >= 2) ? gpu_hermite_index(tp, up, vp - 2) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (p_xx >= 0) my_cm6[0] = std::fma(gpu_ldg(g_e_out + p_xx * dim_out + ao), uv, my_cm6[0]);
                        if (p_xy >= 0) my_cm6[1] = std::fma(gpu_ldg(g_e_out + p_xy * dim_out + ao), uv, my_cm6[1]);
                        if (p_xz >= 0) my_cm6[2] = std::fma(gpu_ldg(g_e_out + p_xz * dim_out + ao), uv, my_cm6[2]);
                        if (p_yy >= 0) my_cm6[3] = std::fma(gpu_ldg(g_e_out + p_yy * dim_out + ao), uv, my_cm6[3]);
                        if (p_yz >= 0) my_cm6[4] = std::fma(gpu_ldg(g_e_out + p_yz * dim_out + ao), uv, my_cm6[4]);
                        if (p_zz >= 0) my_cm6[5] = std::fma(gpu_ldg(g_e_out + p_zz * dim_out + ao), uv, my_cm6[5]);
                    }
                }

                if (want_d_out) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        double d2_6[6], dcm_9[9];
                        eval_pair_csr_d2_and_cm_device(
                            ao / do2, ao % do2, tp, up, vp,
                            d1_f, d2_f, ta1, ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                            d2_6, dcm_9);
                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < 6; ++k) my_oa2_6[k] = std::fma(uv, d2_6[k], my_oa2_6[k]);
                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < 9; ++k) my_oacm[k] = std::fma(uv, dcm_9[k], my_oacm[k]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;

    if (want_cm || want_d_out) {
        for (int k = 0; k < 6; ++k) {
            const double v1 = want_cm ? warp_reduce_sum_f64(my_cm6[k]) : 0.0;
            const double v2 = want_d_out ? warp_reduce_sum_f64(my_oa2_6[k]) : 0.0;
            if (lane == 0) {
                s_red[wid][k] = v1;
                s_red[wid][6 + k] = v2;
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (want_cm) {
                double* dst_cm = s_H + kDeriv2HOffCm;
                for (int k = 0; k < 6; ++k) {
                    dst_cm[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
                }
            }
            if (want_d_out) {
                double* dst_aa = s_H + (ket_outer ? kDeriv2HOffKaa : kDeriv2HOffBaa);
                for (int k = 0; k < 6; ++k) {
                    dst_aa[k] = s_red[0][6 + k] + s_red[1][6 + k] + s_red[2][6 + k] + s_red[3][6 + k];
                }
            }
        }
        __syncthreads();
    }

    if (want_d_out) {
        for (int k = 0; k < 9; ++k) {
            const double v = warp_reduce_sum_f64(my_oacm[k]);
            if (lane == 0) s_red[wid][k] = v;
        }
        __syncthreads();
        if (tid == 0) {
            double* dst_acm = s_H + (ket_outer ? kDeriv2HOffKacm : kDeriv2HOffBacm);
            for (int k = 0; k < 9; ++k) {
                dst_acm[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
            }
        }
        __syncthreads();
    }
}

__device__ inline void eval_deriv2_cross_pass_block_device(
    int tid,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k,
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr_b1,
    GpuSmallAxisCsr& s_csr_b2,
    GpuSmallAxisCsr& s_csr_k1,
    GpuSmallAxisCsr& s_csr_k2,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double* __restrict__ s_H) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do1 = sb1.dim_out;
    const int do2 = sb2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = sk1.dim_out;
    const int di2 = sk2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(sb1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(sb2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(sk1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(sk2.bf_offset);

    if (tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            sb1.l, static_cast<GpuAxisMode>(sb1.axis_mode), ftab, s_csr_b1);
        init_small_axis_csr_serial_device(
            sb2.l, static_cast<GpuAxisMode>(sb2.axis_mode), ftab, s_csr_b2);
        init_small_axis_csr_serial_device(
            sk1.l, static_cast<GpuAxisMode>(sk1.axis_mode), ftab, s_csr_k1);
        init_small_axis_csr_serial_device(
            sk2.l, static_cast<GpuAxisMode>(sk2.axis_mode), ftab, s_csr_k2);
    }
    __syncthreads();

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2BlockBufCap / dim_in3;
    const int q_tile = kDeriv2BlockD1InCap / dim_in3;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[9]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = b_pp[io];

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = k_pp[ii];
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

                double* s_ket_e_ax = s_scratch + nh_r;
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        ip.half_inv,
                        ip.minus_first[tid], ip.minus_second[tid],
                        s_ket_e_ax + tid * kDeriv2KetD1AxisStride);
                }
                __syncthreads();

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = ip.pref;
                const double kta1 = ip.two_alpha_a;
                const double kta2 = ip.two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = tid; idx < d1_tot; idx += 128) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        eval_pair_csr_d1_3_device(
                            ai / di2, ai % di2, tq, uq, vq,
                            kd1, kd2, kta1, kta2, Kx, Ky, Kz, s_csr_k1, s_csr_k2,
                            sum0, sum1, sum2);
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncthreads();

                    accumulate_hermite_cross_stage1_4wide_device<128>(
                        tid, p0, p_cnt, q0, q_cnt, dim_in, s_tuv, s_scratch, s_D1_in, s_S);
                    __syncthreads();
                }
            }

            double* s_e_ax = s_scratch;
            if (tid < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op.half_inv,
                    op.minus_first[tid], op.minus_second[tid],
                    s_e_ax + tid * kGenHermiteEAxisSize);
            }
            __syncthreads();

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = s_scratch + 3 * kGenHermiteEAxisSize;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const double pref = op.pref;
                const double ta1 = op.two_alpha_a;
                const double ta2 = op.two_alpha_b;

                double dx0 = 0.0, dy0 = 0.0, dz0 = 0.0;
                double dx1 = 0.0, dy1 = 0.0, dz1 = 0.0;
                for (int slot = 0; slot < 2; ++slot) {
                    const int ao = tid + slot * 128;
                    if (ao >= dim_out) break;
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    eval_pair_csr_d1_3_device(
                        ao / do2, ao % do2, tp, up, vp,
                        bd1, bd2, ta1, ta2, Ex, Ey, Ez, s_csr_b1, s_csr_b2,
                        dx_s, dy_s, dz_s);
                    if (slot == 0) {
                        dx0 = dx_s; dy0 = dy_s; dz0 = dz_s;
                    } else {
                        dx1 = dx_s; dy1 = dy_s; dz1 = dz_s;
                    }
                }

                for (int beta = 0; beta < 3; ++beta) {
                    compute_factorized_energy_u_row_coop_device<128>(
                        tid, s_S + (beta * p_cnt + r_p) * dim_in,
                        do1, do2, di1, di2,
                        off_o1, off_o2, off_i1, off_i2,
                        nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k,
                        s_T, s_u_row, vj_shared);
                    if (tid < dim_out) {
                        const double uv0 = pref * s_u_row[tid];
                        my_cross[0 + beta] = std::fma(uv0, dx0, my_cross[0 + beta]);
                        my_cross[3 + beta] = std::fma(uv0, dy0, my_cross[3 + beta]);
                        my_cross[6 + beta] = std::fma(uv0, dz0, my_cross[6 + beta]);
                    }
                    if (tid + 128 < dim_out) {
                        const double uv1 = pref * s_u_row[tid + 128];
                        my_cross[0 + beta] = std::fma(uv1, dx1, my_cross[0 + beta]);
                        my_cross[3 + beta] = std::fma(uv1, dy1, my_cross[3 + beta]);
                        my_cross[6 + beta] = std::fma(uv1, dz1, my_cross[6 + beta]);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int k = 0; k < 9; ++k) {
        const double v = warp_reduce_sum_f64(my_cross[k]);
        if (lane == 0) s_red[wid][k] = v;
    }
    __syncthreads();
    if (tid == 0) {
        double* dst_x = s_H + kDeriv2HOffCross;
        for (int k = 0; k < 9; ++k) {
            dst_x[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(128, 2) void deriv2_hermite_block_kernel(
    int max_pair_ord2,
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
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S[kDeriv2BlockBufCap];
    __shared__ double s_scratch[kDeriv2BlockScratchCap];
    __shared__ double s_D1_in[kDeriv2BlockD1InCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ GpuSmallAxisCsr s_csr_in1;
    __shared__ GpuSmallAxisCsr s_csr_in2;
    __shared__ std::uint8_t s_tuv[286][3];
    __shared__ double s_red[4][16];
    __shared__ double s_G[22];
    __shared__ double s_H[kDeriv2SharedHElems];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord2, *tables.hermite24, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        if (tid < kDeriv2SharedHElems) s_H[tid] = 0.0;
        __syncthreads();

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            eval_deriv2_outer_pass_block_device(
                tid, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                ket_outer ? sk : si,
                ket_outer ? sl : sj,
                ket_outer ? si : sk,
                ket_outer ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                want_cm, want_d_out, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, s_H);
        }

        if (self_pair && !bra_same && tid == 0) {
            for (int k = 0; k < 6; ++k) s_H[kDeriv2HOffKaa + k] = s_H[kDeriv2HOffBaa + k];
            for (int k = 0; k < 9; ++k) s_H[kDeriv2HOffKacm + k] = s_H[kDeriv2HOffBacm + k];
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_block_device(
                tid, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                diff2_bra, diff2_ket,
                s_tuv, s_csr1, s_csr2, s_csr_in1, s_csr_in2,
                s_S, s_D1_in, s_scratch, s_G, s_red, s_H);
        }

        for (int idx = tid; idx < 144; idx += 128) s_S[idx] = 0.0;
        __syncthreads();

        if (tid == 0) {
            assemble_and_scatter_deriv2_quartet_hess_device(
                atoms, bra_same, ket_same, diff2_bra, diff2_ket,
                s_H, s_S, s_S + 144, natoms, d_hess);
        }
        __syncthreads();
    }
}

}  // namespace

void rys_or_general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 2) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 2");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }
    if (!std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(
            std::string(caller) + ": j_scale and k_scale must be finite");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            std::string(caller) + ": bra pair range exceeds [0, num_bra_pairs()]");
    }

    const bool is_uhf = (Db_or_d_Db != nullptr);
    const int natoms = basis.natoms();
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    if (is_uhf) (void)checked_mul_size(2u, mat_elems, caller);
    if (dnorms_alpha != nullptr) validate_shell_block_norms(*dnorms_alpha, basis, caller);
    if (dnorms_beta != nullptr) validate_shell_block_norms(*dnorms_beta, basis, caller);

    std::size_t hess_elems = 0;
    if (natoms > 0) {
        const std::size_t ncoord_tot =
            checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
        hess_elems = checked_mul_size(ncoord_tot, ncoord_tot, caller);
        if (hess_or_d_hess == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null hess_out buffer");
        }
        if (nbf > 0) {
            if (Da_or_d_Da == nullptr) {
                throw std::invalid_argument(std::string(caller) + ": null density matrix");
            }
            if (buffers_overlap(Da_or_d_Da, mat_elems, hess_or_d_hess, hess_elems) ||
                (is_uhf && buffers_overlap(Db_or_d_Db, mat_elems, hess_or_d_hess, hess_elems))) {
                throw std::invalid_argument(
                    std::string(caller) + ": density and hess_out buffers must not overlap");
            }
            if (!io_is_device) {
                validate_host_finite(Da_or_d_Da, mat_elems, "D_alpha", caller);
                if (is_uhf && Db_or_d_Db != Da_or_d_Da) {
                    validate_host_finite(Db_or_d_Db, mat_elems, "D_beta", caller);
                }
            }
        }
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_2body_deriv2_uhf_range_gpu(
            ev, bra_pair_begin, bra_pair_end,
            Da_or_d_Da, Db_or_d_Db, hess_or_d_hess, io_is_device,
            ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
        return;
    }

    if (natoms <= 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
            hess_or_d_hess, 0, hess_elems * sizeof(double), stream));
    } else {
        std::fill_n(hess_or_d_hess, hess_elems, 0.0);
    }

    if (nbf == 0 || ev.is_zero_operator() ||
        (j_scale == 0.0 && k_scale == 0.0) ||
        bra_pair_begin == bra_pair_end) {
        return;
    }

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double scaled_abs_ps = 16.0 * abs_ps;
    const bool can_scale_ps = std::isfinite(scaled_abs_ps);
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0) && can_scale_ps;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/(want_auto_schwarz ? 2 : 0));

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);
    Deriv4cEnergyInputs inputs{};
    if (!prepare_deriv4c_energy_inputs(
            basis, bcache, nbf, mat_elems,
            Da_or_d_Da, Db_or_d_Db, io_is_device,
            dnorms_alpha, dnorms_beta, caller, driver_scope, inputs)) {
        return;
    }

    double* d_hess_dst = io_is_device
        ? hess_or_d_hess
        : driver_scope.zero<double>(hess_elems);

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    const unsigned int max_hermite_blocks =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    std::size_t tier2_cart_stride = 0;
    double* d_tier2_cart = nullptr;
    double* d_tier2_xform = nullptr;
    const bool need_rys_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_nc = gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        d_tier2_cart = driver_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
        d_tier2_xform = driver_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
    }

    const bool use_schwarz_d2 =
        bcache.cached_has_schwarz &&
        bcache.cached_has_deriv1_schwarz &&
        bcache.cached_has_deriv2_schwarz &&
        (eff_cutoff > 0.0) &&
        can_scale_ps;
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);
    const double max_global_efac =
        4.0 * (abs_j + abs_k) * inputs.host_global_l1 * inputs.host_global_l1;

    const AmBucketStats bkt_stats = compute_am_bucket_stats(bcache);

    const unsigned int max_hermite_2warp_blocks =
        static_cast<unsigned int>(std::max(1, 32 * ws_impl.multi_processor_count));

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        if (bkt_stats.max_tri[static_cast<std::size_t>(b_bra)] < bra_pair_begin ||
            bkt_stats.min_tri[static_cast<std::size_t>(b_bra)] >= bra_pair_end) {
            continue;
        }
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
        const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];
        const double bra_s2 = bcache.host_bucket_max_d2_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            if (bkt_stats.min_tri[static_cast<std::size_t>(b_ket)] >
                bkt_stats.max_tri[static_cast<std::size_t>(b_bra)]) {
                continue;
            }
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];
            const double ket_s2 = bcache.host_bucket_max_d2_norm[static_cast<std::size_t>(b_ket)];
            const double bkt_max_d2 =
                std::max({bra_s2 * ket_s0, bra_s1 * ket_s1, bra_s0 * ket_s2});
            const double bkt_max_d2_scaled_ps = bkt_max_d2 * scaled_abs_ps;

            if (use_schwarz_d2 && inputs.d_global_l1 == nullptr &&
                (bkt_max_d2_scaled_ps * max_global_efac < eff_cutoff)) {
                continue;
            }

            const int lc = b_ket / (kGpuMaxL + 1);
            const int ld = b_ket % (kGpuMaxL + 1);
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

                    driver_scope.memset_zero(d_task_count, 1u);
                    {
                        constexpr unsigned int kScrThreads = 256u;
                        const unsigned int scr_blocks =
                            (window_pairs + kScrThreads - 1u) / kScrThreads;
                        deriv2_screen_bucket_window_kernel<<<
                            scr_blocks, kScrThreads, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bra_off, b_win, b_cnt,
                            ket_off, k_win, k_cnt,
                            bra_pair_begin, bra_pair_end,
                            bcache.nshells,
                            inputs.d_pair_max,
                            inputs.d_row_max,
                            inputs.d_global_l1,
                            inputs.host_global_l1,
                            bkt_max_d2_scaled_ps,
                            abs_j, abs_k,
                            use_schwarz_d2, eff_cutoff, scaled_abs_ps,
                            ket_s0, ket_s1, ket_s2,
                            d_tasks,
                            d_task_count);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    const int max_l4 = std::max({la, lb, lc, ld});
                    const int max_w_elems =
                        bkt_stats.max_dim[static_cast<std::size_t>(b_bra)] *
                        bkt_stats.max_dim[static_cast<std::size_t>(b_ket)];
                    if (l_total <= 2) {
                        launch_deriv2_tier1_dispatch(
                            la, lb, lc, ld, window_pairs, stream,
                            d_tasks, d_task_count,
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bcache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                            j_scale, k_scale,
                            d_hess_dst);
                    } else if (have_e_tilde && max_l4 <= 2 && max_w_elems <= 625) {
                        const int max_pair_ord2 = std::max(la + lb, lc + ld) + 2;
                        const unsigned int blocks = std::min(
                            (window_pairs + 1u) / 2u, max_hermite_2warp_blocks);
                        if (blocks > 0) {
                            deriv2_hermite_2warp_w_kernel<<<blocks, 64u, 0, stream>>>(
                                max_pair_ord2,
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                bcache.d_pair_e_offsets.data(),
                                bcache.d_e_tilde.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                inputs.d_Da, inputs.d_Db,
                                inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                                j_scale, k_scale,
                                d_hess_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    } else if (have_e_tilde && max_l4 <= 4) {
                        const int max_pair_ord2 = std::max(la + lb, lc + ld) + 2;
                        const unsigned int blocks =
                            std::min(window_pairs, max_hermite_blocks);
                        if (blocks > 0) {
                            deriv2_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
                                max_pair_ord2,
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                bcache.d_pair_e_offsets.data(),
                                bcache.d_e_tilde.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                inputs.d_Da, inputs.d_Db,
                                inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                                j_scale, k_scale,
                                d_hess_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    } else {
                        const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                        if (blocks > 0) {
                            deriv2_tier2_block_rys_kernel<<<
                                blocks, kDeriv2Tier2Threads, 0, stream>>>(
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                inputs.d_Da, inputs.d_Db,
                                inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                                j_scale, k_scale,
                                tier2_cart_stride,
                                d_tier2_cart,
                                d_tier2_xform,
                                d_hess_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        }
    }

    if (!io_is_device) {
        driver_scope.copy_d2h(hess_or_d_hess, d_hess_dst, hess_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace detail

void contract_2body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2body_deriv2_range(
        ev, 0u, ev.num_bra_pairs(), D, hess_out, ws, j_scale, k_scale, cutoff, dnorms);
}

void contract_2body_deriv2_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_2body_deriv2_uhf_range_gpu(
        ev, bra_pair_begin, bra_pair_end,
        D, /*Db_or_d_Db=*/nullptr, hess_out, /*io_is_device=*/false,
        ws, j_scale, k_scale, cutoff, dnorms, nullptr,
        "libaoint::gpu::contract_2body_deriv2");
}

void contract_2body_deriv2_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    contract_2body_deriv2_uhf_range(
        ev, 0u, ev.num_bra_pairs(),
        D_alpha, D_beta, hess_out, ws,
        j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void contract_2body_deriv2_uhf_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    if (ev.bra_basis().natoms() > 0 && ev.bra_basis().nbf() > 0 && D_beta == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv2_uhf: null spin density matrix");
    }
    detail::rys_or_general_contract_2body_deriv2_uhf_range_gpu(
        ev, bra_pair_begin, bra_pair_end,
        D_alpha, D_beta, hess_out, /*io_is_device=*/false,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta,
        "libaoint::gpu::contract_2body_deriv2_uhf");
}

}  // namespace libaoint::gpu
