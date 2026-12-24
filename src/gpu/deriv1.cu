// SPDX-License-Identifier: Apache-2.0
//
// Unified CUDA GPU 4-centre 1st nuclear derivative contraction driver (RHF &
// UHF, host & zero-copy device I/O) with Tier-1 (`L_total <= 3`, 1-thread/quartet)
// and Tier-2 (`L_total > 3`, 128-thread cooperative block/quartet) transposed-
// weight Direct Rys evaluation and translational-invariance omission.

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "deriv1_kernels.cuh"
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

inline constexpr int kDeriv1Tier2Threads = 128;
inline constexpr int kDeriv1SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32.0 KB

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
    const double* __restrict__ d_global_l1_max_opt,
    double host_global_l1_max,
    double bkt_max_d1_abs_ps,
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
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? *d_global_l1_max_opt : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    if (use_schwarz_d1 && half_eff_cutoff > 0.0) {
        const double max_global_efac =
            4.0 * (abs_j_scale + abs_k_scale) * global_l1_max * global_l1_max;
        if (bkt_max_d1_abs_ps * max_global_efac < half_eff_cutoff) return;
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

template <int La, int Lb, int Lc, int Ld>
struct Deriv1Tier1Config {
    static constexpr int kNCart4 =
        gpu_ncart(La) * gpu_ncart(Lb) * gpu_ncart(Lc) * gpu_ncart(Ld);
    static constexpr int kVrrCap = deriv1_max_vrr_vol(La, Lb, Lc, Ld);
    static constexpr bool kSharedW = (kNCart4 + 3 * kVrrCap <= 188);
    static constexpr int kRawCols = 3 * kVrrCap + (kSharedW ? kNCart4 : 0);
    static constexpr int kStride = kRawCols | 1;
    static constexpr unsigned int kThreads = (kStride <= 95) ? 64u : 32u;
    static constexpr int kMinBlocks = (kThreads * kStride * 8 <= 24576) ? 3 : 2;
    static_assert(kThreads * kStride * sizeof(double) <= 49152u,
                  "Tier-1 deriv1 static shared memory must stay <= 48 KB");
};

template <int La, int Lb, int Lc, int Ld>
__global__ __launch_bounds__(
    Deriv1Tier1Config<La, Lb, Lc, Ld>::kThreads,
    Deriv1Tier1Config<La, Lb, Lc, Ld>::kMinBlocks)
void deriv1_tier1_fast_kernel(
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
    double* __restrict__ d_grad)
{
    using Cfg = Deriv1Tier1Config<La, Lb, Lc, Ld>;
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
    double* my_w_opt = Cfg::kSharedW ? (my_slot + 3 * Cfg::kVrrCap) : nullptr;

    const QuartetTask qt = tasks[tid];
    evaluate_and_contract_deriv1_tier1_static_device<La, Lb, Lc, Ld>(
        shell_pairs[qt.bra_pair_idx],
        shell_pairs[qt.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, natoms, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale,
        my_slot, my_w_opt, d_grad);
}

template <int La, int Lb, int Lc, int Ld>
inline void launch_deriv1_tier1_if_match(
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
    double* d_grad)
{
    if (la != La || lb != Lb || lc != Lc || ld != Ld || max_tasks == 0u) return;
    constexpr unsigned int kThreads = Deriv1Tier1Config<La, Lb, Lc, Ld>::kThreads;
    const unsigned int blocks = (max_tasks + kThreads - 1u) / kThreads;
    deriv1_tier1_fast_kernel<La, Lb, Lc, Ld><<<blocks, kThreads, 0, stream>>>(
        d_tasks, d_num_tasks, d_shell_pairs, d_shells, d_prim_pairs,
        rsh, prescale, tables, nbf, natoms,
        d_Da, d_Db, d_sym, host_da_sym, host_db_sym, j_scale, k_scale, d_grad);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_deriv1_tier1_dispatch(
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
    double* d_grad)
{
#define LIBAOINT_TRY_D1_T1(A, B, C, D_AM) \
    launch_deriv1_tier1_if_match<A, B, C, D_AM>( \
        la, lb, lc, ld, max_tasks, stream, d_tasks, d_num_tasks, \
        d_shell_pairs, d_shells, d_prim_pairs, rsh, prescale, tables, \
        nbf, natoms, d_Da, d_Db, d_sym, host_da_sym, host_db_sym, j_scale, k_scale, d_grad)

    LIBAOINT_TRY_D1_T1(1, 0, 0, 0); LIBAOINT_TRY_D1_T1(0, 1, 0, 0);
    LIBAOINT_TRY_D1_T1(0, 0, 1, 0); LIBAOINT_TRY_D1_T1(0, 0, 0, 1);
    LIBAOINT_TRY_D1_T1(2, 0, 0, 0); LIBAOINT_TRY_D1_T1(0, 2, 0, 0);
    LIBAOINT_TRY_D1_T1(0, 0, 2, 0); LIBAOINT_TRY_D1_T1(0, 0, 0, 2);
    LIBAOINT_TRY_D1_T1(1, 1, 0, 0); LIBAOINT_TRY_D1_T1(1, 0, 1, 0); LIBAOINT_TRY_D1_T1(1, 0, 0, 1);
    LIBAOINT_TRY_D1_T1(0, 1, 1, 0); LIBAOINT_TRY_D1_T1(0, 1, 0, 1); LIBAOINT_TRY_D1_T1(0, 0, 1, 1);
    LIBAOINT_TRY_D1_T1(3, 0, 0, 0); LIBAOINT_TRY_D1_T1(0, 3, 0, 0);
    LIBAOINT_TRY_D1_T1(0, 0, 3, 0); LIBAOINT_TRY_D1_T1(0, 0, 0, 3);
    LIBAOINT_TRY_D1_T1(2, 1, 0, 0); LIBAOINT_TRY_D1_T1(2, 0, 1, 0); LIBAOINT_TRY_D1_T1(2, 0, 0, 1);
    LIBAOINT_TRY_D1_T1(1, 2, 0, 0); LIBAOINT_TRY_D1_T1(0, 2, 1, 0); LIBAOINT_TRY_D1_T1(0, 2, 0, 1);
    LIBAOINT_TRY_D1_T1(1, 0, 2, 0); LIBAOINT_TRY_D1_T1(0, 1, 2, 0); LIBAOINT_TRY_D1_T1(0, 0, 2, 1);
    LIBAOINT_TRY_D1_T1(1, 0, 0, 2); LIBAOINT_TRY_D1_T1(0, 1, 0, 2); LIBAOINT_TRY_D1_T1(0, 0, 1, 2);
    LIBAOINT_TRY_D1_T1(1, 1, 1, 0); LIBAOINT_TRY_D1_T1(1, 1, 0, 1);
    LIBAOINT_TRY_D1_T1(1, 0, 1, 1); LIBAOINT_TRY_D1_T1(0, 1, 1, 1);
    LIBAOINT_TRY_D1_T1(4, 0, 0, 0); LIBAOINT_TRY_D1_T1(0, 4, 0, 0);
    LIBAOINT_TRY_D1_T1(0, 0, 4, 0); LIBAOINT_TRY_D1_T1(0, 0, 0, 4);
    LIBAOINT_TRY_D1_T1(3, 1, 0, 0); LIBAOINT_TRY_D1_T1(3, 0, 1, 0); LIBAOINT_TRY_D1_T1(3, 0, 0, 1);
    LIBAOINT_TRY_D1_T1(1, 3, 0, 0); LIBAOINT_TRY_D1_T1(0, 3, 1, 0); LIBAOINT_TRY_D1_T1(0, 3, 0, 1);
    LIBAOINT_TRY_D1_T1(1, 0, 3, 0); LIBAOINT_TRY_D1_T1(0, 1, 3, 0); LIBAOINT_TRY_D1_T1(0, 0, 3, 1);
    LIBAOINT_TRY_D1_T1(1, 0, 0, 3); LIBAOINT_TRY_D1_T1(0, 1, 0, 3); LIBAOINT_TRY_D1_T1(0, 0, 1, 3);
    LIBAOINT_TRY_D1_T1(2, 2, 0, 0); LIBAOINT_TRY_D1_T1(2, 0, 2, 0); LIBAOINT_TRY_D1_T1(2, 0, 0, 2);
    LIBAOINT_TRY_D1_T1(0, 2, 2, 0); LIBAOINT_TRY_D1_T1(0, 2, 0, 2); LIBAOINT_TRY_D1_T1(0, 0, 2, 2);
    LIBAOINT_TRY_D1_T1(2, 1, 1, 0); LIBAOINT_TRY_D1_T1(2, 1, 0, 1); LIBAOINT_TRY_D1_T1(2, 0, 1, 1);
    LIBAOINT_TRY_D1_T1(1, 2, 1, 0); LIBAOINT_TRY_D1_T1(1, 2, 0, 1); LIBAOINT_TRY_D1_T1(0, 2, 1, 1);
    LIBAOINT_TRY_D1_T1(1, 1, 2, 0); LIBAOINT_TRY_D1_T1(1, 0, 2, 1); LIBAOINT_TRY_D1_T1(0, 1, 2, 1);
    LIBAOINT_TRY_D1_T1(1, 1, 0, 2); LIBAOINT_TRY_D1_T1(1, 0, 1, 2); LIBAOINT_TRY_D1_T1(0, 1, 1, 2);
    LIBAOINT_TRY_D1_T1(1, 1, 1, 1);

#undef LIBAOINT_TRY_D1_T1
}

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
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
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
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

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

// ---------------------------------------------------------------------------
// 3. Stack-free pure-register `(ss|ss)` 1st-derivative kernel (`L_total == 0`)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8) void deriv1_ssss_hermite_kernel(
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
    double* __restrict__ d_grad)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *d_num_tasks) return;

    const QuartetTask qt = tasks[tid];
    const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
    const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
    if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData si = shells[bp_entry.i];
    const GpuShellData sj = shells[bp_entry.j];
    const GpuShellData sk = shells[kp_entry.i];
    const GpuShellData sl = shells[kp_entry.j];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) return;
    if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) return;

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const double mult =
        gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
    const double c_j = 0.5 * mult * prescale * j_scale;
    const double c_k_sym = -0.25 * mult * prescale * k_scale;
    const double c_k_gen = -0.125 * mult * prescale * k_scale;
    const double w0 = compute_uhf_quartet_energy_weight_elem_device(
        nbf,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        D_alpha, da_is_sym, D_beta, db_is_sym,
        c_j, c_k_sym, c_k_gen, (c_j != 0.0), (k_scale != 0.0));
    if (w0 == 0.0) return;

    const bool bra_same = (atoms[0] == atoms[1]);
    const bool ket_same = (atoms[2] == atoms[3]);
    const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);

    double f_cm[3]{0.0, 0.0, 0.0};
    double f_a[3]{0.0, 0.0, 0.0};
    double f_c[3]{0.0, 0.0, 0.0};

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        const double ta_b = bp.two_alpha_a;
        const double wb = ta_b * bp.half_inv;
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
            const double ex41 = rsqrt_s * rsqrt_s;
            const double rho = (bp.zeta * kp.zeta) * ex41;
            const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
            double G[2];
            eval_r000_static_device<1, false>(
                rho, pq, base_pref, rsh, tables.boys_grid_cheb, G);

            const double g1x = pq[0] * G[1];
            const double g1y = pq[1] * G[1];
            const double g1z = pq[2] * G[1];
            if (!self_pair) {
                f_cm[0] += g1x;
                f_cm[1] += g1y;
                f_cm[2] += g1z;
            }
            if (!bra_same) {
                f_a[0] = std::fma(ta_b * bp.minus_first[0], G[0], std::fma(wb, g1x, f_a[0]));
                f_a[1] = std::fma(ta_b * bp.minus_first[1], G[0], std::fma(wb, g1y, f_a[1]));
                f_a[2] = std::fma(ta_b * bp.minus_first[2], G[0], std::fma(wb, g1z, f_a[2]));
            }
            if (!ket_same && !self_pair) {
                const double ta_k = kp.two_alpha_a;
                const double wk = ta_k * kp.half_inv;
                f_c[0] = std::fma(ta_k * kp.minus_first[0], G[0], std::fma(-wk, g1x, f_c[0]));
                f_c[1] = std::fma(ta_k * kp.minus_first[1], G[0], std::fma(-wk, g1y, f_c[1]));
                f_c[2] = std::fma(ta_k * kp.minus_first[2], G[0], std::fma(-wk, g1z, f_c[2]));
            }
        }
    }

    double f_cm_s[3]{w0 * f_cm[0], w0 * f_cm[1], w0 * f_cm[2]};
    double f_a_s[3]{w0 * f_a[0], w0 * f_a[1], w0 * f_a[2]};
    double f_c_s[3]{w0 * f_c[0], w0 * f_c[1], w0 * f_c[2]};
    double forces[4][3]{};
    assemble_deriv1_quartet_forces_device(
        bra_same, ket_same, self_pair, false, false, f_cm_s, f_a_s, f_c_s, forces);
    scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
}

// ---------------------------------------------------------------------------
// 4. Multi-Warp (`NWarps` = 4 or 2) AO-Hermite `d1` kernel (`la..ld <= 3`)
// ---------------------------------------------------------------------------
template <int MaxS, int EAxisStride>
__device__ inline void eval_deriv1_outer_pass_warp_w_device(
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
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = MaxS / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};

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

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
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
            if (want_d1) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * EAxisStride);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + EAxisStride;
            const double* Ez = s_e_ax + 2 * EAxisStride;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                    }
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                    }
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp > 0)) {
                    if (tp > 0) {
                        const int px = gpu_hermite_index(tp - 1, up, vp);
                        my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), u_val, my_cm[0]);
                    }
                    if (up > 0) {
                        const int py = gpu_hermite_index(tp, up - 1, vp);
                        my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), u_val, my_cm[1]);
                    }
                    if (vp > 0) {
                        const int pz = gpu_hermite_index(tp, up, vp - 1);
                        my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), u_val, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double uv = op_pref * u_val;
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    eval_pair_csr_d1_3_device(
                        ao / do2, ao % do2, tp, up, vp,
                        d1_flag, d2_flag, op_ta1, op_ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                        dx_s, dy_s, dz_s);
                    my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                    my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                    my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        out_f_cm[ax] = __shfl_sync(kFullMask, v_cm, 0);
        out_f_d1[ax] = __shfl_sync(kFullMask, v_d1, 0);
    }
}

template <int NWarps, int MaxS, int MaxW, int MaxScratch, int EAxisStride, int MaxTuv, int MinBlocksPerSm>
__global__ __launch_bounds__(32 * NWarps, MinBlocksPerSm) void deriv1_hermite_mwarp_w_kernel(
    int max_pair_ord1,
    bool prefer_bra_outer,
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
    double* __restrict__ d_grad)
{
    __shared__ double s_S_warp[NWarps][MaxS];
    __shared__ double s_W_warp[NWarps][MaxW];
    __shared__ double s_scratch_warp[NWarps][MaxScratch];
    __shared__ double s_G_warp[NWarps][16];
    __shared__ GpuAxisCsrL3 s_csr_tab[4][4];
    __shared__ std::uint8_t s_tuv[MaxTuv][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite12, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp =
        blockIdx.x * static_cast<unsigned int>(NWarps) + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * static_cast<unsigned int>(NWarps);
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];

    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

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

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = !prefer_bra_outer;
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_warp_w_device<MaxS, EAxisStride>(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d1, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, p_cm, p_d1);

            if (want_cm) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                }
            }
            if (want_d1) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                    else f_bra_d1[ax] = p_d1[ax];
                }
            }
        }

        if (lane == 0) {
            double forces[4][3]{};
            assemble_deriv1_quartet_forces_device(
                bra_same, ket_same, self_pair, diff2_bra, diff2_ket,
                f_cm_bra, f_bra_d1, f_ket_d1, forces);
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 5. 128-thread block-cooperative AO-Hermite `d1` kernel (`la..ld <= 4`,
//    up to Cartesian `(gg|gg)`, `L_r <= 17`, `0 B` DRAM scratch, `39.1 KB` SMEM).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv1BlockBufCap = 3000;
inline constexpr int kDeriv1BlockScratchCap = 1728;

__device__ inline void eval_deriv1_outer_pass_block_device(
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
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][8],
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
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

    if (want_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv1BlockBufCap / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};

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

            double* s_e_ax = s_scratch;
            if (want_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d1 ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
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

                if (want_cm && (tp + up + vp > 0)) {
                    const int px = (tp > 0) ? gpu_hermite_index(tp - 1, up, vp) : -1;
                    const int py = (up > 0) ? gpu_hermite_index(tp, up - 1, vp) : -1;
                    const int pz = (vp > 0) ? gpu_hermite_index(tp, up, vp - 1) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (px >= 0) my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), uv, my_cm[0]);
                        if (py >= 0) my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), uv, my_cm[1]);
                        if (pz >= 0) my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), uv, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                        eval_pair_csr_d1_3_device(
                            ao / do2, ao % do2, tp, up, vp,
                            d1_flag, d2_flag, ta1, ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                            dx_s, dy_s, dz_s);
                        my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                        my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                        my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        if (lane == 0) {
            s_red[wid][ax] = v_cm;
            s_red[wid][3 + ax] = v_d1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int ax = 0; ax < 3; ++ax) {
            out_f_cm[ax] = s_red[0][ax] + s_red[1][ax] + s_red[2][ax] + s_red[3][ax];
            out_f_d1[ax] = s_red[0][3 + ax] + s_red[1][3 + ax] + s_red[2][3 + ax] + s_red[3][3 + ax];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(128, 2) void deriv1_hermite_block_kernel(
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
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_grad)
{
    __shared__ double s_S[kDeriv1BlockBufCap];
    __shared__ double s_scratch[kDeriv1BlockScratchCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_red[4][8];
    __shared__ double s_G[20];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite24, s_tuv);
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

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_block_device(
                tid,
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
                want_cm, want_d1, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, p_cm, p_d1);

            if (tid == 0) {
                if (want_cm) {
                    LIBAOINT_GPU_UNROLL
                    for (int ax = 0; ax < 3; ++ax) {
                        f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                    }
                }
                if (want_d1) {
                    LIBAOINT_GPU_UNROLL
                    for (int ax = 0; ax < 3; ++ax) {
                        if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                        else f_bra_d1[ax] = p_d1[ax];
                    }
                }
            }
        }

        if (tid == 0) {
            double forces[4][3]{};
            assemble_deriv1_quartet_forces_device(
                bra_same, ket_same, self_pair, diff2_bra, diff2_ket,
                f_cm_bra, f_bra_d1, f_ket_d1, forces);
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncthreads();
    }
}

}  // namespace

void rys_or_general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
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
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 1");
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

    std::size_t ncoord_tot = 0;
    if (natoms > 0) {
        ncoord_tot = checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
        if (grad_or_d_grad == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null grad_out buffer");
        }
        if (nbf > 0) {
            if (Da_or_d_Da == nullptr) {
                throw std::invalid_argument(std::string(caller) + ": null density matrix");
            }
            if (buffers_overlap(Da_or_d_Da, mat_elems, grad_or_d_grad, ncoord_tot) ||
                (is_uhf && buffers_overlap(Db_or_d_Db, mat_elems, grad_or_d_grad, ncoord_tot))) {
                throw std::invalid_argument(
                    std::string(caller) + ": density and grad_out buffers must not overlap");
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
        general_contract_2body_deriv1_uhf_range_gpu(
            ev, bra_pair_begin, bra_pair_end,
            Da_or_d_Da, Db_or_d_Db, grad_or_d_grad, io_is_device,
            ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
        return;
    }

    if (natoms <= 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
            grad_or_d_grad, 0, ncoord_tot * sizeof(double), stream));
    } else {
        std::fill_n(grad_or_d_grad, ncoord_tot, 0.0);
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

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);
    Deriv4cEnergyInputs inputs{};
    if (!prepare_deriv4c_energy_inputs(
            basis, bcache, nbf, mat_elems,
            Da_or_d_Da, Db_or_d_Db, io_is_device,
            dnorms_alpha, dnorms_beta, caller, driver_scope, inputs)) {
        return;
    }

    double* d_grad_dst = io_is_device
        ? grad_or_d_grad
        : driver_scope.zero<double>(ncoord_tot);

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_e_tilde = bcache.ensure_e_tilde_cache(tables_view, stream);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    const unsigned int max_hermite_4warp_blocks =
        static_cast<unsigned int>(std::max(1, 32 * ws_impl.multi_processor_count));
    const unsigned int max_hermite_block_cta =
        static_cast<unsigned int>(std::max(1, 16 * ws_impl.multi_processor_count));

    std::size_t tier2_cart_stride = 0;
    double* d_tier2_cart = nullptr;
    double* d_tier2_xform = nullptr;
    double* d_tier2_vrr = nullptr;
    const bool need_rys_tier2_scratch = (!have_e_tilde) || (bcache.max_l > 4);
    if (need_rys_tier2_scratch && bcache.max_l >= 1 && (4 * bcache.max_l) > 3) {
        const int max_nc = gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        d_tier2_cart = driver_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
        d_tier2_xform = driver_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > kDeriv1SharedVrrMaxAxis) {
            d_tier2_vrr = driver_scope.alloc<double>(max_tier2_blocks * 3u * 2058u);
        }
    }

    const AmBucketStats bkt_stats = compute_am_bucket_stats(bcache);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double half_eff_cutoff = 0.5 * eff_cutoff;
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);
    const double max_global_efac =
        4.0 * (abs_j + abs_k) * inputs.host_global_l1 * inputs.host_global_l1;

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
            const double bkt_max_d1_ps = bkt_max_d1 * abs_ps;

            if (use_schwarz_d1 && inputs.d_global_l1 == nullptr &&
                (bkt_max_d1_ps * max_global_efac < half_eff_cutoff)) {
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
                        deriv1_screen_bucket_window_kernel<<<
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
                            bkt_max_d1_ps,
                            abs_j, abs_k,
                            use_schwarz_d1, half_eff_cutoff, abs_ps,
                            ket_s0, ket_s1,
                            d_tasks,
                            d_task_count);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    const int max_l4 = std::max({la, lb, lc, ld});
                    if (l_total == 0) {
                        constexpr unsigned int kT1Threads = 128u;
                        const unsigned int blocks =
                            (window_pairs + kT1Threads - 1u) / kT1Threads;
                        if (blocks > 0) {
                            deriv1_ssss_hermite_kernel<<<blocks, kT1Threads, 0, stream>>>(
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, natoms,
                                inputs.d_Da, inputs.d_Db,
                                inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                                j_scale, k_scale,
                                d_grad_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    } else if (l_total <= 4) {
                        launch_deriv1_tier1_dispatch(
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
                            d_grad_dst);
                    } else if (have_e_tilde && max_l4 <= 4) {
                        const int l_bra = la + lb;
                        const int l_ket = lc + ld;
                        const int max_pair_ord1 = std::max(l_bra, l_ket) + 1;
                        const int dim_bra = bkt_stats.max_dim[static_cast<std::size_t>(b_bra)];
                        const int dim_ket = bkt_stats.max_dim[static_cast<std::size_t>(b_ket)];
                        const int max_w_elems = dim_bra * dim_ket;
                        const bool prefer_bra_outer =
                            (bkt_stats.avg_npp[static_cast<std::size_t>(b_bra)] <=
                             bkt_stats.avg_npp[static_cast<std::size_t>(b_ket)]);

                        if (max_l4 <= 3 && l_total <= 11 && max_w_elems <= 225) {
                            const unsigned int blocks_4w = std::min(
                                (window_pairs + 3u) / 4u, max_hermite_4warp_blocks);
                            if (blocks_4w > 0) {
                                deriv1_hermite_mwarp_w_kernel<
                                    4, 540, 225, 552, kDeriv1HermiteEAxisStride3, 120, 2>
                                    <<<blocks_4w, 128u, 0, stream>>>(
                                        max_pair_ord1, prefer_bra_outer,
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
                                        d_grad_dst);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (max_l4 <= 3 && l_total <= 11 && max_w_elems <= 625) {
                            const unsigned int blocks_2w = std::min(
                                (window_pairs + 1u) / 2u, max_hermite_4warp_blocks);
                            if (blocks_2w > 0) {
                                deriv1_hermite_mwarp_w_kernel<
                                    2, 1024, 625, 552, kDeriv1HermiteEAxisStride3, 120, 2>
                                    <<<blocks_2w, 64u, 0, stream>>>(
                                        max_pair_ord1, prefer_bra_outer,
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
                                        d_grad_dst);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else {
                            const unsigned int blocks_blk =
                                std::min(window_pairs, max_hermite_block_cta);
                            if (blocks_blk > 0) {
                                deriv1_hermite_block_kernel<<<blocks_blk, 128u, 0, stream>>>(
                                    max_pair_ord1,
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
                                    d_grad_dst);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    } else {
                        const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                        if (blocks > 0) {
                            deriv1_tier2_block_rys_kernel<<<
                                blocks, kDeriv1Tier2Threads, 0, stream>>>(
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
                                d_tier2_vrr,
                                d_grad_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        }
    }

    if (!io_is_device) {
        driver_scope.copy_d2h(grad_or_d_grad, d_grad_dst, ncoord_tot);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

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
    detail::rys_or_general_contract_2body_deriv1_uhf_range_gpu(
        ev, bra_pair_begin, bra_pair_end,
        D, /*Db_or_d_Db=*/nullptr, grad_out, /*io_is_device=*/false,
        ws, j_scale, k_scale, cutoff, dnorms, nullptr,
        "libaoint::gpu::contract_2body_deriv1");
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
    if (ev.bra_basis().natoms() > 0 && ev.bra_basis().nbf() > 0 && D_beta == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_2body_deriv1_uhf: null spin density matrix");
    }
    detail::rys_or_general_contract_2body_deriv1_uhf_range_gpu(
        ev, bra_pair_begin, bra_pair_end,
        D_alpha, D_beta, grad_out, /*io_is_device=*/false,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta,
        "libaoint::gpu::contract_2body_deriv1_uhf");
}

}  // namespace libaoint::gpu
