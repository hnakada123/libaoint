// SPDX-License-Identifier: Apache-2.0
//
// Unified CUDA GPU 4-centre 1st nuclear derivative contraction driver (RHF &
// UHF, host & zero-copy device I/O) with Tier-1 (`L_total <= 3`, 1-thread/quartet)
// and Tier-2 (`L_total > 3`, 128-thread cooperative block/quartet) transposed-
// weight Direct Rys evaluation and translational-invariance omission.

#include "libaoint/gpu/fock.h"

#include "libaoint/config.h"
#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "core/deriv4c_driver_common.hpp"
#include "eri4c/deriv1_kernels.cuh"
#include "eri4c/deriv1_hermite.hpp"
#include "core/driver_common.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "eri4c/eri4c_drivers.hpp"
#include "core/quartet_screening.hpp"
#include "core/workspace_gpu.hpp"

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
    const Deriv4cValidatedMeta meta = validate_deriv4c_energy_args(
        1, ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, grad_or_d_grad, io_is_device,
        j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta,
        "grad_out", caller);
    const BasisContext& basis = ev.bra_basis();
    const int natoms = meta.natoms;
    const std::size_t nbf = meta.nbf;
    const std::size_t mat_elems = meta.mat_elems;
    const std::size_t ncoord_tot = meta.out_elems;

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
                    launch_screen_4c_energy_deriv_window(
                        /*deriv_order=*/1,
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
                        ket_s0, ket_s1, /*ket_s2=*/0.0,
                        d_tasks,
                        d_task_count,
                        stream);

                    const int max_l4 = std::max({la, lb, lc, ld});
                    if (l_total == 0) {
                        const unsigned int blocks = (window_pairs + 127u) / 128u;
                        launch_deriv1_ssss_hermite(
                            blocks, d_tasks, d_task_count,
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bcache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            inputs.d_sym_flags, inputs.host_da_sym, inputs.host_db_sym,
                            j_scale, k_scale, d_grad_dst, stream);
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

                        const bool use_4w = (max_l4 <= 3 && l_total <= 11 && max_w_elems <= 225);
                        const bool use_2w = (!use_4w && max_l4 <= 3 && l_total <= 11 && max_w_elems <= 625);
                        const Deriv1HermiteVariant variant = use_4w
                            ? Deriv1HermiteVariant::Warp4
                            : (use_2w ? Deriv1HermiteVariant::Warp2
                                      : Deriv1HermiteVariant::Block);
                        const unsigned int blocks_md = use_4w
                            ? std::min((window_pairs + 3u) / 4u, max_hermite_4warp_blocks)
                            : (use_2w ? std::min((window_pairs + 1u) / 2u, max_hermite_4warp_blocks)
                                      : std::min(window_pairs, max_hermite_block_cta));
                        launch_deriv1_hermite_md(
                            variant, blocks_md, max_pair_ord1, prefer_bra_outer,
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
                            j_scale, k_scale, d_grad_dst, stream);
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
