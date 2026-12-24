// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 16 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`) MO-space 1st / 2nd nuclear derivative
// contractions and 1st nuclear derivative 2-index MO transformations:
//   - `gpu::contract_3c_mo_deriv1[_aux_range]`
//   - `gpu::contract_3c_mo_deriv2[_aux_range]`
//   - `gpu::contract_3c_mo_transform_deriv1[_coord_range]`

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "df/df_driver_common.hpp"
#include "df/df_mo_deriv_kernels.cuh"
#include "general_2body/general_2body_drivers.hpp"
#include "core/linalg.cuh"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr std::size_t kMaxDfMoDerivTasksPerBatch = 1u << 20;     // 1M tasks
inline constexpr std::size_t kMaxDfMoHalfBackDoubles = 16u << 20;       // 16M doubles (128 MB)
inline constexpr std::size_t kMaxDfMoGammaSubDoubles = 8u << 20;        // 8M doubles (64 MB)
inline constexpr std::size_t kMaxDfMoDerivOutDoubles = 32u << 20;       // 32M doubles (256 MB)
inline constexpr std::size_t kMaxDfMoDerivScratchBytes = 128u << 20;    // 128 MB cap

// Shared device helper inside Tier-2 `mo_deriv1` and `mo_deriv2` kernels:
// builds folded `W^AO[dim_p, dim_hi, dim_lo]` from `d_U_sub` and `d_C_ket_sub`,
// then executes the 3-axis transposed transformation into `W^cart[np, n_hi, n_lo]`.
__device__ inline const double* build_df3c_mo_folded_weight_block_device(
    std::size_t aux_bf_base,
    const GpuAuxShellEntry& sp,
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_vrr_cache,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const int total_ao = dim_p * dim_hi * dim_lo;
    const int hi_lo = dim_hi * dim_lo;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (sh_hi == sh_lo);
    const std::size_t u_p_stride = nbf * sub_nket;

    for (int idx = tid; idx < total_ao; idx += kDfMoDerivThreads) {
        buf0[idx] = 0.0;
    }
    __syncthreads();

    double* s_ck_lo = s_vrr_cache;
    double* s_ck_hi = s_vrr_cache + 336;

    for (std::size_t q0 = 0; q0 < sub_nket; q0 += 16u) {
        const std::size_t rem_q = sub_nket - q0;
        const int q_cnt = static_cast<int>(rem_q < 16u ? rem_q : 16u);

        const int n_lo_q = dim_lo * q_cnt;
        for (int idx = tid; idx < n_lo_q; idx += kDfMoDerivThreads) {
            const int c = idx / q_cnt;
            const int qt = idx % q_cnt;
            s_ck_lo[idx] =
                d_C_ket_sub[(bf_lo + static_cast<std::size_t>(c)) * sub_nket +
                            (q0 + static_cast<std::size_t>(qt))];
        }
        if (!same_obs) {
            const int n_hi_q = dim_hi * q_cnt;
            for (int idx = tid; idx < n_hi_q; idx += kDfMoDerivThreads) {
                const int b = idx / q_cnt;
                const int qt = idx % q_cnt;
                s_ck_hi[idx] =
                    d_C_ket_sub[(bf_hi + static_cast<std::size_t>(b)) * sub_nket +
                                (q0 + static_cast<std::size_t>(qt))];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < total_ao; idx += kDfMoDerivThreads) {
            const int a = idx / hi_lo;
            const int rem = idx % hi_lo;
            const int b = rem / dim_lo;
            const int c = rem % dim_lo;
            const double* U_P = d_U_sub + (rel_bf_p + static_cast<std::size_t>(a)) * u_p_stride;
            const double* u_mu = U_P + (bf_hi + static_cast<std::size_t>(b)) * sub_nket + q0;
            const double* ckl = s_ck_lo + c * q_cnt;
            double sum = 0.0;
            for (int qt = 0; qt < q_cnt; ++qt) {
                sum = std::fma(u_mu[qt], ckl[qt], sum);
            }
            if (!same_obs) {
                const double* u_nu = U_P + (bf_lo + static_cast<std::size_t>(c)) * sub_nket + q0;
                const double* ckh = s_ck_hi + b * q_cnt;
                for (int qt = 0; qt < q_cnt; ++qt) {
                    sum = std::fma(u_nu[qt], ckh[qt], sum);
                }
            }
            buf0[idx] += sum;
        }
        __syncthreads();
    }

    const int l_arr[3] = {sp.l, s_hi.l, s_lo.l};
    const GpuAxisMode m_arr[3] = {
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
    };
    return block_transform_naxis_transpose_device<3>(l_arr, m_arr, prescale, ftab, buf0, buf1);
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_mo_deriv1` Tier-1 (0 B) & Tier-2 (35.72 KB < 48 KB) kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_3c_mo_deriv1_serial_device<64>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        rsh, prescale, tables, w0, w1, d_grad);
}

struct Df3cMoDeriv1BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    const double* w_cart;
    double acc6[6];

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfMoDerivThreads) {
            const double w = w_cart[idx];
            if (w == 0.0) continue;
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d6);
            for (int s = 0; s < 6; ++s) {
                acc6[s] = std::fma(w, d6[s], acc6[s]);
            }
        }
    }
};

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_grad)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDfMoDerivSmallCartCap];
    __shared__ double s_small1[kDfMoDerivSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;
        if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoDerivSmallCartCap);
        double* buf0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        const double* w_cart = build_df3c_mo_folded_weight_block_device(
            aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
            d_U_sub, d_C_ket_sub, nbf, sub_nket,
            prescale, *tables.fused_xform, s_vrr, buf0, buf1);

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cMoDeriv1BlockPolicy policy{
            meta, n_lo, nh_nl, ncart3, w_cart, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        // Warp-shuffle reduction into `s_vrr[0..23]` (4 warps x 6 components)
        for (int s = 0; s < 6; ++s) {
            const double v = warp_reduce_sum_f64(policy.acc6[s]);
            if (lane_id == 0) s_vrr[s * 4 + warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            double tot6[6];
            for (int s = 0; s < 6; ++s) {
                tot6[s] = s_vrr[s * 4 + 0] + s_vrr[s * 4 + 1] +
                          s_vrr[s * 4 + 2] + s_vrr[s * 4 + 3];
            }
            scatter_df3c_d1_contracted_grad_atomic_device(
                atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], tot6, d_grad);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_3c_mo_deriv2` Tier-1 (0 B) & Tier-2 (35.72 KB < 48 KB) kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv2_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[27];
    double w1[27];
    contract_3c_mo_deriv2_serial_device<64>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_U_sub, d_C_ket_sub, nbf, sub_nket, ncoords,
        rsh, prescale, tables, w0, w1, d_hess);
}

struct Df3cMoDeriv2BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    const double* w_cart;
    double acc21[21];

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfMoDerivThreads) {
            const double w = w_cart[idx];
            if (w == 0.0) continue;
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            double d21[21];
            eval_df3c_d2_21_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d21);
            for (int s = 0; s < 21; ++s) {
                acc21[s] = std::fma(w, d21[s], acc21[s]);
            }
        }
    }
};

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_deriv2_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_hess)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDfMoDerivSmallCartCap];
    __shared__ double s_small1[kDfMoDerivSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;
        if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoDerivSmallCartCap);
        double* buf0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        const double* w_cart = build_df3c_mo_folded_weight_block_device(
            aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
            d_U_sub, d_C_ket_sub, nbf, sub_nket,
            prescale, *tables.fused_xform, s_vrr, buf0, buf1);

        const Df3cRysMeta meta = make_df3c_rys_meta<2>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cMoDeriv2BlockPolicy policy{meta, n_lo, nh_nl, ncart3, w_cart, {}};
        for_each_df3c_rys_vrr_root_device<2>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        // Warp-shuffle reduction into `s_vrr[0..83]` (4 warps x 21 components)
        for (int s = 0; s < 21; ++s) {
            const double v = warp_reduce_sum_f64(policy.acc21[s]);
            if (lane_id == 0) s_vrr[s * 4 + warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            double tot21[21];
            for (int s = 0; s < 21; ++s) {
                tot21[s] = s_vrr[s * 4 + 0] + s_vrr[s * 4 + 1] +
                           s_vrr[s * 4 + 2] + s_vrr[s * 4 + 3];
            }
            scatter_df3c_d2_contracted_hess_atomic_device(
                atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], ncoords, tot21, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. `contract_3c_mo_transform_deriv1` Tier-1 (0 B) & Tier-2 (29.72 KB < 48 KB)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_transform_deriv1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_B_mo_deriv_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 36];
    double work0[36];
    double work1[36];
    contract_3c_mo_transform_deriv1_serial_device<64, 10>(
        tasks[tid], sub_c0, sub_c1, aux_bf_base, sub_naux,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_bra, sub_nbra, d_C_ket, sub_nket,
        rsh, prescale, tables, cart6, work0, work1, d_B_mo_deriv_out);
}

struct Df3cD1Cart6BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    double* cart6;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfMoDerivThreads) {
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d6);
            for (int s = 0; s < 6; ++s) {
                cart6[s * ncart3 + idx] += d6[s];
            }
        }
    }
};

__global__ __launch_bounds__(kDfMoDerivThreads) void df_3c_mo_transform_deriv1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_B_mo_deriv_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small6[6 * kDfMoTransD1SmallCartCap];
    __shared__ double s_small_w0[kDfMoTransD1SmallCartCap];
    __shared__ double s_small_w1[kDfMoTransD1SmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t mo_pair_elems = sub_nbra * sub_nket;
    const std::size_t coord_plane_elems = sub_naux * mo_pair_elems;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

        int uniq_atoms[3]{-1, -1, -1};
        const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
        if (n_uniq <= 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDfMoTransD1SmallCartCap);
        double* cart6 = use_small
            ? s_small6
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* work0 = use_small
            ? s_small_w0
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * 2u * cart_stride);
        double* work1 = use_small
            ? s_small_w1
            : (work0 + cart_stride);

        for (int idx = tid; idx < 6 * ncart3; idx += kDfMoDerivThreads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cD1Cart6BlockPolicy policy{meta, n_lo, nh_nl, ncart3, cart6};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const int l_arr[3] = {lp, l_hi, l_lo};
        const GpuAxisMode m_arr[3] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
        };
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        double* s_c_ket = s_vrr;
        double* s_t_quarter = s_vrr + 21 * kDfMoTransD1Tier2TileQ;

        for (int ua = 0; ua < n_uniq; ++ua) {
            const int A = uniq_atoms[ua];
            const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            if (sig0 == 0 && sig1 == 0) continue;

            for (int ax = 0; ax < 3; ++ax) {
                const auto x = static_cast<std::size_t>(3 * A + ax);
                if (x < sub_c0 || x >= sub_c1) continue;

                const double* src0 = cart6 + (0 + ax) * ncart3;
                const double* src1 = cart6 + (3 + ax) * ncart3;
                for (int idx = tid; idx < ncart3; idx += kDfMoDerivThreads) {
                    work0[idx] =
                        static_cast<double>(sig0) * src0[idx] +
                        static_cast<double>(sig1) * src1[idx];
                }
                __syncthreads();

                const double* blk = block_transform_naxis_scaled_device<3>(
                    l_arr, m_arr, prescale, *tables.fused_xform, work0, work1);
                double* coord_dst = d_B_mo_deriv_out + (x - sub_c0) * coord_plane_elems;

                for (std::size_t q0 = 0;
                     q0 < sub_nket;
                     q0 += static_cast<std::size_t>(kDfMoTransD1Tier2TileQ)) {
                    const std::size_t rem_q = sub_nket - q0;
                    const int q_cnt = static_cast<int>(
                        rem_q < static_cast<std::size_t>(kDfMoTransD1Tier2TileQ)
                            ? rem_q
                            : static_cast<std::size_t>(kDfMoTransD1Tier2TileQ));

                    const int n_cket_lo = dim_lo * q_cnt;
                    for (int idx = tid; idx < n_cket_lo; idx += kDfMoDerivThreads) {
                        const int c = idx / q_cnt;
                        const int qt = idx % q_cnt;
                        s_c_ket[idx] =
                            d_C_ket[(bf_lo + static_cast<std::size_t>(c)) * sub_nket +
                                    (q0 + static_cast<std::size_t>(qt))];
                    }
                    __syncthreads();

                    const int n_tq_hi = dim_hi * q_cnt;
                    const std::size_t total_pq = sub_nbra * static_cast<std::size_t>(q_cnt);
                    for (int a = 0; a < dim_p; ++a) {
                        const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                        const double* blk_a = blk + a * dim_hi * dim_lo;

                        for (int idx = tid; idx < n_tq_hi; idx += kDfMoDerivThreads) {
                            const int b = idx / q_cnt;
                            const int qt = idx % q_cnt;
                            const double* row_ab = blk_a + b * dim_lo;
                            double sum = 0.0;
                            for (int c = 0; c < dim_lo; ++c) {
                                sum = std::fma(row_ab[c], s_c_ket[c * q_cnt + qt], sum);
                            }
                            s_t_quarter[idx] = sum;
                        }
                        __syncthreads();

                        double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                        for (std::size_t idx = static_cast<std::size_t>(tid);
                             idx < total_pq;
                             idx += static_cast<std::size_t>(kDfMoDerivThreads)) {
                            const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                            const int qt = static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                            double sum = 0.0;
                            for (int b = 0; b < dim_hi; ++b) {
                                const double cb =
                                    d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                                sum = std::fma(cb, s_t_quarter[b * q_cnt + qt], sum);
                            }
                            if (sum != 0.0) {
                                gpu_atomic_add_f64(
                                    dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
                            }
                        }
                        __syncthreads();
                    }

                    if (!same_obs) {
                        const int n_cket_hi = dim_hi * q_cnt;
                        for (int idx = tid; idx < n_cket_hi; idx += kDfMoDerivThreads) {
                            const int b = idx / q_cnt;
                            const int qt = idx % q_cnt;
                            s_c_ket[idx] =
                                d_C_ket[(bf_hi + static_cast<std::size_t>(b)) * sub_nket +
                                        (q0 + static_cast<std::size_t>(qt))];
                        }
                        __syncthreads();

                        const int n_tq_lo = dim_lo * q_cnt;
                        for (int a = 0; a < dim_p; ++a) {
                            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                            const double* blk_a = blk + a * dim_hi * dim_lo;

                            for (int idx = tid; idx < n_tq_lo; idx += kDfMoDerivThreads) {
                                const int c = idx / q_cnt;
                                const int qt = idx % q_cnt;
                                double sum = 0.0;
                                for (int b = 0; b < dim_hi; ++b) {
                                    sum = std::fma(
                                        blk_a[b * dim_lo + c], s_c_ket[b * q_cnt + qt], sum);
                                }
                                s_t_quarter[idx] = sum;
                            }
                            __syncthreads();

                            double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                            for (std::size_t idx = static_cast<std::size_t>(tid);
                                 idx < total_pq;
                                 idx += static_cast<std::size_t>(kDfMoDerivThreads)) {
                                const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                                const int qt =
                                    static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                                double sum = 0.0;
                                for (int c = 0; c < dim_lo; ++c) {
                                    const double cb =
                                        d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                                    sum = std::fma(cb, s_t_quarter[c * q_cnt + qt], sum);
                                }
                                if (sum != 0.0) {
                                    gpu_atomic_add_f64(
                                        dst_plane + p * sub_nket + static_cast<std::size_t>(qt),
                                        sum);
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            }
        }
    }
}

void contract_3c_mo_deriv_common(
    int required_deriv,
    const char* caller,
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* out_buf,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords =
        checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t out_elems =
        (required_deriv == 1) ? ncoords : checked_mul_size(ncoords, ncoords, caller);

    const std::size_t c_bra_elems = checked_mul_size(nbf, nmo_bra, caller);
    const std::size_t c_ket_elems = checked_mul_size(nbf, nmo_ket, caller);
    const std::size_t mo_pair_elems = checked_mul_size(nmo_bra, nmo_ket, caller);
    const std::size_t gamma_elems = checked_mul_size(naux_sub, mo_pair_elems, caller);

    validate_host_finite(C_bra_mo, c_bra_elems, "C_bra_mo", caller);
    if (C_ket_mo != C_bra_mo || c_ket_elems != c_bra_elems) {
        validate_host_finite(C_ket_mo, c_ket_elems, "C_ket_mo", caller);
    }
    validate_host_finite(Gamma_mo, gamma_elems, "Gamma_mo", caller);

    if (out_elems > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        if (buffers_overlap(C_bra_mo, c_bra_elems, out_buf, out_elems) ||
            buffers_overlap(C_ket_mo, c_ket_elems, out_buf, out_elems) ||
            buffers_overlap(Gamma_mo, gamma_elems, out_buf, out_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
        std::fill_n(out_buf, out_elems, 0.0);
    }

    const int max_l_aux_lim =
        (required_deriv == 1) ? LIBAOINT_MAX_AM_FITTING_DERIV1 : LIBAOINT_MAX_AM_FITTING_DERIV2;
    const int max_l_obs_lim =
        (required_deriv == 1) ? LIBAOINT_MAX_AM_DERIV1 : LIBAOINT_MAX_AM_DERIV2;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        const int lp = aux_basis.shell_l(p);
        if (lp > max_l_aux_lim) {
            throw lmax_exceeded(
                caller,
                static_cast<std::size_t>(max_l_aux_lim + 1),
                static_cast<std::size_t>(lp));
        }
    }
    if (obs_basis.max_l() > max_l_obs_lim) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(max_l_obs_lim + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (required_deriv == 1) {
            general_contract_3c_mo_deriv1_aux_range_gpu(
                ev, aux_sh_begin, aux_sh_end,
                C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, out_buf, ws, cutoff);
        } else {
            general_contract_3c_mo_deriv2_aux_range_gpu(
                ev, aux_sh_begin, aux_sh_end,
                C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, out_buf, ws, cutoff);
        }
        return;
    }

    if (out_elems == 0 || naux_sub == 0 || nbf == 0 ||
        nmo_bra == 0 || nmo_ket == 0 || zero_op) {
        return;
    }

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, required_deriv, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const std::size_t aux_bf_base0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    GpuScratchScope mo_deriv_scope(ws_impl.scratch_arena, stream);
    double* d_C_bra = mo_deriv_scope.upload(C_bra_mo, c_bra_elems);
    double* d_out = mo_deriv_scope.zero<double>(out_elems);

    const std::vector<double> b_bra_sh =
        compute_shell_mo_col_l1_max(obs_basis, C_bra_mo, nmo_bra, 0u, nmo_bra);

    int max_lp = 0;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_lp = std::max(max_lp, aux_cache.host_shells[static_cast<std::size_t>(p)].l);
    }
    const int max_nobs = gpu_ncart(obs_basis.max_l());
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(gpu_ncart(max_lp) * max_nobs * max_nobs);
    const bool need_large_scratch =
        (max_ncart3 > static_cast<std::size_t>(kDfMoDerivSmallCartCap));

    unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    if (need_large_scratch) {
        const std::size_t bytes_per_blk = 2u * max_ncart3 * sizeof(double);
        const std::size_t cap_blks =
            std::max<std::size_t>(1u, kMaxDfMoDerivScratchBytes / bytes_per_blk);
        max_tier2_blocks = static_cast<unsigned int>(
            std::min<std::size_t>(max_tier2_blocks, cap_blks));
    }
    double* d_cart_scr = need_large_scratch
        ? mo_deriv_scope.alloc<double>(static_cast<std::size_t>(max_tier2_blocks) * max_ncart3)
        : nullptr;
    double* d_xform_scr = need_large_scratch
        ? mo_deriv_scope.alloc<double>(static_cast<std::size_t>(max_tier2_blocks) * max_ncart3)
        : nullptr;

    const std::size_t max_aux_sh_sz = max_aux_shell_size(aux_basis, aux_sh_begin, aux_sh_end);
    const std::size_t ket_cap_u =
        std::max<std::size_t>(1u, kMaxDfMoHalfBackDoubles / (max_aux_sh_sz * nbf));
    const std::size_t ket_cap_g =
        std::max<std::size_t>(1u, kMaxDfMoGammaSubDoubles / (max_aux_sh_sz * nmo_bra));
    const std::size_t ket_step = std::min({nmo_ket, ket_cap_u, ket_cap_g});

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& obs_host_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const int tier1_lsum_cap = (required_deriv == 1) ? 3 : 2;

    std::vector<double> gamma_pack;
    std::vector<double> gamma_sh_l1;
    DfTaskWaveLauncher<Df3cContractTask> waves;

    for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_step) {
        GpuScratchScope ket_scope(ws_impl.scratch_arena, stream);
        const std::size_t q1 = std::min(nmo_ket, q0 + ket_step);
        const std::size_t sub_nket = q1 - q0;

        double* d_C_ket = ket_scope.alloc<double>(nbf * sub_nket);
        slice_matrix_cols_to_device_ptr(
            C_ket_mo, /*src_is_device=*/false, nbf, nmo_ket, q0, sub_nket, d_C_ket, stream);

        const std::vector<double> b_ket_sh =
            compute_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, q0, q1);

        int sub_sh0 = aux_sh_begin;
        while (sub_sh0 < aux_sh_end) {
            int sub_sh1 = sub_sh0 + 1;
            while (sub_sh1 < aux_sh_end) {
                const std::size_t cand_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1 + 1);
                if (cand_naux * nbf * sub_nket > kMaxDfMoHalfBackDoubles ||
                    cand_naux * nmo_bra * sub_nket > kMaxDfMoGammaSubDoubles) {
                    break;
                }
                ++sub_sh1;
            }

            GpuScratchScope aux_scope(ws_impl.scratch_arena, stream);
            const std::size_t sub_naux = aux_basis.shell_range_nbf(sub_sh0, sub_sh1);
            const std::size_t sub_aux_bf_base = aux_sh2bf[static_cast<std::size_t>(sub_sh0)];
            const std::size_t rel_aux0 = sub_aux_bf_base - aux_bf_base0;

            gamma_sh_l1.assign(static_cast<std::size_t>(sub_sh1 - sub_sh0), 0.0);
            const double* d_gamma_ptr = nullptr;
            if (q0 == 0 && sub_nket == nmo_ket) {
                const double* g_base = Gamma_mo + rel_aux0 * mo_pair_elems;
                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const std::size_t p_rel =
                        aux_sh2bf[static_cast<std::size_t>(p)] - sub_aux_bf_base;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    double s = 0.0;
                    const double* gp = g_base + p_rel * mo_pair_elems;
                    for (std::size_t idx = 0; idx < sz_p * mo_pair_elems; ++idx) {
                        s += std::abs(gp[idx]);
                    }
                    gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)] = s;
                }
                d_gamma_ptr = aux_scope.upload(g_base, sub_naux * mo_pair_elems);
            } else {
                gamma_pack.resize(sub_naux * nmo_bra * sub_nket);
                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const std::size_t p_rel =
                        aux_sh2bf[static_cast<std::size_t>(p)] - sub_aux_bf_base;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    double s = 0.0;
                    for (std::size_t a = 0; a < sz_p; ++a) {
                        const std::size_t P_loc = p_rel + a;
                        const double* src_P = Gamma_mo + (rel_aux0 + P_loc) * mo_pair_elems;
                        double* dst_P = gamma_pack.data() + P_loc * nmo_bra * sub_nket;
                        for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                            const double* s_row = src_P + pm * nmo_ket + q0;
                            double* d_row = dst_P + pm * sub_nket;
                            for (std::size_t qc = 0; qc < sub_nket; ++qc) {
                                const double v = s_row[qc];
                                d_row[qc] = v;
                                s += std::abs(v);
                            }
                        }
                    }
                    gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)] = s;
                }
                d_gamma_ptr = aux_scope.upload(gamma_pack.data(), gamma_pack.size());
            }

            double* d_U_sub = aux_scope.alloc<double>(sub_naux * nbf * sub_nket);
            launch_gpu_dgemm_strided_batched(
                /*trans_a=*/false, /*trans_b=*/false,
                nbf, sub_nket, nmo_bra,
                1.0,
                d_C_bra, nmo_bra, /*stride_a=*/0u,
                d_gamma_ptr, sub_nket, nmo_bra * sub_nket,
                0.0,
                d_U_sub, sub_nket, nbf * sub_nket,
                sub_naux, stream);

            auto flush_batch = [&]() {
                waves.flush(
                    ws_impl.scratch_arena, stream,
                    [&](const Df3cContractTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + static_cast<std::size_t>(kDfMoDerivThreads) - 1u) /
                            static_cast<std::size_t>(kDfMoDerivThreads));
                        if (required_deriv == 1) {
                            df_3c_mo_deriv1_tier1_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                                d_t1, static_cast<int>(n_t1), sub_aux_bf_base,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_U_sub, d_C_ket, nbf, sub_nket,
                                ctx.rsh, ctx.prescale, tables_view, d_out);
                        } else {
                            df_3c_mo_deriv2_tier1_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                                d_t1, static_cast<int>(n_t1), sub_aux_bf_base,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_U_sub, d_C_ket, nbf, sub_nket, ncoords,
                                ctx.rsh, ctx.prescale, tables_view, d_out);
                        }
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    },
                    [&](const Df3cContractTask* d_t2, std::size_t n_t2, int, GpuScratchScope&) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        if (required_deriv == 1) {
                            df_3c_mo_deriv1_tier2_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                                d_t2, static_cast<int>(n_t2), sub_aux_bf_base,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_U_sub, d_C_ket, nbf, sub_nket,
                                ctx.rsh, ctx.prescale, tables_view,
                                d_cart_scr, d_xform_scr, max_ncart3, d_out);
                        } else {
                            df_3c_mo_deriv2_tier2_kernel<<<grid, kDfMoDerivThreads, 0, stream>>>(
                                d_t2, static_cast<int>(n_t2), sub_aux_bf_base,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_U_sub, d_C_ket, nbf, sub_nket, ncoords,
                                ctx.rsh, ctx.prescale, tables_view,
                                d_cart_scr, d_xform_scr, max_ncart3, d_out);
                        }
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    });
            };

            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                const int atom_hi = obs_basis.shell_atom(kp.i);
                const int atom_lo = obs_basis.shell_atom(kp.j);
                const int l_obs_sum =
                    obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                    obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

                const double obs_mo_fac =
                    b_bra_sh[static_cast<std::size_t>(kp.i)] *
                        b_ket_sh[static_cast<std::size_t>(kp.j)] +
                    ((kp.i != kp.j)
                         ? (b_bra_sh[static_cast<std::size_t>(kp.j)] *
                            b_ket_sh[static_cast<std::size_t>(kp.i)])
                         : 0.0);
                if (!(obs_mo_fac > 0.0)) continue;

                for (int p = sub_sh0; p < sub_sh1; ++p) {
                    const double g_l1 = gamma_sh_l1[static_cast<std::size_t>(p - sub_sh0)];
                    if (!(g_l1 > 0.0)) continue;
                    const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                    if (sp.nprim_pairs <= 0) continue;
                    if (sp.atom == atom_hi && atom_hi == atom_lo) continue;
                    if (sp.atom < 0 && atom_hi < 0 && atom_lo < 0) continue;

                    if (ctx.use_sb) {
                        const double bnd =
                            (required_deriv == 1)
                                ? ctx.sb->max_triplet_bound_d1(p, kp.i, kp.j)
                                : ctx.sb->max_triplet_bound_d2(p, kp.i, kp.j);
                        if (bnd * ctx.sb_scale * ctx.abs_ps * g_l1 * obs_mo_fac < ctx.eff_cutoff) {
                            continue;
                        }
                    }

                    const Df3cContractTask t{p, pair_idx};
                    if (sp.l + l_obs_sum <= tier1_lsum_cap) {
                        waves.push_tier1(t);
                    } else {
                        waves.push_tier2(t);
                    }
                    if (waves.size() >= kMaxDfMoDerivTasksPerBatch) {
                        flush_batch();
                    }
                }
            }
            flush_batch();

            sub_sh0 = sub_sh1;
        }
    }

    mo_deriv_scope.copy_d2h(out_buf, d_out, out_elems);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

}  // namespace detail

// ===========================================================================
// Public Phase 16 C++17 GPU Host Contraction Drivers
// ===========================================================================

void contract_3c_mo_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_mo_deriv1: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    detail::contract_3c_mo_deriv_common(
        1, "libaoint::gpu::contract_3c_mo_deriv1",
        ev, 0, aux_basis.nshells(),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, ws, cutoff);
}

void contract_3c_mo_deriv1_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff)
{
    detail::contract_3c_mo_deriv_common(
        1, "libaoint::gpu::contract_3c_mo_deriv1_aux_range",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, ws, cutoff);
}

void contract_3c_mo_deriv2(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_mo_deriv2: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    detail::contract_3c_mo_deriv_common(
        2, "libaoint::gpu::contract_3c_mo_deriv2",
        ev, 0, aux_basis.nshells(),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, ws, cutoff);
}

void contract_3c_mo_deriv2_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff)
{
    detail::contract_3c_mo_deriv_common(
        2, "libaoint::gpu::contract_3c_mo_deriv2_aux_range",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, ws, cutoff);
}

void contract_3c_mo_transform_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    contract_3c_mo_transform_deriv1_coord_range(
        ev, 0u, static_cast<std::size_t>(3 * natoms),
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_deriv_out, ws, cutoff);
}

void contract_3c_mo_transform_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller =
        "libaoint::gpu::contract_3c_mo_transform_deriv1_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();

    if ((ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) ||
        ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) +
            ": requires BraKet::xs_xx or BraKet::xx_xs and deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_bra_elems = detail::checked_mul_size(nbf, nmo_bra, kCaller);
    const std::size_t c_ket_elems = detail::checked_mul_size(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair_elems = detail::checked_mul_size(nmo_bra, nmo_ket, kCaller);
    const std::size_t per_coord_elems = detail::checked_mul_size(naux, mo_pair_elems, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_size(ncoords_sub, per_coord_elems, kCaller);

    detail::validate_host_finite(C_bra_mo, c_bra_elems, "C_bra_mo", kCaller);
    if (C_ket_mo != C_bra_mo || c_ket_elems != c_bra_elems) {
        detail::validate_host_finite(C_ket_mo, c_ket_elems, "C_ket_mo", kCaller);
    }

    if (out_elems > 0) {
        if (B_mo_deriv_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null B_mo_deriv_out buffer");
        }
        if (detail::buffers_overlap(C_bra_mo, c_bra_elems, B_mo_deriv_out, out_elems) ||
            detail::buffers_overlap(C_ket_mo, c_ket_elems, B_mo_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": MO input and B_mo_deriv_out buffers must not overlap");
        }
        std::fill_n(B_mo_deriv_out, out_elems, 0.0);
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1 + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_3c_mo_transform_deriv1_coord_range_gpu(
            ev, coord_begin, coord_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_deriv_out, ws, cutoff);
        return;
    }

    if (out_elems == 0 || nbf == 0 || zero_op) return;

    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/1, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    const int max_nobs = detail::gpu_ncart(obs_basis.max_l());
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(detail::gpu_ncart(aux_basis.max_l()) * max_nobs * max_nobs);
    const bool need_large_scratch =
        (max_ncart3 > static_cast<std::size_t>(detail::kDfMoTransD1SmallCartCap));

    unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    if (need_large_scratch) {
        const std::size_t bytes_per_blk = 8u * max_ncart3 * sizeof(double);
        const std::size_t cap_blks =
            std::max<std::size_t>(1u, detail::kMaxDfMoDerivScratchBytes / bytes_per_blk);
        max_tier2_blocks = static_cast<unsigned int>(
            std::min<std::size_t>(max_tier2_blocks, cap_blks));
    }
    detail::GpuScratchScope trans_scope(ws_impl.scratch_arena, stream);
    double* d_cart_scr = need_large_scratch
        ? trans_scope.alloc<double>(static_cast<std::size_t>(max_tier2_blocks) * 6u * max_ncart3)
        : nullptr;
    double* d_xform_scr = need_large_scratch
        ? trans_scope.alloc<double>(static_cast<std::size_t>(max_tier2_blocks) * 2u * max_ncart3)
        : nullptr;
    double* d_C_bra = trans_scope.upload(C_bra_mo, c_bra_elems);

    const std::size_t max_aux_sh_sz =
        detail::max_aux_shell_size(aux_basis, 0, aux_basis.nshells());
    const std::size_t ket_step = std::min(
        nmo_ket,
        std::max<std::size_t>(1u, detail::kMaxDfMoDerivOutDoubles / (max_aux_sh_sz * nmo_bra)));

    const std::vector<double> b_bra_sh =
        detail::compute_shell_mo_col_l1_max(obs_basis, C_bra_mo, nmo_bra, 0u, nmo_bra);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const auto& obs_host_shells = obs_basis.shells();
    const int nsh_aux = aux_cache.nshells;
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const double half_eff_cutoff = 0.5 * ctx.eff_cutoff;

    std::vector<double> host_win_buf;
    detail::DfTaskWaveLauncher<detail::Df3cContractTask> waves;

    for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_step) {
        detail::GpuScratchScope ket_scope(ws_impl.scratch_arena, stream);
        const std::size_t q1 = std::min(nmo_ket, q0 + ket_step);
        const std::size_t sub_nket = q1 - q0;
        const std::size_t sub_mo_pair = nmo_bra * sub_nket;

        double* d_C_ket = ket_scope.alloc<double>(nbf * sub_nket);
        detail::slice_matrix_cols_to_device_ptr(
            C_ket_mo, /*src_is_device=*/false, nbf, nmo_ket, q0, sub_nket, d_C_ket, stream);
        const std::vector<double> b_ket_sh =
            detail::compute_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, q0, q1);

        const auto aux_chunks = detail::partition_aux_chunks(
            aux_basis, sub_mo_pair, detail::kMaxDfMoDerivOutDoubles);

        for (const auto& ch : aux_chunks) {
            const std::size_t sub_naux = ch.nbf_chunk;
            const std::size_t sub_aux_bf_base = ch.bf_begin;
            const std::size_t sub_coord_plane = sub_naux * sub_mo_pair;
            const std::size_t coords_per_win =
                std::max<std::size_t>(1u, detail::kMaxDfMoDerivOutDoubles / sub_coord_plane);

            for (std::size_t sub_c0 = coord_begin;
                 sub_c0 < coord_end;
                 sub_c0 += coords_per_win) {
                detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
                const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
                const std::size_t win_coords = sub_c1 - sub_c0;
                const std::size_t win_elems = win_coords * sub_coord_plane;
                double* d_win_out = win_scope.zero<double>(win_elems);

                auto flush_batch = [&]() {
                    waves.flush(
                        ws_impl.scratch_arena, stream,
                        [&](const detail::Df3cContractTask* d_t1, std::size_t n_t1,
                            detail::GpuScratchScope&) {
                            const unsigned int grid = static_cast<unsigned int>(
                                (n_t1 + static_cast<std::size_t>(detail::kDfMoDerivThreads) - 1u) /
                                static_cast<std::size_t>(detail::kDfMoDerivThreads));
                            detail::df_3c_mo_transform_deriv1_tier1_kernel<<<
                                grid, detail::kDfMoDerivThreads, 0, stream>>>(
                                d_t1, static_cast<int>(n_t1),
                                sub_c0, sub_c1, sub_aux_bf_base, sub_naux,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_C_bra, nmo_bra, d_C_ket, sub_nket,
                                ctx.rsh, ctx.prescale, tables_view, d_win_out);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        },
                        [&](const detail::Df3cContractTask* d_t2, std::size_t n_t2, int,
                            detail::GpuScratchScope&) {
                            const unsigned int grid =
                                std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                            detail::df_3c_mo_transform_deriv1_tier2_kernel<<<
                                grid, detail::kDfMoDerivThreads, 0, stream>>>(
                                d_t2, static_cast<int>(n_t2),
                                sub_c0, sub_c1, sub_aux_bf_base, sub_naux,
                                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                                obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                                obs_cache.d_prim_pairs.data(),
                                d_C_bra, nmo_bra, d_C_ket, sub_nket,
                                ctx.rsh, ctx.prescale, tables_view,
                                d_cart_scr, d_xform_scr, max_ncart3, d_win_out);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        });
                };

                for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                    const auto& kp =
                        obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                    const int atom_hi = obs_basis.shell_atom(kp.i);
                    const int atom_lo = obs_basis.shell_atom(kp.j);
                    const int l_obs_sum =
                        obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                        obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

                    const double obs_mo_fac =
                        b_bra_sh[static_cast<std::size_t>(kp.i)] *
                            b_ket_sh[static_cast<std::size_t>(kp.j)] +
                        ((kp.i != kp.j)
                             ? (b_bra_sh[static_cast<std::size_t>(kp.j)] *
                                b_ket_sh[static_cast<std::size_t>(kp.i)])
                             : 0.0);
                    if (!(obs_mo_fac > 0.0)) continue;

                    for (int p = ch.sh_begin; p < ch.sh_end; ++p) {
                        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                        if (sp.nprim_pairs <= 0) continue;
                        const int atoms_c[3] = {sp.atom, atom_hi, atom_lo};
                        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

                        int uniq[3]{-1, -1, -1};
                        if (detail::collect_active_df3c_atoms_device(
                                atoms_c, sub_c0, sub_c1, uniq) <= 0) {
                            continue;
                        }
                        if (ctx.use_sb) {
                            if (ctx.sb->max_triplet_bound_d1(p, kp.i, kp.j) *
                                    ctx.sb_scale * ctx.abs_ps * obs_mo_fac <
                                half_eff_cutoff) {
                                continue;
                            }
                        }

                        const detail::Df3cContractTask t{p, pair_idx};
                        if (sp.l + l_obs_sum <= 3) {
                            waves.push_tier1(t);
                        } else {
                            waves.push_tier2(t);
                        }
                        if (waves.size() >= detail::kMaxDfMoDerivTasksPerBatch) {
                            flush_batch();
                        }
                    }
                }
                flush_batch();

                if (ch.sh_begin == 0 && ch.sh_end == nsh_aux && q0 == 0 && sub_nket == nmo_ket) {
                    win_scope.copy_d2h(
                        B_mo_deriv_out + (sub_c0 - coord_begin) * per_coord_elems,
                        d_win_out, win_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_win_buf.resize(win_elems);
                    win_scope.copy_d2h(host_win_buf.data(), d_win_out, win_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t cx = 0; cx < win_coords; ++cx) {
                        double* dst_coord =
                            B_mo_deriv_out + (sub_c0 - coord_begin + cx) * per_coord_elems;
                        const double* src_coord = host_win_buf.data() + cx * sub_coord_plane;
                        for (std::size_t P_rel = 0; P_rel < sub_naux; ++P_rel) {
                            double* dst_P =
                                dst_coord + (sub_aux_bf_base + P_rel) * mo_pair_elems;
                            const double* src_P = src_coord + P_rel * sub_mo_pair;
                            for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                                std::copy_n(src_P + pm * sub_nket,
                                            sub_nket,
                                            dst_P + pm * nmo_ket + q0);
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu
