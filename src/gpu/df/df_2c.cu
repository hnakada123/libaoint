// SPDX-License-Identifier: Apache-2.0
//
// 2-center density-fitting (`BraKet::xs_xs`, `deriv_order` in `{0, 1, 2}`)
// block evaluation and direct energy-derivative contraction GPU kernels & drivers,
// plus public `compute2c_block`, `contract_2c_deriv1`, and `contract_2c_deriv2`
// entry points.

#include "libaoint/gpu/df.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/ao_transform.cuh"
#include "df/df_kernels.cuh"
#include "core/driver_common.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "df/df_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDfTier2Threads = 128;
inline constexpr std::size_t kMaxDfDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

struct Df2cD0BlockAccumPolicy {
    int lp;
    int lq;
    int nq;
    int ncart2;
    int s_k;
    double* s_buf0;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        double /*two_aX*/) noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < ncart2;
             idx += kDfTier2Threads) {
            const GpuCcaComp cp = gpu_cca_component(lp, idx / nq);
            const GpuCcaComp cq = gpu_cca_component(lq, idx % nq);
            const double x = vx[cq.lx * s_k + cp.lx];
            const double y = vy[cq.ly * s_k + cp.ly];
            const double z = vz[cq.lz * s_k + cp.lz];
            s_buf0[idx] = std::fma(x * y, z, s_buf0[idx]);
        }
    }
};

struct Df2cD1BlockAccumPolicy {
    Df2cRysMeta meta;
    int nq;
    int ncart2;
    double* s_cart3;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        double two_aX) noexcept
    {
        for (int elem = static_cast<int>(threadIdx.x);
             elem < ncart2;
             elem += kDfTier2Threads) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, elem / nq);
            const GpuCcaComp cq = gpu_cca_component(meta.lq, elem % nq);
            double d1_v[3];
            eval_2c_d1_elem_from_vrr_device(
                cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vx, vy, vz, d1_v);
            s_cart3[0 * ncart2 + elem] += d1_v[0];
            s_cart3[1 * ncart2 + elem] += d1_v[1];
            s_cart3[2 * ncart2 + elem] += d1_v[2];
        }
    }
};

struct Df2cD2BlockAccumPolicy {
    Df2cRysMeta meta;
    int nq;
    int ncart2;
    double* s_cart6;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        double two_aX) noexcept
    {
        for (int elem = static_cast<int>(threadIdx.x);
             elem < ncart2;
             elem += kDfTier2Threads) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, elem / nq);
            const GpuCcaComp cq = gpu_cca_component(meta.lq, elem % nq);
            double d2_v[6];
            eval_2c_d2_elem_from_vrr_device(
                cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vx, vy, vz, d2_v);
            for (int uv = 0; uv < 6; ++uv) {
                s_cart6[uv * ncart2 + elem] += d2_v[uv];
            }
        }
    }
};

struct Df2cContractD1BlockAccumPolicy {
    Df2cRysMeta meta;
    int nq;
    int ncart2;
    const double* w_cart;
    double acc_x[3];

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        double two_aX) noexcept
    {
        for (int elem = static_cast<int>(threadIdx.x);
             elem < ncart2;
             elem += kDfTier2Threads) {
            const double w = w_cart[elem];
            if (w == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, elem / nq);
            const GpuCcaComp cq = gpu_cca_component(meta.lq, elem % nq);
            double d1_v[3];
            eval_2c_d1_elem_from_vrr_device(
                cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vx, vy, vz, d1_v);
            acc_x[0] = std::fma(w, d1_v[0], acc_x[0]);
            acc_x[1] = std::fma(w, d1_v[1], acc_x[1]);
            acc_x[2] = std::fma(w, d1_v[2], acc_x[2]);
        }
    }
};

struct Df2cContractD2BlockAccumPolicy {
    Df2cRysMeta meta;
    int nq;
    int ncart2;
    const double* w_cart;
    double acc6[6];

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        double two_aX) noexcept
    {
        for (int elem = static_cast<int>(threadIdx.x);
             elem < ncart2;
             elem += kDfTier2Threads) {
            const double w = w_cart[elem];
            if (w == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, elem / nq);
            const GpuCcaComp cq = gpu_cca_component(meta.lq, elem % nq);
            double d2_v[6];
            eval_2c_d2_elem_from_vrr_device(
                cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vx, vy, vz, d2_v);
            for (int uv = 0; uv < 6; ++uv) {
                acc6[uv] = std::fma(w, d2_v[uv], acc6[uv]);
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 2c DF Tier-1 kernel (`lP + lQ <= 4`, 1 thread = 1 `(P, Q)` pair)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_2c_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double buf0[36];
    double buf1[36];
    evaluate_2c_pair_serial_device(
        tasks[tid], bra_shells, bra_prim_pairs, ket_shells, ket_prim_pairs,
        rsh, prescale, tables, nbf_sub_ket, buf0, buf1, d_out);
}

// ---------------------------------------------------------------------------
// 2c DF Tier-2 kernel (`lP + lQ > 4`, `lP, lQ <= 7`, 1 block = 1 `(P, Q)` pair)
// Static shared memory: `(192 + 2592 + 32) * 8 + 4` = 22.0 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfTier2Threads) void df_2c_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_buf0[1296];  // max 36 * 36
    __shared__ double s_buf1[1296];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = bra_shells[task.p];
        const GpuAuxShellEntry sq = ket_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart2; idx += kDfTier2Threads) {
            s_buf0[idx] = 0.0;
        }
        __syncthreads();

        const Df2cRysMeta meta = make_df2c_rys_meta<0>(lp, lq);
        Df2cD0BlockAccumPolicy policy{lp, lq, nq, ncart2, meta.s_k, s_buf0};
        for_each_df2c_rys_vrr_root_device<0>(
            sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
        const double* cur = block_transform_2axis_scaled_device(
            lp, lq, mp, mq, prescale, *tables.fused_xform, s_buf0, s_buf1);

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int total_out = dim_p * dim_q;
        const auto row0 = static_cast<std::size_t>(task.row_off);
        const auto col0 = static_cast<std::size_t>(task.col_off);

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            const int a = idx / dim_q;
            const int b = idx % dim_q;
            const double val = cur[idx];
            d_out[(row0 + static_cast<std::size_t>(a)) * nbf_sub_ket +
                  (col0 + static_cast<std::size_t>(b))] = val;
            if (task.mirror_row_off >= 0) {
                d_out[(static_cast<std::size_t>(task.mirror_row_off + b)) * nbf_sub_ket +
                      static_cast<std::size_t>(task.mirror_col_off + a)] = val;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Block-parallel 2-axis `[np, nq] -> [dim_p, dim_q]` transform in-place into
// `slot_buf` using `s_xform` (`<= 784` doubles) as ping-pong workspace.
// ---------------------------------------------------------------------------
__device__ void transform_2c_slot_inplace_block_device(
    int lp,
    int lq,
    GpuAxisMode mp,
    GpuAxisMode mq,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ slot_buf,
    double* __restrict__ s_xform)
{
    const double* cur =
        block_transform_2axis_scaled_device(lp, lq, mp, mq, prescale, ftab, slot_buf, s_xform);
    if (cur != slot_buf) {
        const int total_out = gpu_axis_output_dim(lp, mp) * gpu_axis_output_dim(lq, mq);
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            slot_buf[idx] = cur[idx];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2c DF `d1` (`nsets = 6`, `lP, lQ <= 6`) Tier-1 & Tier-2 kernels
// Tier-2 static shared memory: `(192 + 3*784 + 784 + 32) * 8 + 4` = 26.22 KB.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_2c_d1_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // For `lP + lQ <= 3`, max `ncart(lP) * ncart(lQ)` is `(d|p)` = `6 * 3 = 18`.
    double cart3[3 * 18];
    double xform_tmp[18];
    evaluate_2c_d1_serial_device(
        tasks[tid], bra_shells, bra_prim_pairs, ket_shells, ket_prim_pairs,
        rsh, prescale, tables, nbf_sub_ket, plane_stride, cart3, xform_tmp, d_out);
}

__global__ __launch_bounds__(kDfTier2Threads) void df_2c_d1_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_cart3[3 * 784];  // max 28 * 28 (`l <= 6`)
    __shared__ double s_xform[784];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = bra_shells[task.p];
        const GpuAuxShellEntry sq = ket_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;

        for (int idx = static_cast<int>(threadIdx.x); idx < 3 * ncart2; idx += kDfTier2Threads) {
            s_cart3[idx] = 0.0;
        }
        __syncthreads();

        const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
        Df2cD1BlockAccumPolicy policy{meta, nq, ncart2, s_cart3};
        for_each_df2c_rys_vrr_root_device<1>(
            sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
        for (int ax = 0; ax < 3; ++ax) {
            transform_2c_slot_inplace_block_device(
                lp, lq, mp, mq, prescale, *tables.fused_xform,
                s_cart3 + ax * ncart2, s_xform);
        }

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int total_out = dim_p * dim_q;
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_2c_d1_elem_device(
                task, dim_q, meta.X, nbf_sub_ket, plane_stride,
                s_cart3, ncart2, idx, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2c DF `d2` (`nsets = 21`, `lP, lQ <= 5`) Tier-1 & Tier-2 kernels
// Tier-2 static shared memory: `(192 + 6*441 + 441 + 32) * 8 + 4` = 25.87 KB.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_2c_d2_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 9];
    double xform_tmp[9];
    evaluate_2c_d2_serial_device(
        tasks[tid], bra_shells, bra_prim_pairs, ket_shells, ket_prim_pairs,
        rsh, prescale, tables, nbf_sub_ket, plane_stride, cart6, xform_tmp, d_out);
}

__global__ __launch_bounds__(kDfTier2Threads) void df_2c_d2_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_cart6[6 * 441];  // max 21 * 21 (`l <= 5`)
    __shared__ double s_xform[441];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = bra_shells[task.p];
        const GpuAuxShellEntry sq = ket_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;

        for (int idx = static_cast<int>(threadIdx.x); idx < 6 * ncart2; idx += kDfTier2Threads) {
            s_cart6[idx] = 0.0;
        }
        __syncthreads();

        const Df2cRysMeta meta = make_df2c_rys_meta<2>(lp, lq);
        Df2cD2BlockAccumPolicy policy{meta, nq, ncart2, s_cart6};
        for_each_df2c_rys_vrr_root_device<2>(
            sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
        for (int uv = 0; uv < 6; ++uv) {
            transform_2c_slot_inplace_block_device(
                lp, lq, mp, mq, prescale, *tables.fused_xform,
                s_cart6 + uv * ncart2, s_xform);
        }

        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int total_out = dim_p * dim_q;
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_2c_d2_elem_device(
                task, dim_q, nbf_sub_ket, plane_stride,
                s_cart6, ncart2, idx, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Direct 2c DF `d1` & `d2` contraction kernels
//   - Tier-1 (`lP + lQ <= 3`): 1 thread = 1 canonical `(p >= q)` pair
//   - Tier-2 (`lP + lQ > 3`):  1 block (`128` threads) = 1 canonical `(p >= q)` pair
//     Static shared memory: `< 15 KB << 48 KB`.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_2c_contract_d1_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const Df2cTask task = tasks[tid];
    double w0[36];
    double w1[36];
    double gp[3];
    contract_2c_d1_pair_serial_device(
        task.p, task.q, shells, prim_pairs, d_D, naux, rsh, prescale, tables, w0, w1, gp);

    const int ap = shells[task.p].atom;
    const int aq = shells[task.q].atom;
    for (int ax = 0; ax < 3; ++ax) {
        if (gp[ax] == 0.0) continue;
        if (ap >= 0) gpu_atomic_add_f64(d_grad + 3 * ap + ax, gp[ax]);
        if (aq >= 0) gpu_atomic_add_f64(d_grad + 3 * aq + ax, -gp[ax]);
    }
}

__global__ __launch_bounds__(kDfTier2Threads) void df_2c_contract_d1_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_w0[784];
    __shared__ double s_w1[784];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ double s_warp_red[3][4];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int total_dim = dim_p * dim_q;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        const auto bf_q = static_cast<std::size_t>(sq.bf_offset);

        for (int idx = tid; idx < total_dim; idx += kDfTier2Threads) {
            const int a = idx / dim_q;
            const int b = idx % dim_q;
            const std::size_t pa = bf_p + static_cast<std::size_t>(a);
            const std::size_t qb = bf_q + static_cast<std::size_t>(b);
            s_w0[idx] = (task.p == task.q) ? d_D[pa * naux + qb]
                                           : (d_D[pa * naux + qb] + d_D[qb * naux + pa]);
        }
        __syncthreads();

        const int l2[2] = {lp, lq};
        const GpuAxisMode m2[2] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
        };
        const double* w_cart = block_transform_naxis_transpose_device<2>(
            l2, m2, prescale, *tables.fused_xform, s_w0, s_w1);
        const int nq = gpu_ncart(lq);
        const int ncart2 = gpu_ncart(lp) * nq;
        const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
        Df2cContractD1BlockAccumPolicy policy{meta, nq, ncart2, w_cart, {0.0, 0.0, 0.0}};
        for_each_df2c_rys_vrr_root_device<1>(
            sp, prim_pairs, sq, prim_pairs, meta, rsh, tables, ctx, policy);

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        for (int ax = 0; ax < 3; ++ax) {
            const double v = warp_reduce_sum_f64(policy.acc_x[ax]);
            if (lane_id == 0) s_warp_red[ax][warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            const int ap = sp.atom;
            const int aq = sq.atom;
            for (int ax = 0; ax < 3; ++ax) {
                const double gp = meta.sign_p * (s_warp_red[ax][0] + s_warp_red[ax][1] +
                                                 s_warp_red[ax][2] + s_warp_red[ax][3]);
                if (gp == 0.0) continue;
                if (ap >= 0) gpu_atomic_add_f64(d_grad + 3 * ap + ax, gp);
                if (aq >= 0) gpu_atomic_add_f64(d_grad + 3 * aq + ax, -gp);
            }
        }
        __syncthreads();
    }
}

__device__ void scatter_2c_d2_hess_atomic_device(
    int ap,
    int aq,
    std::size_t ncoords,
    const double (&h6)[6],
    double* __restrict__ d_hess)
{
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int lo = (i < j) ? i : j;
            const int hi = (i < j) ? j : i;
            const double val = h6[gpu_tri_index(3, lo, hi)];
            if (val == 0.0) continue;
            if (ap >= 0) {
                gpu_atomic_add_f64(
                    d_hess + static_cast<std::size_t>(3 * ap + i) * ncoords +
                        static_cast<std::size_t>(3 * ap + j),
                    val);
            }
            if (aq >= 0) {
                gpu_atomic_add_f64(
                    d_hess + static_cast<std::size_t>(3 * aq + i) * ncoords +
                        static_cast<std::size_t>(3 * aq + j),
                    val);
            }
            if (ap >= 0 && aq >= 0) {
                gpu_atomic_add_f64(
                    d_hess + static_cast<std::size_t>(3 * ap + i) * ncoords +
                        static_cast<std::size_t>(3 * aq + j),
                    -val);
                gpu_atomic_add_f64(
                    d_hess + static_cast<std::size_t>(3 * aq + j) * ncoords +
                        static_cast<std::size_t>(3 * ap + i),
                    -val);
            }
        }
    }
}

__global__ __launch_bounds__(128) void df_2c_contract_d2_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const Df2cTask task = tasks[tid];
    double w0[25];
    double w1[25];
    double h6[6];
    contract_2c_d2_pair_serial_device(
        task.p, task.q, shells, prim_pairs, d_D, naux, rsh, prescale, tables, w0, w1, h6);
    scatter_2c_d2_hess_atomic_device(
        shells[task.p].atom, shells[task.q].atom, ncoords, h6, d_hess);
}

__global__ __launch_bounds__(kDfTier2Threads) void df_2c_contract_d2_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ double s_warp_red[6][4];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int total_dim = dim_p * dim_q;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        const auto bf_q = static_cast<std::size_t>(sq.bf_offset);

        for (int idx = tid; idx < total_dim; idx += kDfTier2Threads) {
            const int a = idx / dim_q;
            const int b = idx % dim_q;
            const std::size_t pa = bf_p + static_cast<std::size_t>(a);
            const std::size_t qb = bf_q + static_cast<std::size_t>(b);
            s_w0[idx] = (task.p == task.q) ? d_D[pa * naux + qb]
                                           : (d_D[pa * naux + qb] + d_D[qb * naux + pa]);
        }
        __syncthreads();

        const int l2[2] = {lp, lq};
        const GpuAxisMode m2[2] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
        };
        const double* w_cart = block_transform_naxis_transpose_device<2>(
            l2, m2, prescale, *tables.fused_xform, s_w0, s_w1);
        const int nq = gpu_ncart(lq);
        const int ncart2 = gpu_ncart(lp) * nq;
        const Df2cRysMeta meta = make_df2c_rys_meta<2>(lp, lq);
        Df2cContractD2BlockAccumPolicy policy{
            meta, nq, ncart2, w_cart, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        for_each_df2c_rys_vrr_root_device<2>(
            sp, prim_pairs, sq, prim_pairs, meta, rsh, tables, ctx, policy);

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        for (int uv = 0; uv < 6; ++uv) {
            const double v = warp_reduce_sum_f64(policy.acc6[uv]);
            if (lane_id == 0) s_warp_red[uv][warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            double h6[6];
            for (int uv = 0; uv < 6; ++uv) {
                h6[uv] = s_warp_red[uv][0] + s_warp_red[uv][1] +
                         s_warp_red[uv][2] + s_warp_red[uv][3];
            }
            scatter_2c_d2_hess_atomic_device(sp.atom, sq.atom, ncoords, h6, d_hess);
        }
        __syncthreads();
    }
}

}  // namespace

void rys_or_general_compute2c_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller = out_is_device
        ? "libaoint::gpu::compute2c_block_device"
        : "libaoint::gpu::compute2c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xs_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    const std::size_t nsets = ev.nshellsets();
    const bool zero_op = ev.is_zero_operator();

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t nbf_sub_bra =
        bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket =
        ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t mat_elems = checked_mul_size(nbf_sub_bra, nbf_sub_ket, caller);
    const std::size_t total_elems = checked_mul_size(nsets, mat_elems, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_compute2c_block_gpu(
            ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
            out_or_d_out, out_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    const bool same_ctx = bra_basis.same_shells(ket_basis);
    auto& bra_cache = ws_impl.aux_cache_a;
    bra_cache.prepare(
        bra_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);
    auto& ket_cache = same_ctx ? ws_impl.aux_cache_a : ws_impl.aux_cache_b;
    if (!same_ctx) {
        ket_cache.prepare(
            ket_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            stream);
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    std::vector<double> bra_ln_est;
    std::vector<double> ket_ln_est;
    if (use_ln_scr) {
        const auto& b_shells = bra_basis.shells();
        bra_ln_est.resize(static_cast<std::size_t>(bra_sh_end - bra_sh_begin));
        for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
            bra_ln_est[static_cast<std::size_t>(i - bra_sh_begin)] =
                estimate_unit_ln_scr(b_shells[static_cast<std::size_t>(i)], scr_method);
        }
        if (same_ctx && bra_sh_begin == ket_sh_begin && bra_sh_end == ket_sh_end) {
            ket_ln_est = bra_ln_est;
        } else {
            const auto& k_shells = ket_basis.shells();
            ket_ln_est.resize(static_cast<std::size_t>(ket_sh_end - ket_sh_begin));
            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                ket_ln_est[static_cast<std::size_t>(j - ket_sh_begin)] =
                    estimate_unit_ln_scr(k_shells[static_cast<std::size_t>(j)], scr_method);
            }
        }
    }

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf_bra_base = b_sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base = k_sh2bf[static_cast<std::size_t>(ket_sh_begin)];
    const bool single_pass = out_is_device || (total_elems <= kMaxDfDeviceDoubles);

    std::vector<Df2cTask> tier1_tasks;
    std::vector<Df2cTask> tier2_tasks;
    const int tier1_lsum_cap = (deriv == 0) ? 4 : ((deriv == 1) ? 3 : 2);

    int cur_bra = bra_sh_begin;
    while (cur_bra < bra_sh_end) {
        int next_bra = bra_sh_end;
        if (!single_pass) {
            next_bra = cur_bra + 1;
            while (next_bra < bra_sh_end) {
                const std::size_t rows =
                    bra_basis.shell_range_nbf(cur_bra, next_bra + 1);
                if (nsets * rows * nbf_sub_ket > kMaxDfDeviceDoubles) break;
                ++next_bra;
            }
        }

        const std::size_t chunk_bra_nbf = bra_basis.shell_range_nbf(cur_bra, next_bra);
        const std::size_t chunk_plane = chunk_bra_nbf * nbf_sub_ket;
        const std::size_t chunk_total = nsets * chunk_plane;
        const std::size_t bf_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_bra)];
        const bool use_sym = single_pass && same_ctx;
        const int ov_begin = std::max(cur_bra, ket_sh_begin);
        const int ov_end = std::min(next_bra, ket_sh_end);

        tier1_tasks.clear();
        tier2_tasks.clear();

        for (int i = cur_bra; i < next_bra; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const auto& sp = bra_cache.host_shells[si];
            if (sp.nprim_pairs <= 0) continue;

            const int off_i = static_cast<int>(b_sh2bf[si] - bf_chunk_base);
            const bool i_in_ov = use_sym && (i >= ov_begin && i < ov_end);

            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
                if (both_in_ov && j > i) continue;

                const auto sj = static_cast<std::size_t>(j);
                const auto& sq = ket_cache.host_shells[sj];
                if (sq.nprim_pairs <= 0) continue;

                if (eff_cutoff > 0.0) {
                    if (sb != nullptr) {
                        if (sb->has_aux()) {
                            const double bnd =
                                (deriv == 0)
                                    ? sb->aux_pair_bound_d0(i, j)
                                    : ((deriv == 1) ? sb->max_aux_pair_bound_d1(i, j)
                                                    : sb->max_aux_pair_bound_d2(i, j));
                            if (bnd * abs_ps < eff_cutoff) continue;
                        }
                    } else if (use_ln_scr) {
                        const double be =
                            bra_ln_est[static_cast<std::size_t>(i - bra_sh_begin)];
                        const double ke =
                            ket_ln_est[static_cast<std::size_t>(j - ket_sh_begin)];
                        if (!pass_ln_pair(be, ke, ln_cut)) continue;
                    }
                }

                Df2cTask t{};
                t.p = i;
                t.q = j;
                t.row_off = off_i;
                t.col_off = static_cast<int>(k_sh2bf[sj] - bf_ket_base);
                if (both_in_ov && i != j) {
                    t.mirror_row_off = static_cast<int>(b_sh2bf[sj] - bf_chunk_base);
                    t.mirror_col_off = static_cast<int>(k_sh2bf[si] - bf_ket_base);
                }

                if (sp.l + sq.l <= tier1_lsum_cap) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                }
            }
        }

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_dst = nullptr;
        if (out_is_device) {
            d_dst = out_or_d_out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_dst, 0, chunk_total * sizeof(double), stream));
        } else {
            d_dst = chunk_scope.zero<double>(chunk_total);
        }
        const GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<Df2cTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            GpuScratchScope task_scope(ws_impl.scratch_arena, stream);
            Df2cTask* d_tasks = task_scope.upload(all_tasks.data(), all_tasks.size());

            const std::size_t max_blocks =
                static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count));
            constexpr std::size_t kMax2cLaunch = 16u * 1024u * 1024u;

            if (deriv == 0) {
                for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t1 - t0);
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
                    df_2c_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_tasks + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t2 - t0);
                    const unsigned int grid =
                        static_cast<unsigned int>(std::min<std::size_t>(sub, max_blocks));
                    df_2c_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        d_tasks + n_t1 + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else if (deriv == 1) {
                for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t1 - t0);
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
                    df_2c_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_tasks + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t2 - t0);
                    const unsigned int grid =
                        static_cast<unsigned int>(std::min<std::size_t>(sub, max_blocks));
                    df_2c_d1_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        d_tasks + n_t1 + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else {
                for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t1 - t0);
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
                    df_2c_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_tasks + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax2cLaunch) {
                    const std::size_t sub = std::min(kMax2cLaunch, n_t2 - t0);
                    const unsigned int grid =
                        static_cast<unsigned int>(std::min<std::size_t>(sub, max_blocks));
                    df_2c_d2_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        d_tasks + n_t1 + t0,
                        static_cast<int>(sub),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }

        if (!out_is_device) {
            const std::size_t dst_row_off = (bf_chunk_base - bf_bra_base) * nbf_sub_ket;
            if (single_pass) {
                chunk_scope.copy_d2h(out_or_d_out, d_dst, chunk_total);
            } else {
                for (std::size_t s = 0; s < nsets; ++s) {
                    chunk_scope.copy_d2h(
                        out_or_d_out + s * mat_elems + dst_row_off,
                        d_dst + s * chunk_plane,
                        chunk_plane);
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_bra = next_bra;
    }
}

}  // namespace detail

void compute2c_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute2c_block_gpu(
        ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

namespace {

void contract_2c_deriv_common(
    int required_deriv,
    const char* caller,
    const Evaluator& ev,
    const double* D_aux,
    double* out_buf,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xs");
    }
    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const BasisContext& aux_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (!aux_basis.same_shells(ket_basis) ||
        aux_basis.shell2atom() != ket_basis.shell2atom()) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }

    const int natoms = aux_basis.natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    const std::size_t out_len =
        (required_deriv == 1)
            ? ncoords
            : detail::checked_mul_size(ncoords, ncoords, caller);
    const std::size_t naux = aux_basis.nbf();
    const std::size_t naux2 = detail::checked_mul_size(naux, naux, caller);

    if (out_len > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (naux > 0 && D_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D_aux buffer");
    }
    if (out_len > 0 && naux2 > 0 &&
        detail::buffers_overlap(D_aux, naux2, out_buf, out_len)) {
        throw std::invalid_argument(
            std::string(caller) + ": D_aux and output buffers must not overlap");
    }
    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, aux_basis, caller);
    }
    detail::validate_host_finite(D_aux, naux2, "D_aux", caller);
    if (out_len > 0) {
        std::fill_n(out_buf, out_len, 0.0);
    }
    if (out_len == 0 || naux == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported =
        ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (required_deriv == 1) {
            detail::general_contract_2c_deriv1_gpu(ev, D_aux, out_buf, ws, cutoff, dnorms);
        } else {
            detail::general_contract_2c_deriv2_gpu(ev, D_aux, out_buf, ws, cutoff, dnorms);
        }
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    ShellBlockNorms local_norms;
    const ShellBlockNorms* norms = dnorms;
    if (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() && norms == nullptr) {
        local_norms = compute_shell_block_norms(aux_basis, D_aux);
        norms = &local_norms;
    }

    const int nsh = aux_cache.nshells;
    const int tier1_lsum_cap = (required_deriv == 1) ? 3 : 2;
    std::vector<detail::Df2cTask> tier1_tasks;
    std::vector<detail::Df2cTask> tier2_tasks;

    for (int p = 0; p < nsh; ++p) {
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        for (int q = 0; q <= p; ++q) {
            const auto& sq = aux_cache.host_shells[static_cast<std::size_t>(q)];
            if (sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;

            if (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() && norms != nullptr) {
                const double w_l1 =
                    ((p == q) ? 1.0 : 2.0) *
                    norms->pair_l1[static_cast<std::size_t>(p) * static_cast<std::size_t>(nsh) +
                                   static_cast<std::size_t>(q)];
                const double bnd =
                    (required_deriv == 1) ? sb->max_aux_pair_bound_d1(p, q)
                                          : sb->max_aux_pair_bound_d2(p, q);
                if (bnd * abs_ps * w_l1 < eff_cutoff) continue;
            }

            detail::Df2cTask t{};
            t.p = p;
            t.q = q;
            if (sp.l + sq.l <= tier1_lsum_cap) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
            }
        }
    }

    const std::size_t n_t1 = tier1_tasks.size();
    const std::size_t n_t2 = tier2_tasks.size();
    if (n_t1 + n_t2 == 0) return;

    std::vector<detail::Df2cTask> all_tasks;
    all_tasks.reserve(n_t1 + n_t2);
    all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
    all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
    detail::GpuScratchScope scope(ws_impl.scratch_arena, stream);
    detail::Df2cTask* d_tasks = scope.upload(all_tasks.data(), all_tasks.size());
    double* d_D = scope.upload(D_aux, naux2);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const std::size_t max_blocks =
        static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count));
    constexpr std::size_t kMax2cLaunch = 16u * 1024u * 1024u;

    if (required_deriv == 1) {
        double* d_grad = scope.zero<double>(out_len);
        for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax2cLaunch) {
            const std::size_t sub = std::min(kMax2cLaunch, n_t1 - t0);
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
            detail::df_2c_contract_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks + t0,
                static_cast<int>(sub),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                d_D,
                naux, rsh, prescale, tables_view,
                d_grad);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax2cLaunch) {
            const std::size_t sub = std::min(kMax2cLaunch, n_t2 - t0);
            const unsigned int grid =
                static_cast<unsigned int>(std::min<std::size_t>(sub, max_blocks));
            detail::df_2c_contract_d1_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                d_tasks + n_t1 + t0,
                static_cast<int>(sub),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                d_D,
                naux, rsh, prescale, tables_view,
                d_grad);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        scope.copy_d2h(out_buf, d_grad, out_len);
    } else {
        double* d_hess = scope.zero<double>(out_len);
        for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax2cLaunch) {
            const std::size_t sub = std::min(kMax2cLaunch, n_t1 - t0);
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
            detail::df_2c_contract_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks + t0,
                static_cast<int>(sub),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                d_D,
                naux, ncoords, rsh, prescale, tables_view,
                d_hess);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax2cLaunch) {
            const std::size_t sub = std::min(kMax2cLaunch, n_t2 - t0);
            const unsigned int grid =
                static_cast<unsigned int>(std::min<std::size_t>(sub, max_blocks));
            detail::df_2c_contract_d2_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                d_tasks + n_t1 + t0,
                static_cast<int>(sub),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                d_D,
                naux, ncoords, rsh, prescale, tables_view,
                d_hess);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        scope.copy_d2h(out_buf, d_hess, out_len);
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

void contract_2c_deriv1(
    const Evaluator& ev,
    const double* D_aux,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2c_deriv_common(
        1, "libaoint::gpu::contract_2c_deriv1",
        ev, D_aux, grad_out, ws, cutoff, dnorms);
}

void contract_2c_deriv2(
    const Evaluator& ev,
    const double* D_aux,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_2c_deriv_common(
        2, "libaoint::gpu::contract_2c_deriv2",
        ev, D_aux, hess_out, ws, cutoff, dnorms);
}

}  // namespace libaoint::gpu
