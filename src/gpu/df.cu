// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "ao_transform.cuh"
#include "df_batch_half_kernels.cuh"
#include "df_kernels.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "linalg.cuh"
#include "md_block_kernels.cuh"
#include "one_body_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDfTier2Threads = 128;
inline constexpr std::size_t kMaxDfDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

// ---------------------------------------------------------------------------
// 2c DF Tier-1 kernel (`lP + lQ <= 4`, 1 thread = 1 `(P, Q)` pair)
// ---------------------------------------------------------------------------
__global__ void df_2c_tier1_kernel(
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
__global__ void df_2c_tier2_kernel(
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

        const int nroots = (lp + lq) / 2 + 1;
        const int s_k = lp + 1;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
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
                            lp, 0, lq, 0, seed,
                            cx[ax] * tr, cx[ax] * tr,
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart2;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nq;
                        const int ib_c = idx % nq;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        const double vx = vrr_x[cq.lx * s_k + cp.lx];
                        const double vy = vrr_y[cq.ly * s_k + cp.ly];
                        const double vz = vrr_z[cq.lz * s_k + cp.lz];
                        s_buf0[idx] = std::fma(vx * vy, vz, s_buf0[idx]);
                    }
                    __syncthreads();
                }
            }
        }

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

__device__ void transform_3c_slot_inplace_block_device(
    int lp,
    int l_hi,
    int l_lo,
    GpuAxisMode mp,
    GpuAxisMode m_hi,
    GpuAxisMode m_lo,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ slot_buf,
    double* __restrict__ s_xform)
{
    const double* cur = block_transform_3axis_scaled_device(
        lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, ftab, slot_buf, s_xform);
    if (cur != slot_buf) {
        const int total_out =
            gpu_axis_output_dim(lp, mp) *
            gpu_axis_output_dim(l_hi, m_hi) *
            gpu_axis_output_dim(l_lo, m_lo);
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
__global__ void df_2c_d1_tier1_kernel(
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

    double cart3[3 * 16];
    double xform_tmp[16];
    evaluate_2c_d1_serial_device(
        tasks[tid], bra_shells, bra_prim_pairs, ket_shells, ket_prim_pairs,
        rsh, prescale, tables, nbf_sub_ket, plane_stride, cart3, xform_tmp, d_out);
}

__global__ void df_2c_d1_tier2_kernel(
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

        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 1 : 0);
        const int lq_ext = lq + (X == 1 ? 1 : 0);
        const int nroots = (lp + lq + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;
                if (lp == 0 && lq == 0 && d2 == 0.0) continue;

                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                if (threadIdx.x == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, rho * d2, rho, base_pref, rsh, tables, s_t2, s_pw);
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
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                            lp_ext, 0, lq_ext, 0, seed,
                            cx[ax] * tr, cx[ax] * tr, -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = static_cast<int>(threadIdx.x);
                         elem < ncart2;
                         elem += kDfTier2Threads) {
                        const GpuCcaComp cp = gpu_cca_component(lp, elem / nq);
                        const GpuCcaComp cq = gpu_cca_component(lq, elem % nq);
                        double d1_v[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d1_v);
                        s_cart3[0 * ncart2 + elem] += d1_v[0];
                        s_cart3[1 * ncart2 + elem] += d1_v[1];
                        s_cart3[2 * ncart2 + elem] += d1_v[2];
                    }
                    __syncthreads();
                }
            }
        }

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
                task, dim_q, X, nbf_sub_ket, plane_stride,
                s_cart3, ncart2, idx, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2c DF `d2` (`nsets = 21`, `lP, lQ <= 5`) Tier-1 & Tier-2 kernels
// Tier-2 static shared memory: `(192 + 6*441 + 441 + 32) * 8 + 4` = 25.87 KB.
// ---------------------------------------------------------------------------
__global__ void df_2c_d2_tier1_kernel(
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

__global__ void df_2c_d2_tier2_kernel(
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

        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 2 : 0);
        const int lq_ext = lq + (X == 1 ? 2 : 0);
        const int nroots = (lp + lq + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                if (threadIdx.x == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, rho * d2, rho, base_pref, rsh, tables, s_t2, s_pw);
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
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                            lp_ext, 0, lq_ext, 0, seed,
                            cx[ax] * tr, cx[ax] * tr, -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = static_cast<int>(threadIdx.x);
                         elem < ncart2;
                         elem += kDfTier2Threads) {
                        const GpuCcaComp cp = gpu_cca_component(lp, elem / nq);
                        const GpuCcaComp cq = gpu_cca_component(lq, elem % nq);
                        double d2_v[6];
                        eval_2c_d2_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d2_v);
                        for (int uv = 0; uv < 6; ++uv) {
                            s_cart6[uv * ncart2 + elem] += d2_v[uv];
                        }
                    }
                    __syncthreads();
                }
            }
        }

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
__global__ void df_2c_contract_d1_tier1_kernel(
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
        if (ap >= 0) gpu_atomic_add_f64(d_grad + 3 * ap + ax, gp[ax]);
        if (aq >= 0) gpu_atomic_add_f64(d_grad + 3 * aq + ax, -gp[ax]);
    }
}

__global__ void df_2c_contract_d1_tier2_kernel(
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
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;
        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 1 : 0);
        const int lq_ext = lq + (X == 1 ? 1 : 0);
        const int nroots = (lp + lq + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        double acc_x[3] = {0.0, 0.0, 0.0};
        const GpuRysPreparedPair* b_pp = prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;
                if (lp == 0 && lq == 0 && d2 == 0.0) continue;

                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, rho * d2, rho, base_pref, rsh, tables, s_t2, s_pw);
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
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lq_ext, 0, seed,
                            cx[tid] * tr, cx[tid] * tr, -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = tid; elem < ncart2; elem += kDfTier2Threads) {
                        const double w = w_cart[elem];
                        if (w == 0.0) continue;
                        const GpuCcaComp cp = gpu_cca_component(lp, elem / nq);
                        const GpuCcaComp cq = gpu_cca_component(lq, elem % nq);
                        double d1_v[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d1_v);
                        acc_x[0] = std::fma(w, d1_v[0], acc_x[0]);
                        acc_x[1] = std::fma(w, d1_v[1], acc_x[1]);
                        acc_x[2] = std::fma(w, d1_v[2], acc_x[2]);
                    }
                    __syncthreads();
                }
            }
        }

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        for (int ax = 0; ax < 3; ++ax) {
            double v = acc_x[ax];
            for (unsigned int delta = 16; delta >= 1; delta >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, delta);
            }
            if (lane_id == 0) s_warp_red[ax][warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            const double sign_p = (X == 0) ? 1.0 : -1.0;
            const int ap = sp.atom;
            const int aq = sq.atom;
            for (int ax = 0; ax < 3; ++ax) {
                const double gp = sign_p * (s_warp_red[ax][0] + s_warp_red[ax][1] +
                                            s_warp_red[ax][2] + s_warp_red[ax][3]);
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

__global__ void df_2c_contract_d2_tier1_kernel(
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

__global__ void df_2c_contract_d2_tier2_kernel(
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
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;
        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 2 : 0);
        const int lq_ext = lq + (X == 1 ? 2 : 0);
        const int nroots = (lp + lq + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        double acc6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const GpuRysPreparedPair* b_pp = prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, rho * d2, rho, base_pref, rsh, tables, s_t2, s_pw);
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
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lq_ext, 0, seed,
                            cx[tid] * tr, cx[tid] * tr, -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = tid; elem < ncart2; elem += kDfTier2Threads) {
                        const double w = w_cart[elem];
                        if (w == 0.0) continue;
                        const GpuCcaComp cp = gpu_cca_component(lp, elem / nq);
                        const GpuCcaComp cq = gpu_cca_component(lq, elem % nq);
                        double d2_v[6];
                        eval_2c_d2_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d2_v);
                        for (int uv = 0; uv < 6; ++uv) {
                            acc6[uv] = std::fma(w, d2_v[uv], acc6[uv]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const int warp_id = tid >> 5;
        const int lane_id = tid & 31;
        for (int uv = 0; uv < 6; ++uv) {
            double v = acc6[uv];
            for (unsigned int delta = 16; delta >= 1; delta >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, delta);
            }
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

// Scales device orbital-pair screening values by `max(d_c_shell_l1[i], d_c_shell_l1[j])`
// asynchronously on stream (used by zero-copy `*_device` RI-K / half-transform drivers).
__global__ void df_3c_scale_obs_cands_by_mo_l1_kernel(
    Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const double* __restrict__ d_c_shell_l1)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_obs) return;
    const GpuShellPairEntry kp = obs_pairs[obs_cands[idx].obs_pair_idx];
    const double ci = d_c_shell_l1[kp.i];
    const double cj = d_c_shell_l1[kp.j];
    obs_cands[idx].scr_val *= (ci > cj ? ci : cj);
}

// ---------------------------------------------------------------------------
// 3c DF `d0` dedicated `(s | s s)` 2D kernel (`0 B` shared, `0 B` stack, full occupancy)
// `blockDim = (16, 8)`: 16 `obs_pairs` along `x` x 8 `aux` shells along `y`.
// ---------------------------------------------------------------------------
template <bool IsPureUnitCoulomb>
__global__ __launch_bounds__(128, 8) void df_3c_d0_sss_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    const double* __restrict__ boys_grid_cheb,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    const int obs_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int aux_idx = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        if (sp.nprim_pairs <= 0) continue;
        const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

        double sum = 0.0;
        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuMdPrimPair bp = b_pp[ib];
            const double bp_pref = kGpuTwoPi52 * bp.pref;
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuMdPrimPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                const double inv_s = rsqrt_s * rsqrt_s;
                const double rho = (bp.zeta * kp.zeta) * inv_s;
                const double base_pref = (bp_pref * kp.pref) * rsqrt_s;
                sum += eval_rsh_boys_f0_fast_device<IsPureUnitCoulomb>(
                    rho, pq, base_pref, rsh, boys_grid_cheb);
            }
        }

        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        scatter_3c_tile_element_device(
            aux_on_bra, oc.swapped_obs != 0u, 1, 1, 1,
            r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
            n2, n3, 0, prescale * sum, d_out);
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` dedicated 1-center `(X | s s)` (`1 <= Lp <= 4`) compile-time unrolled
// MD 2D kernel (`0 B` local stack, `2..18 KB` shared -> 5..16 blocks/SM, 0 Rys roots!).
// ---------------------------------------------------------------------------
template <int Lp, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(64, (Lp <= 2) ? 8 : ((Lp == 3) ? 5 : 4))
void df_3c_d0_xss_md_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuAxisMode mode_p,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int kNH = gpu_num_hermite(Lp);
    constexpr int kHTop0 = gpu_num_hermite(Lp - 1);

    __shared__ double s_R_tot[kNH][65];
    __shared__ GpuAuxSparseEHat s_ehat_p;

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * 16 + tx;

    load_aux_sparse_ehat_block_device(
        tables, Lp, mode_p, /*apply_parity_sign=*/false, tid, 64, s_ehat_p);
    __syncthreads();

    const int obs_idx = static_cast<int>(blockIdx.x) * 16 + tx;
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    const int dim_p = s_ehat_p.dim_out;
    const bool top_only = (s_ehat_p.pure_top_only != 0);
    const bool swapped = (oc.swapped_obs != 0u);
    const int step_y = static_cast<int>(gridDim.y) * 4;

    for (int aux_idx = static_cast<int>(blockIdx.y) * 4 + ty;
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        if (sp.nprim_pairs <= 0) continue;
        const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

        LIBAOINT_GPU_UNROLL
        for (int h = 0; h < kNH; ++h) s_R_tot[h][tid] = 0.0;

        if (top_only) {
            for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                const GpuMdPrimPair bp = b_pp[ib];
                const double bp_fac =
                    kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, Lp);
                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuMdPrimPair kp = k_pp[ik];
                    const double pq[3] = {
                        bp.center[0] - kp.center[0],
                        bp.center[1] - kp.center[1],
                        bp.center[2] - kp.center[2],
                    };
                    const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                    const double inv_s = rsqrt_s * rsqrt_s;
                    const double rho = (bp.zeta * kp.zeta) * inv_s;
                    const double base_pref = (bp_fac * kp.pref) * rsqrt_s;
                    double r_tmp[kNH];
                    eval_rsh_hermite_r_static_strided_device<Lp, IsPureUnitCoulomb, 1>(
                        rho, pq, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                    LIBAOINT_GPU_UNROLL
                    for (int h = kHTop0; h < kNH; ++h) {
                        s_R_tot[h][tid] += r_tmp[h];
                    }
                }
            }
        } else {
            for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                const GpuMdPrimPair bp = b_pp[ib];
                const double bp_pref = kGpuTwoPi52 * bp.pref;
                const double sc_top = gpu_int_pow_small(bp.half_inv, Lp);
                const double sc_m2 =
                    (Lp >= 2) ? gpu_int_pow_small(bp.half_inv, Lp - 1) : 0.0;
                const double sc_m4 =
                    (Lp >= 4) ? gpu_int_pow_small(bp.half_inv, Lp - 2) : 0.0;
                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuMdPrimPair kp = k_pp[ik];
                    const double pq[3] = {
                        bp.center[0] - kp.center[0],
                        bp.center[1] - kp.center[1],
                        bp.center[2] - kp.center[2],
                    };
                    const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                    const double inv_s = rsqrt_s * rsqrt_s;
                    const double rho = (bp.zeta * kp.zeta) * inv_s;
                    const double base_pref = (bp_pref * kp.pref) * rsqrt_s;
                    double r_tmp[kNH];
                    eval_rsh_hermite_r_static_strided_device<Lp, IsPureUnitCoulomb, 1>(
                        rho, pq, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                    LIBAOINT_GPU_UNROLL
                    for (int h = kHTop0; h < kNH; ++h) {
                        s_R_tot[h][tid] = std::fma(sc_top, r_tmp[h], s_R_tot[h][tid]);
                    }
                    if constexpr (Lp >= 2) {
                        constexpr int kHM2_0 = (Lp == 2) ? 0 : gpu_num_hermite(Lp - 3);
                        constexpr int kHM2_1 = gpu_num_hermite(Lp - 2);
                        LIBAOINT_GPU_UNROLL
                        for (int h = kHM2_0; h < kHM2_1; ++h) {
                            s_R_tot[h][tid] = std::fma(sc_m2, r_tmp[h], s_R_tot[h][tid]);
                        }
                    }
                    if constexpr (Lp >= 4) {
                        s_R_tot[0][tid] = std::fma(sc_m4, r_tmp[0], s_R_tot[0][tid]);
                    }
                }
            }
        }

        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        for (int a_p = 0; a_p < dim_p; ++a_p) {
            double val = 0.0;
            const int e_end = s_ehat_p.row_ptr[a_p + 1];
            for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                const int h = gpu_hermite_index(
                    static_cast<int>(s_ehat_p.t1[e]),
                    static_cast<int>(s_ehat_p.u1[e]),
                    static_cast<int>(s_ehat_p.v1[e]));
                val = std::fma(s_ehat_p.val[e], s_R_tot[h][tid], val);
            }
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, 1, 1,
                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                n2, n3, a_p, prescale * val, d_out);
        }
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Cooperative-`E_cd` Compile-Time Unrolled Low-L MD 2D Kernel
// (`0 <= Lp <= 2, 1 <= Lcd <= 2, L = Lp + Lcd <= 4`, consuming cached `obs_e_tilde`).
// `blockDim = (16, 4) = 64` (`16` aux shells x `4` obs pairs = 64 triplets/block,
//  `0 B` local stack spills, shared `s_E_cd[4][90]` = 2.88 KB!).
// ---------------------------------------------------------------------------
template <int Lp, int Lcd, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(64, (Lp + Lcd <= 2) ? 8 : ((Lp + Lcd == 3) ? 5 : 3))
void df_3c_d0_low_l_md_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuAxisMode mode_p,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int kL = Lp + Lcd;
    constexpr int kNHCd = gpu_num_hermite(Lcd);
    constexpr int kNLowCd = gpu_num_hermite(Lcd - 1);
    constexpr int kNTopCd = gpu_ncart(Lcd);
    constexpr int kNHL = gpu_num_hermite(kL);
    constexpr int kMaxDimP = (Lp == 0) ? 1 : ((Lp == 1) ? 3 : 6);
    constexpr int kMaxDimCd = (Lcd == 1) ? 3 : 9;
    constexpr int kMaxELowCd = kNLowCd * kMaxDimCd;
    constexpr int kRRows = (Lp == 0) ? 1 : kNHL;

    __shared__ double s_E_cd_low[4][kMaxELowCd];
    __shared__ double s_R_sh[kRRows][65];
    __shared__ double s_w_top[kMaxDimP * kNTopCd][65];
    __shared__ GpuMdPrimPair s_kp[4];
    __shared__ std::int64_t s_e_base[4];
    __shared__ int s_k_nprim[4];
    __shared__ int s_k_pp_off[4];
    __shared__ double s_k_scr[4];
    __shared__ int s_max_k_cd;
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ GpuSmallPairTopCsr s_top_cd;
    __shared__ std::uint8_t s_tuv_cd[10][3];

    const int tx = static_cast<int>(threadIdx.x);  // 0..15 (aux lane)
    const int ty = static_cast<int>(threadIdx.y);  // 0..3  (obs_pair lane)
    const int tid = ty * 16 + tx;

    const int obs_idx = static_cast<int>(blockIdx.x) * 4 + ty;
    const bool valid_obs = (obs_idx < num_obs);
    Df3cObsPairCandD0 oc{};
    if (valid_obs) {
        oc = obs_cands[obs_idx];
    }

    load_pair_top_csr_block_device(
        tables, l_hi, mode_hi, l_lo, mode_lo, prescale, tid, 64, s_top_cd);
    if constexpr (Lp > 0) {
        load_aux_sparse_ehat_block_device(
            tables, Lp, mode_p, /*apply_parity_sign=*/true, tid, 64, s_ehat_p);
        load_hermite_tuv_block_device(tables, kNHCd, tid, 64, s_tuv_cd);
    }
    if (tx == 0) {
        if (valid_obs) {
            const GpuShellPairEntry kp_e = obs_pairs[oc.obs_pair_idx];
            s_k_nprim[ty] = kp_e.nprim_pairs;
            s_k_pp_off[ty] = kp_e.prim_pair_offset;
            s_e_base[ty] = obs_e_offsets[oc.obs_pair_idx];
            s_k_scr[ty] = oc.scr_val;
        } else {
            s_k_nprim[ty] = 0;
            s_k_pp_off[ty] = 0;
            s_e_base[ty] = -1;
            s_k_scr[ty] = 0.0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mk = 0;
        for (int y = 0; y < 4; ++y) {
            if (s_k_nprim[y] > mk) mk = s_k_nprim[y];
        }
        s_max_k_cd = mk;
    }
    __syncthreads();

    const int max_k_cd = s_max_k_cd;
    if (max_k_cd <= 0) return;

    const int dim_p = (Lp == 0) ? 1 : s_ehat_p.dim_out;
    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int e_cd_full_sz = kNHCd * dim_cd;
    const int e_cd_low_sz = kNLowCd * dim_cd;
    const int step_y = static_cast<int>(gridDim.y) * 16;

    for (int aux_base = static_cast<int>(blockIdx.y) * 16;
         aux_base < num_aux;
         aux_base += step_y) {
        const int aux_idx = aux_base + tx;
        const bool valid_aux = (aux_idx < num_aux);
        Df3cAuxCandD0 ac{};
        GpuAuxShellEntry sp{};
        bool active_pair = false;
        if (valid_aux && valid_obs && s_k_nprim[ty] > 0) {
            ac = aux_cands[aux_idx];
            if (pass_d0_pair_screen_device(
                    scr_mode, ac.scr_val, s_k_scr[ty], abs_ps, scr_thresh)) {
                sp = aux_shells[ac.aux_sh];
                active_pair = (sp.nprim_pairs > 0);
            }
        }

        double acc[kMaxDimP * kMaxDimCd];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxDimP * kMaxDimCd; ++k) acc[k] = 0.0;
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxDimP * kNTopCd; ++k) s_w_top[k][tid] = 0.0;

        for (int ik = 0; ik < max_k_cd; ++ik) {
            const bool y_has_ik = (ik < s_k_nprim[ty]);
            if (y_has_ik) {
                if (tx == 0) {
                    s_kp[ty] = obs_prim_pairs[s_k_pp_off[ty] + ik];
                }
                const double* g_e =
                    obs_e_tilde + s_e_base[ty] + static_cast<std::int64_t>(ik) * e_cd_full_sz;
                for (int idx = tx; idx < e_cd_low_sz; idx += 16) {
                    s_E_cd_low[ty][idx] = prescale * gpu_ldg(g_e + idx);
                }
            }
            __syncthreads();

            if (active_pair && y_has_ik) {
                const GpuMdPrimPair kp = s_kp[ty];
                const double top_scale = kp.pref * gpu_int_pow_small(kp.half_inv, Lcd);
                const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

                if constexpr (Lp == 0) {
                    double r_sum[kNHCd];
                    LIBAOINT_GPU_UNROLL
                    for (int q = 0; q < kNHCd; ++q) r_sum[q] = 0.0;

                    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                        const GpuMdPrimPair bp = b_pp[ib];
                        const double qp[3] = {
                            kp.center[0] - bp.center[0],
                            kp.center[1] - bp.center[1],
                            kp.center[2] - bp.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (bp.zeta * kp.zeta) * inv_s;
                        const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                        double r_tmp[kNHCd];
                        eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                            rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                        LIBAOINT_GPU_UNROLL
                        for (int q = 0; q < kNHCd; ++q) r_sum[q] += r_tmp[q];
                    }

                    LIBAOINT_GPU_UNROLL
                    for (int q = 0; q < kNLowCd; ++q) {
                        const double rq = r_sum[q];
                        LIBAOINT_GPU_UNROLL
                        for (int cd = 0; cd < kMaxDimCd; ++cd) {
                            if (cd < dim_cd) {
                                acc[cd] = std::fma(rq, s_E_cd_low[ty][q * dim_cd + cd], acc[cd]);
                            }
                        }
                    }
                    LIBAOINT_GPU_UNROLL
                    for (int qt = 0; qt < kNTopCd; ++qt) {
                        s_w_top[qt][tid] = std::fma(top_scale, r_sum[kNLowCd + qt], s_w_top[qt][tid]);
                    }
                } else {
                    const bool top_only = (s_ehat_p.pure_top_only != 0);
                    if (top_only) {
                        LIBAOINT_GPU_UNROLL
                        for (int h = 0; h < kNHL; ++h) s_R_sh[h][tid] = 0.0;

                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuMdPrimPair bp = b_pp[ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, Lp)) *
                                rsqrt_s;
                            double r_tmp[kNHL];
                            eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                                rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                            LIBAOINT_GPU_UNROLL
                            for (int h = 0; h < kNHL; ++h) {
                                s_R_sh[h][tid] += r_tmp[h];
                            }
                        }

                        double w_low[kMaxDimP][kNLowCd];
                        LIBAOINT_GPU_UNROLL
                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                            if (ap < dim_p) {
                                const int e_end = s_ehat_p.row_ptr[ap + 1];
                                LIBAOINT_GPU_UNROLL
                                for (int q = 0; q < kNLowCd; ++q) {
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    double wv = 0.0;
                                    for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        wv = std::fma(s_ehat_p.val[e], s_R_sh[h_pq][tid], wv);
                                    }
                                    w_low[ap][q] = wv;
                                }
                                LIBAOINT_GPU_UNROLL
                                for (int qt = 0; qt < kNTopCd; ++qt) {
                                    const int q = kNLowCd + qt;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    double wv = 0.0;
                                    for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        wv = std::fma(s_ehat_p.val[e], s_R_sh[h_pq][tid], wv);
                                    }
                                    s_w_top[ap * kNTopCd + qt][tid] = std::fma(
                                        top_scale, wv, s_w_top[ap * kNTopCd + qt][tid]);
                                }
                            } else {
                                LIBAOINT_GPU_UNROLL
                                for (int q = 0; q < kNLowCd; ++q) w_low[ap][q] = 0.0;
                            }
                        }
                        LIBAOINT_GPU_UNROLL
                        for (int q = 0; q < kNLowCd; ++q) {
                            LIBAOINT_GPU_UNROLL
                            for (int cd = 0; cd < kMaxDimCd; ++cd) {
                                if (cd < dim_cd) {
                                    const double ev = s_E_cd_low[ty][q * dim_cd + cd];
                                    LIBAOINT_GPU_UNROLL
                                    for (int ap = 0; ap < kMaxDimP; ++ap) {
                                        acc[ap * kMaxDimCd + cd] = std::fma(
                                            w_low[ap][q], ev, acc[ap * kMaxDimCd + cd]);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuMdPrimPair bp = b_pp[ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                            double r_tmp[kNHL];
                            eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                                rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                            LIBAOINT_GPU_UNROLL
                            for (int h = 0; h < kNHL; ++h) s_R_sh[h][tid] = r_tmp[h];

                            double w_low[kMaxDimP][kNLowCd];
                            LIBAOINT_GPU_UNROLL
                            for (int ap = 0; ap < kMaxDimP; ++ap) {
                                if (ap < dim_p) {
                                    const int e_end = s_ehat_p.row_ptr[ap + 1];
                                    LIBAOINT_GPU_UNROLL
                                    for (int q = 0; q < kNLowCd; ++q) {
                                        const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                        const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                        const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                        double wv = 0.0;
                                        for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                            const int h_pq = gpu_hermite_index(
                                                static_cast<int>(s_ehat_p.t1[e]) + t2,
                                                static_cast<int>(s_ehat_p.u1[e]) + u2,
                                                static_cast<int>(s_ehat_p.v1[e]) + v2);
                                            const double sc =
                                                s_ehat_p.val[e] *
                                                gpu_int_pow_small(
                                                    bp.half_inv,
                                                    static_cast<int>(s_ehat_p.sigma_pow[e]));
                                            wv = std::fma(sc, s_R_sh[h_pq][tid], wv);
                                        }
                                        w_low[ap][q] = wv;
                                    }
                                    LIBAOINT_GPU_UNROLL
                                    for (int qt = 0; qt < kNTopCd; ++qt) {
                                        const int q = kNLowCd + qt;
                                        const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                        const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                        const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                        double wv = 0.0;
                                        for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                            const int h_pq = gpu_hermite_index(
                                                static_cast<int>(s_ehat_p.t1[e]) + t2,
                                                static_cast<int>(s_ehat_p.u1[e]) + u2,
                                                static_cast<int>(s_ehat_p.v1[e]) + v2);
                                            const double sc =
                                                s_ehat_p.val[e] *
                                                gpu_int_pow_small(
                                                    bp.half_inv,
                                                    static_cast<int>(s_ehat_p.sigma_pow[e]));
                                            wv = std::fma(sc, s_R_sh[h_pq][tid], wv);
                                        }
                                        s_w_top[ap * kNTopCd + qt][tid] = std::fma(
                                            top_scale, wv, s_w_top[ap * kNTopCd + qt][tid]);
                                    }
                                } else {
                                    LIBAOINT_GPU_UNROLL
                                    for (int q = 0; q < kNLowCd; ++q) w_low[ap][q] = 0.0;
                                }
                            }
                            LIBAOINT_GPU_UNROLL
                            for (int q = 0; q < kNLowCd; ++q) {
                                LIBAOINT_GPU_UNROLL
                                for (int cd = 0; cd < kMaxDimCd; ++cd) {
                                    if (cd < dim_cd) {
                                        const double ev = s_E_cd_low[ty][q * dim_cd + cd];
                                        LIBAOINT_GPU_UNROLL
                                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                                            acc[ap * kMaxDimCd + cd] = std::fma(
                                                w_low[ap][q], ev, acc[ap * kMaxDimCd + cd]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_pair) {
            LIBAOINT_GPU_UNROLL
            for (int cd = 0; cd < kMaxDimCd; ++cd) {
                if (cd < dim_cd) {
                    const int p_beg = s_top_cd.row_ptr[cd];
                    const int p_end = s_top_cd.row_ptr[cd + 1];
                    for (int p = p_beg; p < p_end; ++p) {
                        const int qt = static_cast<int>(s_top_cd.q_top[p]);
                        const double cv = s_top_cd.val[p];
                        LIBAOINT_GPU_UNROLL
                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                            acc[ap * kMaxDimCd + cd] = std::fma(
                                s_w_top[ap * kNTopCd + qt][tid], cv, acc[ap * kMaxDimCd + cd]);
                        }
                    }
                }
            }
            const bool swapped = (oc.swapped_obs != 0u);
            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            LIBAOINT_GPU_UNROLL
            for (int ap = 0; ap < kMaxDimP; ++ap) {
                if (ap < dim_p) {
                    LIBAOINT_GPU_UNROLL
                    for (int cd = 0; cd < kMaxDimCd; ++cd) {
                        if (cd < dim_cd) {
                            scatter_3c_tile_element_device(
                                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                                n2, n3, ap * dim_cd + cd,
                                acc[ap * kMaxDimCd + cd], d_out);
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Streaming-`E_cd` High-Occupancy Asymmetric `(s | C D)` MD Kernel
// (`lp == 0, 3 <= Lcd <= 8`, e.g. `(s|dd)`, `(s|ff)`, `(s|gg)`):
//   - Streams cached `obs_e_tilde` via `gpu_ldg` (`0 B` of `s_E_cd` in shared memory!)
//   - `s_R_work[kNHerm][33]` <= 22.2 KB for `Lcd <= 6` (`(s|ff)`) -> **4 blocks/SM**!
//   - Up to 32 threads evaluate static-unrolled `R(Q - P)` simultaneously with 0 barriers!
// ---------------------------------------------------------------------------
template <int Lcd, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(128, (Lcd <= 4) ? 4 : ((Lcd <= 6) ? 3 : 2))
void df_3c_d0_s_cd_stream_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int kNHerm = gpu_num_hermite(Lcd);
    constexpr int kNLow = gpu_num_hermite(Lcd - 1);
    constexpr int kNTop = gpu_ncart(Lcd);
    constexpr int kTileAux = (Lcd >= 7) ? 16 : 32;
    constexpr int kRStride = kTileAux + 1;
    constexpr int kNtx = 16;
    constexpr int kNty = 8;
    constexpr int kMaxRows = kTileAux / kNty;  // 4 for Lcd<=6, 2 for Lcd>=7
    constexpr int kCols = 4;                   // 16 * 4 = 64 >= dim_cd

    __shared__ double s_R_work[kNHerm][kRStride];
    __shared__ double s_R_top[kNTop][kRStride];
    __shared__ GpuMedPairTopCsr s_top_cd;
    __shared__ std::uint8_t s_active_list[32];
    __shared__ int s_n_active;

    const int obs_idx = static_cast<int>(blockIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    load_pair_top_csr_block_device(
        tables, l_hi, mode_hi, l_lo, mode_lo, 1.0, tid, 128, s_top_cd);
    __syncthreads();

    const std::int64_t pair_e_base = obs_e_offsets[oc.obs_pair_idx];
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;
    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int e_cd_sz = kNHerm * dim_cd;
    const int step_y = static_cast<int>(gridDim.y) * kTileAux;

    for (int p_tile_base = static_cast<int>(blockIdx.y) * kTileAux;
         p_tile_base < num_aux;
         p_tile_base += step_y) {
        const int p_count =
            (p_tile_base + kTileAux <= num_aux) ? kTileAux : (num_aux - p_tile_base);

        if (tid == 0) {
            int na = 0;
            for (int lp_idx = 0; lp_idx < p_count; ++lp_idx) {
                const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (aux_shells[ac.aux_sh].nprim_pairs <= 0) continue;
                s_active_list[na++] = static_cast<std::uint8_t>(lp_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        for (int idx = tid; idx < n_active * kNTop; idx += 128) {
            s_R_top[idx % kNTop][idx / kNTop] = 0.0;
        }
        __syncthreads();

        double acc[kMaxRows][kCols];
        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < kMaxRows; ++r) {
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kCols; ++c) acc[r][c] = 0.0;
        }

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuMdPrimPair kp = k_pp[ik];
            const double top_scale = kp.pref * gpu_int_pow_small(kp.half_inv, Lcd);
            const double* g_e_cd =
                obs_e_tilde + pair_e_base + static_cast<std::int64_t>(ik) * e_cd_sz;

            int act_off = 0;
            while (act_off < n_active) {
                const int rem = n_active - act_off;
                int max_kp = 1;
                for (int w = 0; w < rem; ++w) {
                    const int np_p =
                        aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                            .nprim_pairs;
                    if (np_p > max_kp) max_kp = np_p;
                }

                int n_wave = 1;
                int col_stride = 1;
                if (max_kp == 1) {
                    n_wave = rem;  // rem <= kTileAux
                    if (tid < n_wave) {
                        const int lp_idx = static_cast<int>(s_active_list[act_off + tid]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset];
                        const double qp[3] = {
                            kp.center[0] - bp.center[0],
                            kp.center[1] - bp.center[1],
                            kp.center[2] - bp.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (bp.zeta * kp.zeta) * inv_s;
                        const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                        eval_rsh_hermite_r_static_strided_device<Lcd, IsPureUnitCoulomb, kRStride>(
                            rho, qp, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][tid]);
                    }
                    __syncthreads();
                } else if (max_kp <= (kTileAux / 2)) {
                    const int workers = max_kp;
                    n_wave = kTileAux / workers;
                    if (rem < n_wave) n_wave = rem;
                    col_stride = workers;
                    const int total_slots = n_wave * workers;
                    if (tid < total_slots) {
                        const int w = tid / workers;
                        const int ib = tid % workers;
                        const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        if (ib < sp.nprim_pairs) {
                            const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                            eval_rsh_hermite_r_static_strided_device<Lcd, IsPureUnitCoulomb, kRStride>(
                                rho, qp, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][tid]);
                        } else {
                            LIBAOINT_GPU_UNROLL
                            for (int q = 0; q < kNHerm; ++q) s_R_work[q][tid] = 0.0;
                        }
                    }
                    __syncthreads();

                    for (int idx = tid; idx < n_wave * kNHerm; idx += 128) {
                        const int w = idx / kNHerm;
                        const int q = idx % kNHerm;
                        const int base_col = w * workers;
                        double s = s_R_work[q][base_col];
                        for (int sub = 1; sub < workers; ++sub) {
                            s += s_R_work[q][base_col + sub];
                        }
                        s_R_work[q][base_col] = s;
                    }
                    __syncthreads();
                } else {
                    n_wave = (kTileAux == 32 && rem >= 2) ? 2 : 1;
                    constexpr int kWorkers = (kTileAux == 32) ? 15 : 15;
                    for (int idx = tid; idx < n_wave * kNHerm; idx += 128) {
                        s_R_work[idx % kNHerm][idx / kNHerm] = 0.0;
                    }
                    __syncthreads();
                    for (int ib_base = 0; ib_base < max_kp; ib_base += kWorkers) {
                        const int total_slots = n_wave * kWorkers;
                        if (tid < total_slots) {
                            const int w = tid / kWorkers;
                            const int ib = ib_base + (tid % kWorkers);
                            const int col = n_wave + tid;
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                                eval_rsh_hermite_r_static_strided_device<Lcd, IsPureUnitCoulomb, kRStride>(
                                    rho, qp, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][col]);
                            } else {
                                LIBAOINT_GPU_UNROLL
                                for (int q = 0; q < kNHerm; ++q) s_R_work[q][col] = 0.0;
                            }
                        }
                        __syncthreads();
                        for (int idx = tid; idx < n_wave * kNHerm; idx += 128) {
                            const int w = idx / kNHerm;
                            const int q = idx % kNHerm;
                            const int c0 = n_wave + w * kWorkers;
                            double s = s_R_work[q][w];
                            for (int sub = 0; sub < kWorkers; ++sub) {
                                s += s_R_work[q][c0 + sub];
                            }
                            s_R_work[q][w] = s;
                        }
                        __syncthreads();
                    }
                }

                for (int idx = tid; idx < n_wave * kNTop; idx += 128) {
                    const int w = idx / kNTop;
                    const int qt = idx % kNTop;
                    s_R_top[qt][act_off + w] = std::fma(
                        top_scale, s_R_work[kNLow + qt][w * col_stride], s_R_top[qt][act_off + w]);
                }

                const int wave_row0 = act_off;
                const int wave_row1 = act_off + n_wave;
                for (int q = 0; q < kNLow; ++q) {
                    const double* e_row = g_e_cd + q * dim_cd;
                    double ev[kCols];
                    LIBAOINT_GPU_UNROLL
                    for (int c = 0; c < kCols; ++c) {
                        const int col_c = tx + c * kNtx;
                        ev[c] = (col_c < dim_cd) ? gpu_ldg(e_row + col_c) : 0.0;
                    }
                    LIBAOINT_GPU_UNROLL
                    for (int r = 0; r < kMaxRows; ++r) {
                        const int row_idx = ty + r * kNty;
                        if (row_idx >= wave_row0 && row_idx < wave_row1) {
                            const double rv = s_R_work[q][(row_idx - wave_row0) * col_stride];
                            LIBAOINT_GPU_UNROLL
                            for (int c = 0; c < kCols; ++c) {
                                acc[r][c] = std::fma(rv, ev[c], acc[r][c]);
                            }
                        }
                    }
                }
                __syncthreads();
                act_off += n_wave;
            }
        }

        // Apply constant sparse top-order `C_top` ONCE after all `ik` primitives!
        LIBAOINT_GPU_UNROLL
        for (int c = 0; c < kCols; ++c) {
            const int col_c = tx + c * kNtx;
            if (col_c < dim_cd) {
                const int p_beg = s_top_cd.row_ptr[col_c];
                const int p_end = s_top_cd.row_ptr[col_c + 1];
                for (int p = p_beg; p < p_end; ++p) {
                    const int qt = static_cast<int>(s_top_cd.q_top[p]);
                    const double cv = s_top_cd.val[p];
                    LIBAOINT_GPU_UNROLL
                    for (int r = 0; r < kMaxRows; ++r) {
                        const int act_i = ty + r * kNty;
                        if (act_i < n_active) {
                            acc[r][c] = std::fma(s_R_top[qt][act_i], cv, acc[r][c]);
                        }
                    }
                }
            }
        }

        const bool swapped = (oc.swapped_obs != 0u);
        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < kMaxRows; ++r) {
            const int act_i = ty + r * kNty;
            if (act_i >= n_active) break;
            const int lp_idx = static_cast<int>(s_active_list[act_i]);
            const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kCols; ++c) {
                const int col_c = tx + c * kNtx;
                if (col_c >= dim_cd) break;
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, 1, dim_hi, dim_lo,
                    r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                    n2, n3, col_c, prescale * acc[r][c], d_out);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Streaming-`E_cd` High-Occupancy General `(P | C D)` MD Kernel
// (`1 <= lp <= 4, 3 <= L <= 10`, consuming cached `obs_e_tilde` via `gpu_ldg`):
//   - Eliminates `s_E_cd[4116]` (32.9 KB) from shared memory!
//   - `MaxNHermL`: `84` (`L<=6`, `RStride=33` -> 32 parallel R lanes, 3 blocks/SM),
//     `165` (`L<=8`, `RStride=17` -> 16 parallel R lanes, 3 blocks/SM),
//     `286` (`L<=10`, `RStride=17` -> 16 parallel R lanes, 2 blocks/SM, e.g. `(f|ff)`!).
// ---------------------------------------------------------------------------
template <bool IsPureUnitCoulomb, int MaxNHermL, int RStride, int Ntx, int ColsPerThread, int MaxRows>
__global__ __launch_bounds__(128, (MaxNHermL <= 84) ? 3 : 2)
void df_3c_d0_hermite_stream_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    int tile_p,
    bool aux_on_bra,
    int lp,
    GpuAxisMode mode_p,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int Nty = 128 / Ntx;
    constexpr int MaxAcc = MaxRows * ColsPerThread;
    constexpr int kRCols = RStride - 1;  // 32 or 16 usable columns

    __shared__ double s_R_work[MaxNHermL][RStride];
    __shared__ double s_W[36 * 16];
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ GpuMedPairTopCsr s_top_cd;
    __shared__ std::uint8_t s_tuv_cd[165][3];
    __shared__ double s_ib_half_inv[16];
    __shared__ std::uint8_t s_active_list[32];
    __shared__ int s_n_active;

    const int obs_idx = static_cast<int>(blockIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const std::int64_t pair_e_base = obs_e_offsets[oc.obs_pair_idx];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (Ntx - 1);
    const int ty = tid / Ntx;
    const int l_cd = l_hi + l_lo;
    const int L = lp + l_cd;
    const int nherm_cd = gpu_num_hermite(l_cd);
    const int nherm_low_cd = gpu_num_hermite(l_cd - 1);
    const int n_top_cd = nherm_cd - nherm_low_cd;
    const int nherm_L = gpu_num_hermite(L);

    load_pair_top_csr_block_device(
        tables, l_hi, mode_hi, l_lo, mode_lo, 1.0, tid, 128, s_top_cd);
    load_aux_sparse_ehat_block_device(
        tables, lp, mode_p, /*apply_parity_sign=*/true, tid, 128, s_ehat_p);
    load_hermite_tuv_block_device(tables, nherm_cd, tid, 128, s_tuv_cd);
    __syncthreads();

    const int dim_p = s_ehat_p.dim_out;
    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int e_cd_size = nherm_cd * dim_cd;
    const int max_wave_by_w = 36 / dim_p;
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    auto eval_stream_r = [&](double rho, const double qp[3], double base_pref, double* dst) {
        if constexpr (MaxNHermL <= 84) {
            eval_rsh_hermite_r6_fast_strided_device<IsPureUnitCoulomb, RStride>(
                L, rho, qp, base_pref, rsh, tables, dst);
        } else {
            eval_rsh_hermite_r8_static_all_strided_device<IsPureUnitCoulomb, RStride>(
                L, rho, qp, base_pref, rsh, tables, dst);
        }
    };

    const int step_y = static_cast<int>(gridDim.y) * tile_p;
    for (int p_tile_base = static_cast<int>(blockIdx.y) * tile_p;
         p_tile_base < num_aux;
         p_tile_base += step_y) {
        const int p_count =
            (p_tile_base + tile_p <= num_aux) ? tile_p : (num_aux - p_tile_base);

        if (tid == 0) {
            int na = 0;
            for (int lp_idx = 0; lp_idx < p_count; ++lp_idx) {
                const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (aux_shells[ac.aux_sh].nprim_pairs <= 0) continue;
                s_active_list[na++] = static_cast<std::uint8_t>(lp_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        const int total_rows = n_active * dim_p;
        double acc[MaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < MaxAcc; ++k) acc[k] = 0.0;

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuMdPrimPair kp = k_pp[ik];
            const double top_scale = kp.pref * gpu_int_pow_small(kp.half_inv, l_cd);
            const double* g_e_cd =
                obs_e_tilde + pair_e_base + static_cast<std::int64_t>(ik) * e_cd_size;

            int act_off = 0;
            while (act_off < n_active) {
                const int rem = n_active - act_off;

                if (s_ehat_p.pure_top_only != 0) {
                    int max_kp = 1;
                    for (int w = 0; w < rem; ++w) {
                        const int np_sh =
                            aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                                .nprim_pairs;
                        if (np_sh > max_kp) max_kp = np_sh;
                    }

                    int n_r_wave = 1;
                    int col_stride = 1;
                    if (max_kp == 1) {
                        n_r_wave = (rem < kRCols) ? rem : kRCols;
                        if (tid < n_r_wave) {
                            const int lp_idx = static_cast<int>(s_active_list[act_off + tid]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                rsqrt_s;
                            eval_stream_r(rho, qp, base_pref, &s_R_work[0][tid]);
                        }
                        __syncthreads();
                    } else if (max_kp <= (kRCols / 2)) {
                        const int workers = max_kp;
                        n_r_wave = kRCols / workers;
                        if (rem < n_r_wave) n_r_wave = rem;
                        col_stride = workers;
                        const int total_slots = n_r_wave * workers;
                        if (tid < total_slots) {
                            const int w = tid / workers;
                            const int ib = tid % workers;
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref =
                                    (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                    rsqrt_s;
                                eval_stream_r(rho, qp, base_pref, &s_R_work[0][tid]);
                            } else {
                                for (int h = 0; h < nherm_L; ++h) s_R_work[h][tid] = 0.0;
                            }
                        }
                        __syncthreads();

                        for (int idx = tid; idx < n_r_wave * nherm_L; idx += 128) {
                            const int w = idx / nherm_L;
                            const int h = idx % nherm_L;
                            const int base_col = w * workers;
                            double sum_r = s_R_work[h][base_col];
                            for (int sub = 1; sub < workers; ++sub) {
                                sum_r += s_R_work[h][base_col + sub];
                            }
                            s_R_work[h][base_col] = sum_r;
                        }
                        __syncthreads();
                    } else {
                        n_r_wave = 1;
                        constexpr int kWorkers = kRCols - 1;
                        for (int h = tid; h < nherm_L; h += 128) s_R_work[h][0] = 0.0;
                        __syncthreads();
                        const int lp_idx = static_cast<int>(s_active_list[act_off]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        for (int ib_base = 0; ib_base < sp.nprim_pairs; ib_base += kWorkers) {
                            const int cnt = (ib_base + kWorkers <= sp.nprim_pairs)
                                ? kWorkers
                                : (sp.nprim_pairs - ib_base);
                            if (tid < cnt) {
                                const GpuMdPrimPair bp =
                                    aux_prim_pairs[sp.prim_pair_offset + ib_base + tid];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref =
                                    (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                    rsqrt_s;
                                eval_stream_r(rho, qp, base_pref, &s_R_work[0][1 + tid]);
                            }
                            __syncthreads();
                            for (int h = tid; h < nherm_L; h += 128) {
                                double s = s_R_work[h][0];
                                for (int sub = 0; sub < cnt; ++sub) {
                                    s += s_R_work[h][1 + sub];
                                }
                                s_R_work[h][0] = s;
                            }
                            __syncthreads();
                        }
                    }

                    for (int sub_w0 = 0; sub_w0 < n_r_wave; sub_w0 += max_wave_by_w) {
                        const int sub_cnt = (sub_w0 + max_wave_by_w <= n_r_wave)
                            ? max_wave_by_w
                            : (n_r_wave - sub_w0);
                        const int wave_aos = sub_cnt * dim_p;
                        const int wave_row0 = (act_off + sub_w0) * dim_p;
                        const int wave_row1 = wave_row0 + wave_aos;
                        const int r_beg =
                            (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                        int r_end =
                            (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                        if (r_end > MaxRows) r_end = MaxRows;

                        for (int q0 = 0; q0 < nherm_low_cd; q0 += 16) {
                            const int q_cnt =
                                (q0 + 16 <= nherm_low_cd) ? 16 : (nherm_low_cd - q0);
                            const int total_w = wave_aos * q_cnt;
                            for (int idx = tid; idx < total_w; idx += 128) {
                                const int ao_w = idx / q_cnt;
                                const int dq = idx % q_cnt;
                                const int w = ao_w / dim_p;
                                const int a_p = ao_w % dim_p;
                                const int q = q0 + dq;
                                const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                const int r_col = (sub_w0 + w) * col_stride;

                                double w_val = 0.0;
                                const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                    const int h_pq = gpu_hermite_index(
                                        static_cast<int>(s_ehat_p.t1[e]) + t2,
                                        static_cast<int>(s_ehat_p.u1[e]) + u2,
                                        static_cast<int>(s_ehat_p.v1[e]) + v2);
                                    w_val = std::fma(
                                        s_ehat_p.val[e], s_R_work[h_pq][r_col], w_val);
                                }
                                s_W[ao_w * 16 + dq] = w_val;
                            }
                            __syncthreads();

                            if (r_beg < r_end) {
                                for (int dq = 0; dq < q_cnt; ++dq) {
                                    const double* e_row = g_e_cd + (q0 + dq) * dim_cd;
                                    double ev[ColsPerThread];
                                    LIBAOINT_GPU_UNROLL
                                    for (int c = 0; c < ColsPerThread; ++c) {
                                        const int col_c = tx + c * Ntx;
                                        ev[c] = (col_c < dim_cd) ? gpu_ldg(e_row + col_c) : 0.0;
                                    }
                                    LIBAOINT_GPU_UNROLL
                                    for (int r = 0; r < MaxRows; ++r) {
                                        if (r >= r_beg && r < r_end) {
                                            const int w_row_idx = (ty + r * Nty) - wave_row0;
                                            const double wv = s_W[w_row_idx * 16 + dq];
                                            LIBAOINT_GPU_UNROLL
                                            for (int c = 0; c < ColsPerThread; ++c) {
                                                acc[r * ColsPerThread + c] =
                                                    std::fma(wv, ev[c], acc[r * ColsPerThread + c]);
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        // Top-order (`q = nherm_low_cd + qt`) via sparse shared `s_top_cd` (0 global loads!)
                        for (int qt0 = 0; qt0 < n_top_cd; qt0 += 16) {
                            const int q_cnt =
                                (qt0 + 16 <= n_top_cd) ? 16 : (n_top_cd - qt0);
                            const int total_w = wave_aos * q_cnt;
                            for (int idx = tid; idx < total_w; idx += 128) {
                                const int ao_w = idx / q_cnt;
                                const int dq = idx % q_cnt;
                                const int w = ao_w / dim_p;
                                const int a_p = ao_w % dim_p;
                                const int q = nherm_low_cd + qt0 + dq;
                                const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                const int r_col = (sub_w0 + w) * col_stride;

                                double w_val = 0.0;
                                const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                    const int h_pq = gpu_hermite_index(
                                        static_cast<int>(s_ehat_p.t1[e]) + t2,
                                        static_cast<int>(s_ehat_p.u1[e]) + u2,
                                        static_cast<int>(s_ehat_p.v1[e]) + v2);
                                    w_val = std::fma(
                                        s_ehat_p.val[e], s_R_work[h_pq][r_col], w_val);
                                }
                                s_W[ao_w * 16 + dq] = top_scale * w_val;
                            }
                            __syncthreads();

                            if (r_beg < r_end) {
                                LIBAOINT_GPU_UNROLL
                                for (int c = 0; c < ColsPerThread; ++c) {
                                    const int col_c = tx + c * Ntx;
                                    if (col_c < dim_cd) {
                                        const int p_beg = s_top_cd.row_ptr[col_c];
                                        const int p_end = s_top_cd.row_ptr[col_c + 1];
                                        for (int p = p_beg; p < p_end; ++p) {
                                            const int dq = static_cast<int>(s_top_cd.q_top[p]) - qt0;
                                            if (static_cast<unsigned int>(dq) <
                                                static_cast<unsigned int>(q_cnt)) {
                                                const double cv = s_top_cd.val[p];
                                                LIBAOINT_GPU_UNROLL
                                                for (int r = 0; r < MaxRows; ++r) {
                                                    if (r >= r_beg && r < r_end) {
                                                        const int w_row_idx = (ty + r * Nty) - wave_row0;
                                                        acc[r * ColsPerThread + c] = std::fma(
                                                            s_W[w_row_idx * 16 + dq], cv,
                                                            acc[r * ColsPerThread + c]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                    act_off += n_r_wave;
                } else {
                    int n_wave = rem < 16 ? rem : 16;
                    if (max_wave_by_w < n_wave) n_wave = max_wave_by_w;
                    if (kRCols < n_wave) n_wave = kRCols;
                    const int wave_aos = n_wave * dim_p;
                    const int wave_row0 = act_off * dim_p;
                    const int wave_row1 = wave_row0 + wave_aos;
                    const int r_beg =
                        (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                    int r_end =
                        (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                    if (r_end > MaxRows) r_end = MaxRows;

                    int max_kp_wave = 1;
                    for (int w = 0; w < n_wave; ++w) {
                        const int np_sh =
                            aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                                .nprim_pairs;
                        if (np_sh > max_kp_wave) max_kp_wave = np_sh;
                    }

                    for (int ib = 0; ib < max_kp_wave; ++ib) {
                        if (tid < n_wave) {
                            const int lp_idx = static_cast<int>(s_active_list[act_off + tid]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuMdPrimPair bp =
                                    aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                                eval_stream_r(rho, qp, base_pref, &s_R_work[0][tid]);
                                s_ib_half_inv[tid] = bp.half_inv;
                            } else {
                                s_ib_half_inv[tid] = -1.0;
                            }
                        }
                        __syncthreads();

                        for (int q0 = 0; q0 < nherm_low_cd; q0 += 16) {
                            const int q_cnt =
                                (q0 + 16 <= nherm_low_cd) ? 16 : (nherm_low_cd - q0);
                            const int total_w = wave_aos * q_cnt;
                            for (int idx = tid; idx < total_w; idx += 128) {
                                const int ao_w = idx / q_cnt;
                                const int dq = idx % q_cnt;
                                const int w = ao_w / dim_p;
                                const int a_p = ao_w % dim_p;
                                const double hinv = s_ib_half_inv[w];
                                double w_val = 0.0;
                                if (hinv >= 0.0) {
                                    const int q = q0 + dq;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                    for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        const double sc =
                                            s_ehat_p.val[e] *
                                            gpu_int_pow_small(
                                                hinv, static_cast<int>(s_ehat_p.sigma_pow[e]));
                                        w_val = std::fma(sc, s_R_work[h_pq][w], w_val);
                                    }
                                }
                                s_W[ao_w * 16 + dq] = w_val;
                            }
                            __syncthreads();

                            if (r_beg < r_end) {
                                for (int dq = 0; dq < q_cnt; ++dq) {
                                    const double* e_row = g_e_cd + (q0 + dq) * dim_cd;
                                    double ev[ColsPerThread];
                                    LIBAOINT_GPU_UNROLL
                                    for (int c = 0; c < ColsPerThread; ++c) {
                                        const int col_c = tx + c * Ntx;
                                        ev[c] = (col_c < dim_cd) ? gpu_ldg(e_row + col_c) : 0.0;
                                    }
                                    LIBAOINT_GPU_UNROLL
                                    for (int r = 0; r < MaxRows; ++r) {
                                        if (r >= r_beg && r < r_end) {
                                            const int w_row_idx = (ty + r * Nty) - wave_row0;
                                            const double wv = s_W[w_row_idx * 16 + dq];
                                            LIBAOINT_GPU_UNROLL
                                            for (int c = 0; c < ColsPerThread; ++c) {
                                                acc[r * ColsPerThread + c] =
                                                    std::fma(wv, ev[c], acc[r * ColsPerThread + c]);
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }

                        for (int qt0 = 0; qt0 < n_top_cd; qt0 += 16) {
                            const int q_cnt =
                                (qt0 + 16 <= n_top_cd) ? 16 : (n_top_cd - qt0);
                            const int total_w = wave_aos * q_cnt;
                            for (int idx = tid; idx < total_w; idx += 128) {
                                const int ao_w = idx / q_cnt;
                                const int dq = idx % q_cnt;
                                const int w = ao_w / dim_p;
                                const int a_p = ao_w % dim_p;
                                const double hinv = s_ib_half_inv[w];
                                double w_val = 0.0;
                                if (hinv >= 0.0) {
                                    const int q = nherm_low_cd + qt0 + dq;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                    for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        const double sc =
                                            s_ehat_p.val[e] *
                                            gpu_int_pow_small(
                                                hinv, static_cast<int>(s_ehat_p.sigma_pow[e]));
                                        w_val = std::fma(sc, s_R_work[h_pq][w], w_val);
                                    }
                                }
                                s_W[ao_w * 16 + dq] = top_scale * w_val;
                            }
                            __syncthreads();

                            if (r_beg < r_end) {
                                LIBAOINT_GPU_UNROLL
                                for (int c = 0; c < ColsPerThread; ++c) {
                                    const int col_c = tx + c * Ntx;
                                    if (col_c < dim_cd) {
                                        const int p_beg = s_top_cd.row_ptr[col_c];
                                        const int p_end = s_top_cd.row_ptr[col_c + 1];
                                        for (int p = p_beg; p < p_end; ++p) {
                                            const int dq = static_cast<int>(s_top_cd.q_top[p]) - qt0;
                                            if (static_cast<unsigned int>(dq) <
                                                static_cast<unsigned int>(q_cnt)) {
                                                const double cv = s_top_cd.val[p];
                                                LIBAOINT_GPU_UNROLL
                                                for (int r = 0; r < MaxRows; ++r) {
                                                    if (r >= r_beg && r < r_end) {
                                                        const int w_row_idx = (ty + r * Nty) - wave_row0;
                                                        acc[r * ColsPerThread + c] = std::fma(
                                                            s_W[w_row_idx * 16 + dq], cv,
                                                            acc[r * ColsPerThread + c]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                    act_off += n_wave;
                }
            }
        }

        const bool swapped = (oc.swapped_obs != 0u);
        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < MaxRows; ++r) {
            const int row = ty + r * Nty;
            if (row >= total_rows) break;
            const int act_i = row / dim_p;
            const int a_p = row % dim_p;
            const int lp_idx = static_cast<int>(s_active_list[act_i]);
            const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < ColsPerThread; ++c) {
                const int col_c = tx + c * Ntx;
                if (col_c >= dim_cd) break;
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                    n2, n3, a_p * dim_cd + col_c,
                    prescale * acc[r * ColsPerThread + c], d_out);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` 2-Pass Separated + Top-Order Compressed Batched-DGEMM Pipeline
// (`1 <= lp <= 4, 3 <= l_cd <= 8, 6 <= L <= 10`, e.g. `(f|ff)`, `(d|ff)`, `(g|dd)`, large `(d|dd)`):
//   - Pass 1A (`df_3c_d0_gemm_pass1_w_kernel`): builds lower-order `W_low[cur_obs, M, n_low_cd]`
//     for primitive `ik` and accumulates `sigma_cd(ik) * W_top` into `W_top_acc[cur_obs, M, n_top_cd]`
//     with 0 B `s_E_cd` in shared memory (16-32 parallel `R` lanes!).
//   - Pass 2A (`launch_gpu_dgemm_indexed_e_tilde_batched`): shape-adaptive / `sm_80+` DMMA
//     Batched DGEMM over `K = n_low_cd` (`33%..50%` smaller than `nherm(l_cd)`!), reading
//     lower-order `obs_e_tilde` in-place with zero extra VRAM.
//   - Pass 2B (`df_3c_d0_gemm_pass2b_top_scatter_kernel`): adds constant sparse `C_top`
//     ONCE per chunk and scatters to `d_out`.
// ---------------------------------------------------------------------------
template <bool IsPureUnitCoulomb, int MaxNHermL, int RStride>
__global__ __launch_bounds__(128, (MaxNHermL <= 165) ? 3 : 2)
void df_3c_d0_gemm_pass1_w_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_chunk,
    int cur_obs,
    int ik,
    int lp,
    GpuAxisMode mode_p,
    int l_cd,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ d_W_low,
    double* __restrict__ d_W_top)
{
    constexpr int kTileAux = 16;
    constexpr bool kUseWarpR = (MaxNHermL > 165);
    constexpr int kRCols = RStride - 1;
    constexpr int kRBufSize = kUseWarpR ? (kRCols * MaxNHermL) : (MaxNHermL * RStride);

    __shared__ double s_R_buf[kRBufSize];
    __shared__ double s_G_warp[4][16];
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ std::uint8_t s_tuv_cd[165][3];
    __shared__ double s_ib_half_inv[16];
    __shared__ std::uint8_t s_active_list[16];
    __shared__ std::uint8_t s_is_active[16];
    __shared__ int s_n_active;

    auto r_at = [&](int h, int col) -> double& {
        if constexpr (kUseWarpR) {
            return s_R_buf[col * MaxNHermL + h];
        } else {
            return s_R_buf[h * RStride + col];
        }
    };

    const int obs_local = static_cast<int>(blockIdx.x);
    if (obs_local >= cur_obs) return;

    const Df3cObsPairCandD0 oc = obs_chunk[obs_local];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (ik >= kp_entry.nprim_pairs) {
        if (ik == 0) {
            const int dim_p0 = gpu_axis_output_dim(lp, mode_p);
            const int n_top0 = gpu_ncart(l_cd);
            const std::size_t M0 =
                static_cast<std::size_t>(num_aux) * static_cast<std::size_t>(dim_p0);
            double* w_top_b =
                d_W_top + static_cast<std::size_t>(obs_local) * M0 * static_cast<std::size_t>(n_top0);
            const int tid0 = static_cast<int>(threadIdx.x);
            const int step_y0 = static_cast<int>(gridDim.y) * kTileAux;
            for (int p_base = static_cast<int>(blockIdx.y) * kTileAux;
                 p_base < num_aux;
                 p_base += step_y0) {
                const int p_cnt =
                    (p_base + kTileAux <= num_aux) ? kTileAux : (num_aux - p_base);
                const std::size_t off =
                    static_cast<std::size_t>(p_base) * static_cast<std::size_t>(dim_p0 * n_top0);
                const int n_elem = p_cnt * dim_p0 * n_top0;
                for (int idx = tid0; idx < n_elem; idx += 128) {
                    w_top_b[off + static_cast<std::size_t>(idx)] = 0.0;
                }
            }
        }
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int L = lp + l_cd;
    const int nherm_cd = gpu_num_hermite(l_cd);
    const int n_low_cd = gpu_num_hermite(l_cd - 1);
    const int n_top_cd = nherm_cd - n_low_cd;
    const int nherm_L = gpu_num_hermite(L);

    load_aux_sparse_ehat_block_device(
        tables, lp, mode_p, /*apply_parity_sign=*/true, tid, 128, s_ehat_p);
    load_hermite_tuv_block_device(tables, nherm_cd, tid, 128, s_tuv_cd);
    __syncthreads();

    const int dim_p = s_ehat_p.dim_out;
    const std::size_t M =
        static_cast<std::size_t>(num_aux) * static_cast<std::size_t>(dim_p);
    double* w_low_b =
        d_W_low + static_cast<std::size_t>(obs_local) * M * static_cast<std::size_t>(n_low_cd);
    double* w_top_b =
        d_W_top + static_cast<std::size_t>(obs_local) * M * static_cast<std::size_t>(n_top_cd);

    const GpuMdPrimPair kp = obs_prim_pairs[kp_entry.prim_pair_offset + ik];
    const double top_scale = kp.pref * gpu_int_pow_small(kp.half_inv, l_cd);
    const int step_y = static_cast<int>(gridDim.y) * kTileAux;

    for (int p_tile_base = static_cast<int>(blockIdx.y) * kTileAux;
         p_tile_base < num_aux;
         p_tile_base += step_y) {
        const int p_count =
            (p_tile_base + kTileAux <= num_aux) ? kTileAux : (num_aux - p_tile_base);

        if (tid == 0) {
            int na = 0;
            for (int lp_idx = 0; lp_idx < p_count; ++lp_idx) {
                const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
                const bool ok =
                    pass_d0_pair_screen_device(
                        scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh) &&
                    (aux_shells[ac.aux_sh].nprim_pairs > 0);
                s_is_active[lp_idx] = ok ? 1u : 0u;
                if (ok) s_active_list[na++] = static_cast<std::uint8_t>(lp_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;

        if (n_active < p_count) {
            for (int lp_idx = 0; lp_idx < p_count; ++lp_idx) {
                if (s_is_active[lp_idx] != 0u) continue;
                const std::size_t row0 =
                    static_cast<std::size_t>(p_tile_base + lp_idx) * static_cast<std::size_t>(dim_p);
                for (int idx = tid; idx < dim_p * n_low_cd; idx += 128) {
                    w_low_b[row0 * static_cast<std::size_t>(n_low_cd) + static_cast<std::size_t>(idx)] = 0.0;
                }
                if (ik == 0) {
                    for (int idx = tid; idx < dim_p * n_top_cd; idx += 128) {
                        w_top_b[row0 * static_cast<std::size_t>(n_top_cd) + static_cast<std::size_t>(idx)] = 0.0;
                    }
                }
            }
        }
        if (n_active == 0) {
            __syncthreads();
            continue;
        }

        int act_off = 0;
        while (act_off < n_active) {
            const int rem = n_active - act_off;
            if (s_ehat_p.pure_top_only != 0) {
                int max_kp = 1;
                for (int w = 0; w < rem; ++w) {
                    const int np_sh =
                        aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                            .nprim_pairs;
                    if (np_sh > max_kp) max_kp = np_sh;
                }

                int n_r_wave = 1;
                int col_stride = 1;
                if (max_kp == 1) {
                    n_r_wave = (rem < kRCols) ? rem : kRCols;
                    if constexpr (kUseWarpR) {
                        for (int job = warp_id; job < n_r_wave; job += 4) {
                            const int lp_idx = static_cast<int>(s_active_list[act_off + job]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) * rsqrt_s;
                            eval_rsh_hermite_r12_warp_device(
                                L, rho, qp, base_pref, rsh, tables,
                                s_R_buf + job * MaxNHermL, s_G_warp[warp_id]);
                        }
                    } else if (tid < n_r_wave) {
                        const int lp_idx = static_cast<int>(s_active_list[act_off + tid]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset];
                        const double qp[3] = {
                            kp.center[0] - bp.center[0],
                            kp.center[1] - bp.center[1],
                            kp.center[2] - bp.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (bp.zeta * kp.zeta) * inv_s;
                        const double base_pref =
                            (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) * rsqrt_s;
                        eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, RStride>(
                            L, rho, qp, base_pref, rsh, tables, s_R_buf + tid);
                    }
                    __syncthreads();
                } else if (max_kp <= (kRCols / 2)) {
                    const int workers = max_kp;
                    n_r_wave = kRCols / workers;
                    if (rem < n_r_wave) n_r_wave = rem;
                    col_stride = workers;
                    const int total_slots = n_r_wave * workers;
                    if constexpr (kUseWarpR) {
                        for (int job = warp_id; job < total_slots; job += 4) {
                            const int w = job / workers;
                            const int ib = job % workers;
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref =
                                    (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                    rsqrt_s;
                                eval_rsh_hermite_r12_warp_device(
                                    L, rho, qp, base_pref, rsh, tables,
                                    s_R_buf + job * MaxNHermL, s_G_warp[warp_id]);
                            } else {
                                for (int h = lane; h < nherm_L; h += 32) {
                                    s_R_buf[job * MaxNHermL + h] = 0.0;
                                }
                                __syncwarp(0xffffffffu);
                            }
                        }
                    } else if (tid < total_slots) {
                        const int w = tid / workers;
                        const int ib = tid % workers;
                        const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        if (ib < sp.nprim_pairs) {
                            const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                rsqrt_s;
                            eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, RStride>(
                                L, rho, qp, base_pref, rsh, tables, s_R_buf + tid);
                        } else {
                            for (int h = 0; h < nherm_L; ++h) r_at(h, tid) = 0.0;
                        }
                    }
                    __syncthreads();

                    for (int idx = tid; idx < n_r_wave * nherm_L; idx += 128) {
                        const int w = idx / nherm_L;
                        const int h = idx % nherm_L;
                        const int base_col = w * workers;
                        double sum_r = r_at(h, base_col);
                        for (int sub = 1; sub < workers; ++sub) {
                            sum_r += r_at(h, base_col + sub);
                        }
                        r_at(h, base_col) = sum_r;
                    }
                    __syncthreads();
                } else {
                    n_r_wave = 1;
                    constexpr int kWorkers = kRCols - 1;
                    for (int h = tid; h < nherm_L; h += 128) r_at(h, 0) = 0.0;
                    __syncthreads();
                    const int lp_idx = static_cast<int>(s_active_list[act_off]);
                    const GpuAuxShellEntry sp =
                        aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                    for (int ib_base = 0; ib_base < sp.nprim_pairs; ib_base += kWorkers) {
                        const int cnt = (ib_base + kWorkers <= sp.nprim_pairs)
                            ? kWorkers
                            : (sp.nprim_pairs - ib_base);
                        if constexpr (kUseWarpR) {
                            for (int job = warp_id; job < cnt; job += 4) {
                                const GpuMdPrimPair bp =
                                    aux_prim_pairs[sp.prim_pair_offset + ib_base + job];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref =
                                    (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                    rsqrt_s;
                                eval_rsh_hermite_r12_warp_device(
                                    L, rho, qp, base_pref, rsh, tables,
                                    s_R_buf + (1 + job) * MaxNHermL, s_G_warp[warp_id]);
                            }
                        } else if (tid < cnt) {
                            const GpuMdPrimPair bp =
                                aux_prim_pairs[sp.prim_pair_offset + ib_base + tid];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp)) *
                                rsqrt_s;
                            eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, RStride>(
                                L, rho, qp, base_pref, rsh, tables, s_R_buf + (1 + tid));
                        }
                        __syncthreads();
                        for (int h = tid; h < nherm_L; h += 128) {
                            double s = r_at(h, 0);
                            for (int sub = 0; sub < cnt; ++sub) {
                                s += r_at(h, 1 + sub);
                            }
                            r_at(h, 0) = s;
                        }
                        __syncthreads();
                    }
                }

                const int wave_aos = n_r_wave * dim_p;
                const int total_w = wave_aos * nherm_cd;
                for (int idx = tid; idx < total_w; idx += 128) {
                    const int ao_w = idx / nherm_cd;
                    const int q = idx % nherm_cd;
                    const int w = ao_w / dim_p;
                    const int a_p = ao_w % dim_p;
                    const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                    const std::size_t row =
                        static_cast<std::size_t>(p_tile_base + lp_idx) * static_cast<std::size_t>(dim_p) +
                        static_cast<std::size_t>(a_p);
                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                    const int r_col = w * col_stride;

                    double w_val = 0.0;
                    const int e_end = s_ehat_p.row_ptr[a_p + 1];
                    for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                        const int h_pq = gpu_hermite_index(
                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                        w_val = std::fma(s_ehat_p.val[e], r_at(h_pq, r_col), w_val);
                    }
                    if (q < n_low_cd) {
                        w_low_b[row * static_cast<std::size_t>(n_low_cd) + static_cast<std::size_t>(q)] =
                            w_val;
                    } else {
                        const std::size_t qt = static_cast<std::size_t>(q - n_low_cd);
                        double* dst = w_top_b + row * static_cast<std::size_t>(n_top_cd) + qt;
                        *dst = (ik == 0) ? (top_scale * w_val) : std::fma(top_scale, w_val, *dst);
                    }
                }
                __syncthreads();
                act_off += n_r_wave;
            } else {
                const int n_wave = (rem < kRCols) ? ((rem < 16) ? rem : 16) : kRCols;
                int max_kp_wave = 1;
                for (int w = 0; w < n_wave; ++w) {
                    const int np_sh =
                        aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                            .nprim_pairs;
                    if (np_sh > max_kp_wave) max_kp_wave = np_sh;
                }

                const int wave_aos = n_wave * dim_p;
                const int total_w = wave_aos * nherm_cd;
                for (int ib = 0; ib < max_kp_wave; ++ib) {
                    if constexpr (kUseWarpR) {
                        for (int w = warp_id; w < n_wave; w += 4) {
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double qp[3] = {
                                    kp.center[0] - bp.center[0],
                                    kp.center[1] - bp.center[1],
                                    kp.center[2] - bp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                                eval_rsh_hermite_r12_warp_device(
                                    L, rho, qp, base_pref, rsh, tables,
                                    s_R_buf + w * MaxNHermL, s_G_warp[warp_id]);
                                if (lane == 0) s_ib_half_inv[w] = bp.half_inv;
                            } else if (lane == 0) {
                                s_ib_half_inv[w] = -1.0;
                            }
                        }
                    } else if (tid < n_wave) {
                        const int lp_idx = static_cast<int>(s_active_list[act_off + tid]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        if (ib < sp.nprim_pairs) {
                            const GpuMdPrimPair bp = aux_prim_pairs[sp.prim_pair_offset + ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                            eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, RStride>(
                                L, rho, qp, base_pref, rsh, tables, s_R_buf + tid);
                            s_ib_half_inv[tid] = bp.half_inv;
                        } else {
                            s_ib_half_inv[tid] = -1.0;
                        }
                    }
                    __syncthreads();

                    for (int idx = tid; idx < total_w; idx += 128) {
                        const int ao_w = idx / nherm_cd;
                        const int q = idx % nherm_cd;
                        const int w = ao_w / dim_p;
                        const int a_p = ao_w % dim_p;
                        const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                        const std::size_t row =
                            static_cast<std::size_t>(p_tile_base + lp_idx) * static_cast<std::size_t>(dim_p) +
                            static_cast<std::size_t>(a_p);
                        const double hinv = s_ib_half_inv[w];
                        double w_val = 0.0;
                        if (hinv >= 0.0) {
                            const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                            const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                            const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                            const int e_end = s_ehat_p.row_ptr[a_p + 1];
                            for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                const int h_pq = gpu_hermite_index(
                                    static_cast<int>(s_ehat_p.t1[e]) + t2,
                                    static_cast<int>(s_ehat_p.u1[e]) + u2,
                                    static_cast<int>(s_ehat_p.v1[e]) + v2);
                                const double sc =
                                    s_ehat_p.val[e] *
                                    gpu_int_pow_small(hinv, static_cast<int>(s_ehat_p.sigma_pow[e]));
                                w_val = std::fma(sc, r_at(h_pq, w), w_val);
                            }
                        }
                        if (q < n_low_cd) {
                            double* dst =
                                w_low_b + row * static_cast<std::size_t>(n_low_cd) + static_cast<std::size_t>(q);
                            *dst = (ib == 0) ? w_val : (*dst + w_val);
                        } else {
                            const std::size_t qt = static_cast<std::size_t>(q - n_low_cd);
                            double* dst = w_top_b + row * static_cast<std::size_t>(n_top_cd) + qt;
                            *dst = (ik == 0 && ib == 0)
                                ? (top_scale * w_val)
                                : std::fma(top_scale, w_val, *dst);
                        }
                    }
                    __syncthreads();
                }
                act_off += n_wave;
            }
        }
    }
}

__global__ __launch_bounds__(128, 4)
void df_3c_d0_gemm_pass2b_top_scatter_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    int dim_p,
    const Df3cObsPairCandD0* __restrict__ obs_chunk,
    int cur_obs,
    bool aux_on_bra,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ d_W_top,
    const double* __restrict__ d_TileOut,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int kTileAux = 16;

    __shared__ GpuPairTopCsr s_top_cd;

    const int obs_local = static_cast<int>(blockIdx.x);
    if (obs_local >= cur_obs) return;

    const Df3cObsPairCandD0 oc = obs_chunk[obs_local];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    load_pair_top_csr_block_device(
        tables, l_hi, mode_hi, l_lo, mode_lo, prescale, tid, 128, s_top_cd);
    __syncthreads();

    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int n_top_cd = s_top_cd.n_top;
    const std::size_t M =
        static_cast<std::size_t>(num_aux) * static_cast<std::size_t>(dim_p);
    const double* w_top_b =
        d_W_top + static_cast<std::size_t>(obs_local) * M * static_cast<std::size_t>(n_top_cd);
    const double* tile_b =
        d_TileOut + static_cast<std::size_t>(obs_local) * M * static_cast<std::size_t>(dim_cd);
    const bool swapped = (oc.swapped_obs != 0u);
    const int step_y = static_cast<int>(gridDim.y) * kTileAux;

    for (int p_tile_base = static_cast<int>(blockIdx.y) * kTileAux;
         p_tile_base < num_aux;
         p_tile_base += step_y) {
        const int p_end_aux =
            (p_tile_base + kTileAux <= num_aux) ? (p_tile_base + kTileAux) : num_aux;
        for (int aux_idx = p_tile_base; aux_idx < p_end_aux; ++aux_idx) {
            const Df3cAuxCandD0 ac = aux_cands[aux_idx];
            if (!pass_d0_pair_screen_device(
                    scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
                continue;
            }
            if (aux_shells[ac.aux_sh].nprim_pairs <= 0) continue;

            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            const int total_elem = dim_p * dim_cd;
            const std::size_t row0 =
                static_cast<std::size_t>(aux_idx) * static_cast<std::size_t>(dim_p);

            for (int elem = tid; elem < total_elem; elem += 128) {
                const int a_p = elem / dim_cd;
                const int cd = elem % dim_cd;
                const std::size_t row = row0 + static_cast<std::size_t>(a_p);
                double val = tile_b[row * static_cast<std::size_t>(dim_cd) + static_cast<std::size_t>(cd)];
                const double* wt_row = w_top_b + row * static_cast<std::size_t>(n_top_cd);
                const int p_beg = s_top_cd.row_ptr[cd];
                const int p_end = s_top_cd.row_ptr[cd + 1];
                for (int p = p_beg; p < p_end; ++p) {
                    val = std::fma(wt_row[s_top_cd.q_top[p]], s_top_cd.val[p], val);
                }
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                    n2, n3, elem, val, d_out);
            }
        }
    }
}

void eval_df3c_d0_batched_gemm_2pass(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    int dim_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int ob_max_nprim,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    int dim_cd,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst)
{
    const int l_cd = l_hi + l_lo;
    const int L = lp + l_cd;
    const int n_low_cd = gpu_num_hermite(l_cd - 1);
    const int n_top_cd = gpu_ncart(l_cd);
    const int n_full_cd = n_low_cd + n_top_cd;
    const std::size_t M =
        static_cast<std::size_t>(ab_count) * static_cast<std::size_t>(dim_p);
    const std::size_t per_obs_doubles =
        M * static_cast<std::size_t>(n_low_cd + n_top_cd + dim_cd);
    const int chunk_cap = static_cast<int>(std::clamp<std::size_t>(
        kMaxDfDeviceDoubles / std::max<std::size_t>(1u, per_obs_doubles),
        1u,
        static_cast<std::size_t>(ob_count)));

    GpuScratchScope gemm_scope(scratch_arena, stream);
    double* d_W_low = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * M * static_cast<std::size_t>(n_low_cd));
    double* d_W_top = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * M * static_cast<std::size_t>(n_top_cd));
    double* d_TileOut = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * M * static_cast<std::size_t>(dim_cd));

    const bool pure_unit_coul =
        (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((ab_count + 15) / 16));

    for (int ob_off = 0; ob_off < ob_count; ob_off += chunk_cap) {
        const int cur_obs = std::min(chunk_cap, ob_count - ob_off);
        const Df3cObsPairCandD0* d_ob_chunk = d_ob + ob_off;
        const unsigned int gx = static_cast<unsigned int>(cur_obs);

        for (int ik = 0; ik < ob_max_nprim; ++ik) {
            auto launch_p1 = [&](auto ctag, auto nhl_tag, auto stride_tag) {
                constexpr bool kPure = decltype(ctag)::value;
                constexpr int kMaxNHL = decltype(nhl_tag)::value;
                constexpr int kStride = decltype(stride_tag)::value;
                df_3c_d0_gemm_pass1_w_kernel<kPure, kMaxNHL, kStride><<<
                    dim3(gx, gy), 128u, 0, stream>>>(
                    d_ab, ab_count, d_ob_chunk, cur_obs, ik,
                    lp, mode_p, l_cd, scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    rsh, tables_view, d_W_low, d_W_top);
            };
            if (pure_unit_coul) {
                if (L <= 6) {
                    launch_p1(std::true_type{}, std::integral_constant<int, 84>{}, std::integral_constant<int, 33>{});
                } else if (L <= 8) {
                    launch_p1(std::true_type{}, std::integral_constant<int, 165>{}, std::integral_constant<int, 17>{});
                } else {
                    launch_p1(std::true_type{}, std::integral_constant<int, 287>{}, std::integral_constant<int, 17>{});
                }
            } else {
                if (L <= 6) {
                    launch_p1(std::false_type{}, std::integral_constant<int, 84>{}, std::integral_constant<int, 33>{});
                } else if (L <= 8) {
                    launch_p1(std::false_type{}, std::integral_constant<int, 165>{}, std::integral_constant<int, 17>{});
                } else {
                    launch_p1(std::false_type{}, std::integral_constant<int, 287>{}, std::integral_constant<int, 17>{});
                }
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            launch_gpu_dgemm_indexed_e_tilde_batched<false>(
                M,
                static_cast<std::size_t>(dim_cd),
                static_cast<std::size_t>(n_low_cd),
                prescale,
                d_ob_chunk,
                sizeof(Df3cObsPairCandD0),
                offsetof(Df3cObsPairCandD0, obs_pair_idx),
                obs_cache.d_shell_pairs.data(),
                sizeof(GpuShellPairEntry),
                offsetof(GpuShellPairEntry, nprim_pairs),
                obs_e_offsets,
                obs_e_tilde,
                ik,
                static_cast<std::size_t>(n_full_cd * dim_cd),
                d_W_low,
                static_cast<std::size_t>(n_low_cd),
                M * static_cast<std::size_t>(n_low_cd),
                (ik == 0) ? 0.0 : 1.0,
                d_TileOut,
                static_cast<std::size_t>(dim_cd),
                M * static_cast<std::size_t>(dim_cd),
                static_cast<std::size_t>(cur_obs),
                stream);
        }

        df_3c_d0_gemm_pass2b_top_scatter_kernel<<<dim3(gx, gy), 128u, 0, stream>>>(
            d_ab, ab_count, dim_p, d_ob_chunk, cur_obs, aux_on_bra,
            l_hi, mode_hi, l_lo, mode_lo, scr_mode, abs_ps, scr_thresh,
            aux_cache.d_shells.data(),
            obs_cache.d_shell_pairs.data(),
            prescale, tables_view, d_W_top, d_TileOut,
            n2, n3, d_dst);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

bool try_launch_df_3c_d0_fast_md(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    int dim_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int ob_max_nprim,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    int dim_cd,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const std::int64_t* obs_e_offsets,
    const double* obs_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst)
{
    const int l_cd = l_hi + l_lo;
    const int L = lp + l_cd;
    const bool pure_unit_coul =
        (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);

    auto with_coul = [&](auto fn) {
        if (pure_unit_coul) {
            fn(std::true_type{});
        } else {
            fn(std::false_type{});
        }
    };

    if (l_cd == 0 && lp >= 1 && lp <= 4) {
        const dim3 block(16u, 4u);
        const unsigned int gx = static_cast<unsigned int>((ob_count + 15) / 16);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + 3) / 4));
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_lp = [&](auto lp_tag) {
                constexpr int kLp = decltype(lp_tag)::value;
                df_3c_d0_xss_md_2d_kernel<kLp, kPure><<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab_count, d_ob, ob_count, aux_on_bra, mode_p,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    rsh, prescale, tables_view, n2, n3, d_dst);
            };
            if (lp == 1) launch_lp(std::integral_constant<int, 1>{});
            else if (lp == 2) launch_lp(std::integral_constant<int, 2>{});
            else if (lp == 3) launch_lp(std::integral_constant<int, 3>{});
            else launch_lp(std::integral_constant<int, 4>{});
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (obs_e_offsets == nullptr || obs_e_tilde == nullptr || l_hi > 4 || l_lo > 4) {
        return false;
    }

    if (lp <= 2 && l_cd >= 1 && l_cd <= 2 && L <= 4) {
        const dim3 block(16u, 4u);
        const unsigned int gx = static_cast<unsigned int>((ob_count + 3) / 4);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + 15) / 16));
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_low = [&](auto lp_tag, auto lcd_tag) {
                constexpr int kLp = decltype(lp_tag)::value;
                constexpr int kLcd = decltype(lcd_tag)::value;
                df_3c_d0_low_l_md_2d_kernel<kLp, kLcd, kPure><<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab_count, d_ob, ob_count, aux_on_bra,
                    mode_p, l_hi, mode_hi, l_lo, mode_lo,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    obs_e_offsets, obs_e_tilde,
                    rsh, prescale, tables_view, n2, n3, d_dst);
            };
            if (lp == 0 && l_cd == 1) launch_low(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            else if (lp == 0 && l_cd == 2) launch_low(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            else if (lp == 1 && l_cd == 1) launch_low(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else if (lp == 1 && l_cd == 2) launch_low(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            else if (lp == 2 && l_cd == 1) launch_low(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else launch_low(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (lp == 0 && l_cd >= 3 && l_cd <= 8 && dim_cd <= 64) {
        const int tile_aux = (l_cd >= 7) ? 16 : 32;
        const unsigned int gx = static_cast<unsigned int>(ob_count);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + tile_aux - 1) / tile_aux));
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_scd = [&](auto lcd_tag) {
                constexpr int kLcd = decltype(lcd_tag)::value;
                df_3c_d0_s_cd_stream_kernel<kLcd, kPure><<<dim3(gx, gy), 128u, 0, stream>>>(
                    d_ab, ab_count, d_ob, ob_count, aux_on_bra,
                    l_hi, mode_hi, l_lo, mode_lo,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    obs_e_offsets, obs_e_tilde,
                    rsh, prescale, tables_view, n2, n3, d_dst);
            };
            switch (l_cd) {
            case 3: launch_scd(std::integral_constant<int, 3>{}); break;
            case 4: launch_scd(std::integral_constant<int, 4>{}); break;
            case 5: launch_scd(std::integral_constant<int, 5>{}); break;
            case 6: launch_scd(std::integral_constant<int, 6>{}); break;
            case 7: launch_scd(std::integral_constant<int, 7>{}); break;
            default: launch_scd(std::integral_constant<int, 8>{}); break;
            }
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    const bool stream_cannot_handle =
        (L >= 9 || dim_cd > 64 || gpu_num_hermite(l_cd) * dim_cd > 2048);
    const std::size_t M_rows =
        static_cast<std::size_t>(ab_count) * static_cast<std::size_t>(dim_p);
    const std::size_t pair_prod =
        static_cast<std::size_t>(ab_count) * static_cast<std::size_t>(ob_count);
    if (lp >= 1 && lp <= 4 && l_cd >= 3 && L >= 6 && L <= 10 &&
        ob_max_nprim > 0 && ab_count > 0 && ob_count > 0 &&
        ((stream_cannot_handle && M_rows >= 32u && pair_prod >= 512u) ||
         (l_cd >= 4 && dim_cd >= 25 && ob_max_nprim <= 2 &&
          M_rows >= 512u && pair_prod >= 4096u))) {
        eval_df3c_d0_batched_gemm_2pass(
            scratch_arena, stream,
            d_ab, ab_count, lp, mode_p, dim_p,
            d_ob, ob_count, ob_max_nprim, l_hi, mode_hi, l_lo, mode_lo, dim_cd,
            aux_on_bra, scr_mode, abs_ps, scr_thresh,
            aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
            rsh, prescale, tables_view, n2, n3, d_dst);
        return true;
    }

    if (lp >= 1 && lp <= 4 && l_cd >= 1 && L >= 3 && L <= 8 &&
        dim_cd <= 64 && gpu_num_hermite(l_cd) * dim_cd <= 2048) {
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_tier = [&](auto nhl_tag, auto stride_tag) {
                constexpr int kMaxNHL = decltype(nhl_tag)::value;
                constexpr int kRStride = decltype(stride_tag)::value;
                auto launch_cfg = [&](auto ntx_tag, auto cpt_tag, auto maxr_tag) {
                    constexpr int kNtx = decltype(ntx_tag)::value;
                    constexpr int kCpt = decltype(cpt_tag)::value;
                    constexpr int kMaxR = decltype(maxr_tag)::value;
                    constexpr int kMaxM = (128 / kNtx) * kMaxR;
                    const int tile_p = std::clamp(kMaxM / std::max(1, dim_p), 1, 32);
                    const unsigned int gx = static_cast<unsigned int>(ob_count);
                    const unsigned int gy = std::min<unsigned int>(
                        65535u, static_cast<unsigned int>((ab_count + tile_p - 1) / tile_p));
                    df_3c_d0_hermite_stream_kernel<
                        kPure, kMaxNHL, kRStride, kNtx, kCpt, kMaxR><<<
                        dim3(gx, gy), 128u, 0, stream>>>(
                        d_ab, ab_count, d_ob, ob_count, tile_p, aux_on_bra,
                        lp, mode_p, l_hi, mode_hi, l_lo, mode_lo,
                        scr_mode, abs_ps, scr_thresh,
                        aux_cache.d_shells.data(),
                        aux_cache.d_md_prim_pairs.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_md_prim_pairs.data(),
                        obs_e_offsets, obs_e_tilde,
                        rsh, prescale, tables_view, n2, n3, d_dst);
                };
                if (dim_cd <= 4) {
                    launch_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
                } else if (dim_cd <= 16) {
                    launch_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 10>{});
                } else if (dim_cd <= 32) {
                    launch_cfg(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 10>{});
                } else {
                    launch_cfg(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{});
                }
            };
            if (L <= 6) {
                launch_tier(std::integral_constant<int, 84>{}, std::integral_constant<int, 33>{});
            } else {
                launch_tier(std::integral_constant<int, 165>{}, std::integral_constant<int, 17>{});
            }
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    return false;
}

// Coalesced shared-memory `32x32` tiled transpose-symmetrize kernel for large
// symmetric `BraKet::xs_xx` (`[n_aux, n_obs, n_obs]`) DF tensors: copies strictly
// lower triangle (`r > c`) into strictly upper triangle (`c < r`) so all 3c
// kernels only emit 100% coalesced lower-triangle writes.
__global__ __launch_bounds__(256)
void df_3c_symmetrize_lower_to_upper_kernel(
    double* __restrict__ d_out,
    int n_obs,
    int n_aux,
    int n_tiles)
{
    __shared__ double s_tile[32][33];
    const int tri = static_cast<int>(blockIdx.x);
    int tile_row =
        static_cast<int>((std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
    while ((tile_row + 1) * (tile_row + 2) / 2 <= tri) ++tile_row;
    while (tile_row * (tile_row + 1) / 2 > tri) --tile_row;
    const int tile_col = tri - tile_row * (tile_row + 1) / 2;
    if (tile_row >= n_tiles || tile_col > tile_row) return;

    const int row0 = tile_row * 32;
    const int col0 = tile_col * 32;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const std::size_t n_obs_sz = static_cast<std::size_t>(n_obs);
    const std::size_t plane_stride = n_obs_sz * n_obs_sz;

    for (int p = static_cast<int>(blockIdx.y);
         p < n_aux;
         p += static_cast<int>(gridDim.y)) {
        double* plane = d_out + static_cast<std::size_t>(p) * plane_stride;
        const int c = col0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int r = row0 + ty + j;
            if (r < n_obs && c < n_obs) {
                s_tile[ty + j][tx] =
                    plane[static_cast<std::size_t>(r) * n_obs_sz +
                          static_cast<std::size_t>(c)];
            }
        }
        __syncthreads();

        const int out_c = row0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int out_r = col0 + ty + j;
            if (out_r < n_obs && out_c < n_obs && out_r < out_c) {
                plane[static_cast<std::size_t>(out_r) * n_obs_sz +
                      static_cast<std::size_t>(out_c)] = s_tile[tx][ty + j];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` device-screened 2D low-L kernel (`1 <= L <= 4`):
// `ncart3 <= 54` (`(p|pp)`/`(s|dd)`/`(p|dp)`), `prod_l1 <= 12` (`VrrCap = 12`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_3c_d0_low_l_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    const int obs_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int aux_idx = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        Df3cTask t{};
        t.aux_sh = ac.aux_sh;
        t.obs_pair_idx = oc.obs_pair_idx;
        t.r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        t.r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        t.r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        t.mirror_r_o1 = oc.mirror_r_o1;
        t.mirror_r_o2 = oc.mirror_r_o2;
        t.swapped_obs = oc.swapped_obs;

        double buf0[54];
        double buf1[54];
        evaluate_3c_d0_serial_device<12>(
            t, aux_on_bra, aux_shells, aux_prim_pairs,
            obs_shells, obs_pairs, obs_prim_pairs,
            rsh, prescale, tables, n2, n3, buf0, buf1, d_out);
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` 2D Aux-Tiled McMurchie-Davidson AO-Hermite Kernel
// (`2 <= L <= 10`, `l_P, l_hi, l_lo <= 4`, `nherm_cd * dim_cd <= 4116`, `dim_cd <= 64`)
//   - Consumes pre-cached `DeviceBasisCache::d_e_tilde` when available (0 CSR rebuilds!)
//   - Register-blocked `MaxRows x ColsPerThread` Stage-2 GEMM micro-kernel (0 inner divs)
//   - 4-warp cooperative `eval_rsh_hermite_r12_warp_device` for `R` when worker count < 32
//   - Compact (`PoolDoubles = 1800`, ~21 KB -> 4 blocks/SM) & Full (`5180`, ~48 KB -> 2 blocks/SM)
// ---------------------------------------------------------------------------
inline constexpr int kDfHermiteThreads = 128;
inline constexpr int kDfHermiteCompactPoolDoubles = 1800;
inline constexpr int kDfHermitePoolDoubles = 5180;
inline constexpr int kDfHermiteMaxECdDoubles = 4116;  // 84 * 49 ((f,f) pure)

template <int PoolDoubles, int Ntx, int ColsPerThread, int MaxRows>
__global__ __launch_bounds__(kDfHermiteThreads, (PoolDoubles <= 2000) ? 4 : 2)
void df_3c_d0_hermite_tiled_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    int tile_p,
    bool aux_on_bra,
    int lp,
    GpuAxisMode mode_p,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int Nty = kDfHermiteThreads / Ntx;
    constexpr int MaxAcc = MaxRows * ColsPerThread;

    __shared__ double s_pool[PoolDoubles];
    __shared__ double s_W[36 * 16];
    __shared__ GpuSmallAxisCsr s_csr_hi;
    __shared__ GpuSmallAxisCsr s_csr_lo;
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ std::uint8_t s_tuv_cd[165][3];
    __shared__ double s_ib_half_inv[8];
    __shared__ std::uint8_t s_active_list[32];
    __shared__ int s_n_active;

    const int obs_idx = static_cast<int>(blockIdx.x);
    if (obs_idx >= num_obs) return;
    (void)obs_shells;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;

    const std::int64_t pair_e_base =
        (obs_e_offsets != nullptr && obs_e_tilde != nullptr)
            ? obs_e_offsets[oc.obs_pair_idx]
            : -1;
    const bool use_cached_e = (pair_e_base >= 0);

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (Ntx - 1);
    const int ty = tid / Ntx;
    const auto& H12 = *tables.hermite12;
    const int l_cd = l_hi + l_lo;
    const int L = lp + l_cd;
    const int nherm_cd = gpu_num_hermite(l_cd);
    const int nherm_L = gpu_num_hermite(L);

    if (tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(lp, mode_p, ftab, s_csr_hi);
        init_aux_sparse_ehat_serial_device(s_csr_hi, s_pool, s_ehat_p);
        if (!use_cached_e) {
            init_small_axis_csr_serial_device(l_hi, mode_hi, ftab, s_csr_hi);
            init_small_axis_csr_serial_device(l_lo, mode_lo, ftab, s_csr_lo);
        }
        for (int ord = 0; ord <= l_cd; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv_cd[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv_cd[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv_cd[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const int dim_p = s_ehat_p.dim_out;
    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int e_cd_size = nherm_cd * dim_cd;
    double* s_E_cd = s_pool;
    double* s_R = s_pool + e_cd_size;
    const int r_pool_doubles = PoolDoubles - e_cd_size;
    const int max_r_slots = r_pool_doubles / nherm_L;
    const int max_wave_by_w = 36 / dim_p;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    const int step_y = static_cast<int>(gridDim.y) * tile_p;
    for (int p_tile_base = static_cast<int>(blockIdx.y) * tile_p;
         p_tile_base < num_aux;
         p_tile_base += step_y) {
        const int p_count =
            (p_tile_base + tile_p <= num_aux) ? tile_p : (num_aux - p_tile_base);

        if (tid == 0) {
            int na = 0;
            for (int lp_idx = 0; lp_idx < p_count; ++lp_idx) {
                const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (aux_shells[ac.aux_sh].nprim_pairs <= 0) continue;
                s_active_list[na++] = static_cast<std::uint8_t>(lp_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        const int total_rows = n_active * dim_p;
        double acc[MaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < MaxAcc; ++k) acc[k] = 0.0;

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            if (use_cached_e) {
                load_cached_pair_ao_hermite_block_device(
                    obs_e_tilde + pair_e_base + static_cast<std::int64_t>(ik) * e_cd_size,
                    dim_cd, nherm_cd, prescale, /*ket_sign=*/true, s_tuv_cd, s_E_cd);
            } else {
                build_pair_ao_hermite_block_device(
                    s_csr_hi, s_csr_lo, kp, prescale, /*ket_sign=*/true,
                    s_tuv_cd, nherm_cd, /*e_ax_scratch=*/s_W, s_E_cd, kSmallHermiteEAxisStride4);
            }

            int act_off = 0;
            while (act_off < n_active) {
                const int rem = n_active - act_off;

                if (s_ehat_p.pure_top_only != 0) {
                    int max_kp_rem = 1;
                    for (int w = 0; w < rem; ++w) {
                        const int np_sh =
                            aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                                .nprim_pairs;
                        if (np_sh > max_kp_rem) max_kp_rem = np_sh;
                    }

                    int n_r_wave = 1;
                    int workers_per_w = 1;
                    bool need_tmp = false;
                    if (max_kp_rem == 1) {
                        n_r_wave = rem < max_r_slots ? rem : max_r_slots;
                    } else if (max_kp_rem <= 8 && max_r_slots >= max_kp_rem) {
                        workers_per_w = max_kp_rem;
                        const int by_r = max_r_slots / workers_per_w;
                        const int by_t = kDfHermiteThreads / workers_per_w;
                        n_r_wave = rem;
                        if (by_r < n_r_wave) n_r_wave = by_r;
                        if (by_t < n_r_wave) n_r_wave = by_t;
                    } else {
                        const int pair_slots = max_r_slots / 2;
                        workers_per_w = 8;
                        if (max_kp_rem < workers_per_w) workers_per_w = max_kp_rem;
                        if (pair_slots < workers_per_w) workers_per_w = pair_slots;
                        if (workers_per_w < 1) workers_per_w = 1;
                        need_tmp = (max_kp_rem > workers_per_w);
                        const int slots_each = workers_per_w * (need_tmp ? 2 : 1);
                        const int by_r = max_r_slots / slots_each;
                        const int by_t = kDfHermiteThreads / workers_per_w;
                        n_r_wave = rem;
                        if (by_r < n_r_wave) n_r_wave = by_r;
                        if (by_t < n_r_wave) n_r_wave = by_t;
                        if (n_r_wave < 1) n_r_wave = 1;
                    }

                    const int slot_step = need_tmp ? 2 : 1;
                    const int stride_per_w = workers_per_w * slot_step;
                    const int total_r_workers = n_r_wave * workers_per_w;

                    for (int idx = tid; idx < n_r_wave * stride_per_w * nherm_L; idx += kDfHermiteThreads) {
                        s_R[idx] = 0.0;
                    }
                    __syncthreads();

                    if (total_r_workers <= 4) {
                        const int warp_id = tid >> 5;
                        const int lane = tid & 31;
                        for (int job = warp_id; job < total_r_workers; job += 4) {
                            const int w = job / workers_per_w;
                            const int sub = job % workers_per_w;
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
                            double* my_acc = s_R + (job * slot_step) * nherm_L;
                            double* my_tmp = my_acc + nherm_L;

                            for (int ib = sub; ib < sp.nprim_pairs; ib += workers_per_w) {
                                const GpuRysPreparedPair bp = b_pp[ib];
                                const double pq[3] = {
                                    bp.center[0] - kp.center[0],
                                    bp.center[1] - kp.center[1],
                                    bp.center[2] - kp.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (bp.zeta * kp.zeta) * inv_s;
                                const double base_pref =
                                    kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp) *
                                    rsqrt_s;
                                if (ib == sub) {
                                    eval_rsh_hermite_r12_warp_device(
                                        L, rho, pq, base_pref, rsh, tables, my_acc);
                                } else {
                                    eval_rsh_hermite_r12_warp_device(
                                        L, rho, pq, base_pref, rsh, tables, my_tmp);
                                    for (int h = lane; h < nherm_L; h += 32) {
                                        my_acc[h] += my_tmp[h];
                                    }
                                    __syncwarp(0xffffffffu);
                                }
                            }
                        }
                    } else if (tid < total_r_workers) {
                        const int w = tid / workers_per_w;
                        const int sub = tid % workers_per_w;
                        const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                        const GpuAuxShellEntry sp =
                            aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
                        double* my_acc = s_R + (tid * slot_step) * nherm_L;
                        double* my_tmp = my_acc + nherm_L;

                        for (int ib = sub; ib < sp.nprim_pairs; ib += workers_per_w) {
                            const GpuRysPreparedPair bp = b_pp[ib];
                            const double pq[3] = {
                                bp.center[0] - kp.center[0],
                                bp.center[1] - kp.center[1],
                                bp.center[2] - kp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp) *
                                rsqrt_s;
                            if (ib == sub) {
                                eval_rsh_hermite_r12_fast_strided_device<false, 1>(
                                    L, rho, pq, base_pref, rsh, tables, my_acc);
                            } else {
                                eval_rsh_hermite_r12_fast_strided_device<false, 1>(
                                    L, rho, pq, base_pref, rsh, tables, my_tmp);
                                for (int h = 0; h < nherm_L; ++h) {
                                    my_acc[h] += my_tmp[h];
                                }
                            }
                        }
                    }
                    __syncthreads();

                    if (workers_per_w > 1) {
                        for (int idx = tid; idx < n_r_wave * nherm_L; idx += kDfHermiteThreads) {
                            const int w = idx / nherm_L;
                            const int h = idx % nherm_L;
                            double* w_base = s_R + (w * stride_per_w) * nherm_L + h;
                            double sum_r = w_base[0];
                            for (int sub = 1; sub < workers_per_w; ++sub) {
                                sum_r += w_base[(sub * slot_step) * nherm_L];
                            }
                            w_base[0] = sum_r;
                        }
                        __syncthreads();
                    }

                    if (lp == 0) {
                        // Direct `lp == 0` (`s` aux shell) register-blocked Stage-2
                        const int wave_row0 = act_off;
                        const int wave_row1 = act_off + n_r_wave;
                        const int r_beg =
                            (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                        int r_end =
                            (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                        if (r_end > MaxRows) r_end = MaxRows;

                        if (r_beg < r_end) {
                            for (int q = 0; q < nherm_cd; ++q) {
                                const double* e_row = s_E_cd + q * dim_cd;
                                double ev[ColsPerThread];
                                LIBAOINT_GPU_UNROLL
                                for (int c = 0; c < ColsPerThread; ++c) {
                                    const int col_c = tx + c * Ntx;
                                    ev[c] = (col_c < dim_cd) ? e_row[col_c] : 0.0;
                                }
                                LIBAOINT_GPU_UNROLL
                                for (int r = 0; r < MaxRows; ++r) {
                                    if (r >= r_beg && r < r_end) {
                                        const int w_pos = (ty + r * Nty) - wave_row0;
                                        const double rv =
                                            s_R[(w_pos * stride_per_w) * nherm_L + q];
                                        LIBAOINT_GPU_UNROLL
                                        for (int c = 0; c < ColsPerThread; ++c) {
                                            acc[r * ColsPerThread + c] =
                                                std::fma(rv, ev[c], acc[r * ColsPerThread + c]);
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    } else {
                        for (int sub_w0 = 0; sub_w0 < n_r_wave; sub_w0 += max_wave_by_w) {
                            const int sub_cnt = (sub_w0 + max_wave_by_w <= n_r_wave)
                                ? max_wave_by_w
                                : (n_r_wave - sub_w0);
                            const int wave_aos = sub_cnt * dim_p;
                            const int wave_row0 = (act_off + sub_w0) * dim_p;
                            const int wave_row1 = wave_row0 + wave_aos;
                            const int r_beg =
                                (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                            int r_end =
                                (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                            if (r_end > MaxRows) r_end = MaxRows;

                            for (int q0 = 0; q0 < nherm_cd; q0 += 16) {
                                const int q_cnt =
                                    (q0 + 16 <= nherm_cd) ? 16 : (nherm_cd - q0);
                                const int total_w = wave_aos * q_cnt;
                                for (int idx = tid; idx < total_w; idx += kDfHermiteThreads) {
                                    const int ao_w = idx / q_cnt;
                                    const int dq = idx % q_cnt;
                                    const int w = ao_w / dim_p;
                                    const int a_p = ao_w % dim_p;
                                    const int q = q0 + dq;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    const double* R_w =
                                        s_R + ((sub_w0 + w) * stride_per_w) * nherm_L;

                                    double w_val = 0.0;
                                    const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                    for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        w_val = std::fma(s_ehat_p.val[e], R_w[h_pq], w_val);
                                    }
                                    s_W[ao_w * 16 + dq] = w_val;
                                }
                                __syncthreads();

                                if (r_beg < r_end) {
                                    for (int dq = 0; dq < q_cnt; ++dq) {
                                        const double* e_row = s_E_cd + (q0 + dq) * dim_cd;
                                        double ev[ColsPerThread];
                                        LIBAOINT_GPU_UNROLL
                                        for (int c = 0; c < ColsPerThread; ++c) {
                                            const int col_c = tx + c * Ntx;
                                            ev[c] = (col_c < dim_cd) ? e_row[col_c] : 0.0;
                                        }
                                        LIBAOINT_GPU_UNROLL
                                        for (int r = 0; r < MaxRows; ++r) {
                                            if (r >= r_beg && r < r_end) {
                                                const int w_row_idx = (ty + r * Nty) - wave_row0;
                                                const double wv = s_W[w_row_idx * 16 + dq];
                                                LIBAOINT_GPU_UNROLL
                                                for (int c = 0; c < ColsPerThread; ++c) {
                                                    acc[r * ColsPerThread + c] =
                                                        std::fma(wv, ev[c], acc[r * ColsPerThread + c]);
                                                }
                                            }
                                        }
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }

                    act_off += n_r_wave;
                } else {
                    const int cand_cap =
                        (rem < 8 ? rem : 8) < max_wave_by_w ? (rem < 8 ? rem : 8) : max_wave_by_w;
                    const int n_wave = cand_cap < max_r_slots ? cand_cap : max_r_slots;
                    const int wave_aos = n_wave * dim_p;
                    const int wave_row0 = act_off * dim_p;
                    const int wave_row1 = wave_row0 + wave_aos;
                    const int r_beg =
                        (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                    int r_end =
                        (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                    if (r_end > MaxRows) r_end = MaxRows;

                    int max_kp_wave = 1;
                    for (int w = 0; w < n_wave; ++w) {
                        const int np_sh =
                            aux_shells[aux_cands[p_tile_base + static_cast<int>(s_active_list[act_off + w])].aux_sh]
                                .nprim_pairs;
                        if (np_sh > max_kp_wave) max_kp_wave = np_sh;
                    }

                    for (int ib = 0; ib < max_kp_wave; ++ib) {
                        const int warp_id = tid >> 5;
                        for (int w = warp_id; w < n_wave; w += 4) {
                            const int lp_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuAuxShellEntry sp =
                                aux_shells[aux_cands[p_tile_base + lp_idx].aux_sh];
                            if (ib < sp.nprim_pairs) {
                                const GpuRysPreparedPair bp =
                                    aux_prim_pairs[sp.prim_pair_offset + ib];
                                const double pq[3] = {
                                    bp.center[0] - kp.center[0],
                                    bp.center[1] - kp.center[1],
                                    bp.center[2] - kp.center[2],
                                };
                                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                                const double rho = bp.zeta * kp.zeta * ex41;
                                const double base_pref =
                                    kGpuTwoPi52 * bp.pref * std::sqrt(ex41);
                                eval_rsh_hermite_r12_warp_device(
                                    L, rho, pq, base_pref, rsh, tables, s_R + w * nherm_L);
                                if ((tid & 31) == 0) s_ib_half_inv[w] = bp.half_inv;
                            } else {
                                if ((tid & 31) == 0) s_ib_half_inv[w] = -1.0;
                            }
                        }
                        __syncthreads();

                        for (int q0 = 0; q0 < nherm_cd; q0 += 16) {
                            const int q_cnt = (q0 + 16 <= nherm_cd) ? 16 : (nherm_cd - q0);
                            const int total_w = wave_aos * q_cnt;
                            for (int idx = tid; idx < total_w; idx += kDfHermiteThreads) {
                                const int ao_w = idx / q_cnt;
                                const int dq = idx % q_cnt;
                                const int w = ao_w / dim_p;
                                const int a_p = ao_w % dim_p;
                                const double hinv = s_ib_half_inv[w];
                                double w_val = 0.0;
                                if (hinv >= 0.0) {
                                    const int q = q0 + dq;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    const double* R_w = s_R + w * nherm_L;
                                    const int e_end = s_ehat_p.row_ptr[a_p + 1];
                                    for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        const double sc =
                                            s_ehat_p.val[e] *
                                            gpu_int_pow_small(
                                                hinv, static_cast<int>(s_ehat_p.sigma_pow[e]));
                                        w_val = std::fma(sc, R_w[h_pq], w_val);
                                    }
                                }
                                s_W[ao_w * 16 + dq] = w_val;
                            }
                            __syncthreads();

                            if (r_beg < r_end) {
                                for (int dq = 0; dq < q_cnt; ++dq) {
                                    const double* e_row = s_E_cd + (q0 + dq) * dim_cd;
                                    double ev[ColsPerThread];
                                    LIBAOINT_GPU_UNROLL
                                    for (int c = 0; c < ColsPerThread; ++c) {
                                        const int col_c = tx + c * Ntx;
                                        ev[c] = (col_c < dim_cd) ? e_row[col_c] : 0.0;
                                    }
                                    LIBAOINT_GPU_UNROLL
                                    for (int r = 0; r < MaxRows; ++r) {
                                        if (r >= r_beg && r < r_end) {
                                            const int w_row_idx = (ty + r * Nty) - wave_row0;
                                            const double wv = s_W[w_row_idx * 16 + dq];
                                            LIBAOINT_GPU_UNROLL
                                            for (int c = 0; c < ColsPerThread; ++c) {
                                                acc[r * ColsPerThread + c] =
                                                    std::fma(wv, ev[c], acc[r * ColsPerThread + c]);
                                            }
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }

                    act_off += n_wave;
                }
            }
        }

        // Scatter compact active `(row, col)` accumulators directly to `d_out`
        const bool swapped = (oc.swapped_obs != 0u);
        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < MaxRows; ++r) {
            const int row = ty + r * Nty;
            if (row >= total_rows) break;
            const int act_i = row / dim_p;
            const int a_p = row % dim_p;
            const int lp_idx = static_cast<int>(s_active_list[act_i]);
            const Df3cAuxCandD0 ac = aux_cands[p_tile_base + lp_idx];
            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < ColsPerThread; ++c) {
                const int col_c = tx + c * Ntx;
                if (col_c >= dim_cd) break;
                const int local_idx = a_p * dim_cd + col_c;
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                    n2, n3, local_idx, acc[r * ColsPerThread + c], d_out);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` device-screened 2D high-L Rys fallback kernel
// (`l_P > 4` or `l_hi > 4` or `L > 10` or `nherm_cd * dim_cd > 4116`, e.g. `h..k` shells
//  or Cartesian `(f,f)`), operating directly on `(aux_cands, obs_cands)` without
// host `Df3cTask` expansion and without a tight `2*SM` block cap!
// Static shared memory: 33.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d0_high_l_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 1536;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kSmallCartCap];
    __shared__ double s_small1[kSmallCartCap];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;

    const std::size_t total_pairs =
        static_cast<std::size_t>(num_obs) * static_cast<std::size_t>(num_aux);

    for (std::size_t flat_idx = static_cast<std::size_t>(blockIdx.x);
         flat_idx < total_pairs;
         flat_idx += static_cast<std::size_t>(gridDim.x)) {
        const int obs_idx = static_cast<int>(flat_idx / static_cast<std::size_t>(num_aux));
        const int aux_idx = static_cast<int>(flat_idx % static_cast<std::size_t>(num_aux));
        const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }

        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* buf0 = (ncart3 <= kSmallCartCap)
                           ? s_small0
                           : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = (ncart3 <= kSmallCartCap)
                           ? s_small1
                           : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfTier2Threads) {
            buf0[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
        const int nh_nl = n_hi * n_lo;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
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
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        const double vx = vrr_x[cl.lx * s_l + ch.lx * s_k + cp.lx];
                        const double vy = vrr_y[cl.ly * s_l + ch.ly * s_k + cp.ly];
                        const double vz = vrr_z[cl.lz * s_l + ch.lz * s_k + cp.lz];
                        buf0[idx] = std::fma(vx * vy, vz, buf0[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        const double* cur = block_transform_3axis_scaled_device(
            lp, l_hi, l_lo,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform, buf0, buf1);

        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;
        const bool swapped = (oc.swapped_obs != 0u);
        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                n2, n3, idx, cur[idx], d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-1 kernel (`lP + l_hi + l_lo <= 2`, 1 thread = 1 triplet)
// Max `ncart3` for `L_total <= 2` is `max(6*1*1, 3*3*1) = 9`, so `cart6[54]`.
// ---------------------------------------------------------------------------
__global__ void df_3c_d1_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 9];
    double xform_tmp[9];
    evaluate_3c_d1_serial_device(
        tasks[tid], aux_on_bra, aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables, n2, n3, set_vol, cart6, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-2 kernel (`lP + l_hi + l_lo > 2`, `l_aux <= 6, l_obs <= 5`,
// 1 block = 1 triplet, `nsets = 9`).
// Static shared memory: `(3*392 + 6*512 + 512 + 36)*8 + 4` = 37.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ void df_3c_d1_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart6_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 512;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart6[6 * kSmallCartCap];
    __shared__ double s_small_tmp[kSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int best_l = lp;
        if (l_hi > best_l) {
            drop_c = 1;
            best_l = l_hi;
        }
        if (l_lo > best_l) {
            drop_c = 2;
        }
        const int kept_c[2] = {
            (drop_c == 0) ? 1 : 0,
            (drop_c == 2) ? 1 : 2,
        };

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart6 =
            (ncart3 <= kSmallCartCap)
                ? s_small_cart6
                : (d_cart6_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCap)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 6 * ncart3; idx += kDfTier2Threads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        const int nh_nl = n_hi * n_lo;

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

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
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);

                        const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
                        const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
                        const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
                        const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
                        const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
                        const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

                        const double ix0 = vrr_x[ex];
                        const double iy0 = vrr_y[ey];
                        const double iz0 = vrr_z[ez];

                        for (int ki = 0; ki < 2; ++ki) {
                            const int c = kept_c[ki];
                            const int st = step_c[c];
                            const double ta = two_a[c];

                            double dx = ta * vrr_x[ex + st];
                            if (pw_x[c] > 0) dx -= static_cast<double>(pw_x[c]) * vrr_x[ex - st];
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[c] > 0) dy -= static_cast<double>(pw_y[c]) * vrr_y[ey - st];
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[c] > 0) dz -= static_cast<double>(pw_z[c]) * vrr_z[ez - st];

                            cart6[(3 * ki + 0) * ncart3 + idx] =
                                std::fma(dx * iy0, iz0, cart6[(3 * ki + 0) * ncart3 + idx]);
                            cart6[(3 * ki + 1) * ncart3 + idx] =
                                std::fma(ix0 * dy, iz0, cart6[(3 * ki + 1) * ncart3 + idx]);
                            cart6[(3 * ki + 2) * ncart3 + idx] =
                                std::fma(ix0 * iy0, dz, cart6[(3 * ki + 2) * ncart3 + idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode m_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const GpuAxisMode m_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 6; ++s) {
            transform_3c_slot_inplace_block_device(
                lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, *tables.fused_xform,
                cart6 + s * ncart3, xform_tmp);
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[kept_c[0]];
        const int slot_k1 = out_slot_of_canon[kept_c[1]];
        const int slot_dr = out_slot_of_canon[drop_c];

        for (int ax = 0; ax < 3; ++ax) {
            const double* v0 = cart6 + (0 + ax) * ncart3;
            const double* v1 = cart6 + (3 + ax) * ncart3;
            double* dst_k0 = d_out + static_cast<std::size_t>(3 * slot_k0 + ax) * set_vol;
            double* dst_k1 = d_out + static_cast<std::size_t>(3 * slot_k1 + ax) * set_vol;
            double* dst_dr = d_out + static_cast<std::size_t>(3 * slot_dr + ax) * set_vol;

            for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
                const double g0 = v0[idx];
                const double g1 = v1[idx];
                const double gd = -(g0 + g1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g0, dst_k0);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g1, dst_k1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gd, dst_dr);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-1 kernel (`lp + l_hi + l_lo <= 1`, `ncart3 <= 3`, 1 thread/triplet)
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void df_3c_d2_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart21[21 * 3];
    double xform_tmp[3];
    evaluate_3c_d2_serial_device<64>(
        tasks[tid], aux_on_bra,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables,
        n2, n3, set_vol,
        cart21, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-2 kernel (`l_aux <= 5, l_obs <= 4`, `nsets = 45`)
// Static shared memory: `(1176 + 3024 + 144 + 32) * 8 + 4` = 35,012 B (`34.19 KB < 48 KB`).
// ---------------------------------------------------------------------------
inline constexpr int kSmallCartCapD2 = 144;

__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d2_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart21_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart21[21 * kSmallCartCapD2];
    __shared__ double s_small_tmp[kSmallCartCapD2];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int best_l = lp;
        if (l_hi > best_l) {
            drop_c = 1;
            best_l = l_hi;
        }
        if (l_lo > best_l) {
            drop_c = 2;
        }
        const int kept_c[2] = {
            (drop_c == 0) ? 1 : 0,
            (drop_c == 2) ? 1 : 2,
        };

        const int lp_ext  = lp   + ((drop_c != 0) ? 2 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart21 =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_cart21
                : (d_cart21_scratch + static_cast<std::size_t>(blockIdx.x) * 21u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 21 * ncart3; idx += kDfTier2Threads) {
            cart21[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        const int nh_nl = n_hi * n_lo;

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};
                const int c0 = kept_c[0];
                const int c1 = kept_c[1];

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
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        accumulate_df3c_d2_elem_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, ncart3, idx, cart21);
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode m_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const GpuAxisMode m_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 21; ++s) {
            transform_3c_slot_inplace_block_device(
                lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, *tables.fused_xform,
                cart21 + s * ncart3, xform_tmp);
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[kept_c[0]];
        const int slot_k1 = out_slot_of_canon[kept_c[1]];
        const int slot_dr = out_slot_of_canon[drop_c];

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_df3c_d2_hess45_elem_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, n2, n3, set_vol,
                cart21, ncart3, idx, slot_k0, slot_k1, slot_dr, d_out);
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

        double* d_dst = nullptr;
        if (out_is_device) {
            d_dst = out_or_d_out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_dst, 0, chunk_total * sizeof(double), stream));
        } else {
            ws_impl.d_df_out.zero(chunk_total, stream);
            d_dst = ws_impl.d_df_out.data();
        }
        const GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<Df2cTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_2c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            const unsigned int max_blocks =
                static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

            if (deriv == 0) {
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    df_2c_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data(),
                        static_cast<int>(n_t1),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_blocks);
                    df_2c_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else if (deriv == 1) {
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    df_2c_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data(),
                        static_cast<int>(n_t1),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_blocks);
                    df_2c_d1_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else {
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    df_2c_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data(),
                        static_cast<int>(n_t1),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        nbf_sub_ket, chunk_plane, d_dst);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_blocks);
                    df_2c_d2_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_2c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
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
                ws_impl.d_df_out.download(out_or_d_out, chunk_total, stream);
            } else {
                for (std::size_t s = 0; s < nsets; ++s) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + s * mat_elems + dst_row_off,
                        ws_impl.d_df_out.data() + s * chunk_plane,
                        chunk_plane * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_bra = next_bra;
    }
}

void rys_or_general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller = out_is_device
        ? "libaoint::gpu::compute3c_block_device"
        : "libaoint::gpu::compute3c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const std::size_t nsets = ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const bool zero_op = ev.is_zero_operator();

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& ctx1 = ev.bra_basis();
    const BasisContext& ctx2 = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const BasisContext& ctx3 = ev.ket_basis();

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);

    const std::size_t n23 = checked_mul_size(n2, n3, caller);
    const std::size_t vol = checked_mul_size(n1, n23, caller);
    const std::size_t total_elems = checked_mul_size(nsets, vol, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_compute3c_block_gpu(
            ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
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

    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const SchwarzBounds* sb = ev.schwarz_bounds();

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/(
            (deriv == 2 && sb != nullptr && sb->has_deriv2()) ? 2
          : ((deriv == 1 && sb != nullptr && sb->has_deriv1()) ? 1 : 0)));

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    const int aux_full_beg = is_xs_xx ? s1_begin : s3_begin;
    const int aux_full_end = is_xs_xx ? s1_end : s3_end;
    std::vector<double> aux_ln_est;
    if (use_ln_scr) {
        const auto& a_shells = aux_basis.shells();
        aux_ln_est.resize(static_cast<std::size_t>(aux_full_end - aux_full_beg));
        for (int sa = aux_full_beg; sa < aux_full_end; ++sa) {
            aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)] =
                estimate_unit_ln_scr(a_shells[static_cast<std::size_t>(sa)], scr_method);
        }
    }

    const auto& sh2bf1 = ctx1.shell2bf();
    const auto& sh2bf2 = ctx2.shell2bf();
    const auto& sh2bf3 = ctx3.shell2bf();
    const std::size_t bf1_base = sh2bf1[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = sh2bf2[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = sh2bf3[static_cast<std::size_t>(s3_begin)];

    const bool single_pass = out_is_device || (total_elems <= kMaxDfDeviceDoubles);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::vector<Df3cTask> tier1_tasks;
    std::vector<Df3cTask> tier2_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = s1_end;
        if (!single_pass) {
            next_s1 = cur_s1 + 1;
            while (next_s1 < s1_end) {
                const std::size_t rows1 = ctx1.shell_range_nbf(cur_s1, next_s1 + 1);
                if (nsets * rows1 * n23 > kMaxDfDeviceDoubles) break;
                ++next_s1;
            }
        }

        const std::size_t chunk_n1 = ctx1.shell_range_nbf(cur_s1, next_s1);
        const std::size_t chunk_vol = chunk_n1 * n23;
        const std::size_t chunk_total = nsets * chunk_vol;
        const std::size_t bf1_chunk_base = sh2bf1[static_cast<std::size_t>(cur_s1)];

        const int obs1_beg = is_xs_xx ? s2_begin : cur_s1;
        const int obs1_end = is_xs_xx ? s2_end : next_s1;
        const int obs2_beg = is_xs_xx ? s3_begin : s2_begin;
        const int obs2_end = is_xs_xx ? s3_end : s2_end;
        const int aux_beg = is_xs_xx ? cur_s1 : s3_begin;
        const int aux_end = is_xs_xx ? next_s1 : s3_end;

        const std::size_t bf_obs1_base = is_xs_xx ? bf2_base : bf1_chunk_base;
        const std::size_t bf_obs2_base = is_xs_xx ? bf3_base : bf2_base;
        const std::size_t bf_aux_base = is_xs_xx ? bf1_chunk_base : bf3_base;
        const auto& obs_sh2bf = obs_basis.shell2bf();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_host_shells = obs_basis.shells();

        const bool use_pair_sym = (deriv == 0) && single_pass;
        const int ov_begin = std::max(obs1_beg, obs2_beg);
        const int ov_end = std::min(obs1_end, obs2_end);

        double* d_dst = nullptr;
        if (out_is_device) {
            d_dst = out_or_d_out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_dst, 0, chunk_total * sizeof(double), stream));
        } else {
            ws_impl.d_df_out.zero(chunk_total, stream);
            d_dst = ws_impl.d_df_out.data();
        }
        const GpuMathTablesView tables_view = *ws_impl.tables;

        if (deriv == 0) {
            // Fast O(N_aux + N_obs^2) host bucketed candidate setup + 2D device-screened
            // tiled Hermite / low-L kernels (eliminates O(N_aux * N_obs^2) host task loop!).
            const bool has_sb_d0 = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
            const GpuD0ScreenMode scr_mode =
                has_sb_d0 ? GpuD0ScreenMode::schwarz
                          : (use_ln_scr ? GpuD0ScreenMode::ln_est : GpuD0ScreenMode::none);
            const double scr_thresh =
                has_sb_d0 ? eff_cutoff : (use_ln_scr ? ln_cut : 0.0);

            // 1. Bucket auxiliary shells by `(lp, mode_p)` (`8 * 4 = 32` slots)
            struct AuxBucketInfo {
                int lp = 0;
                GpuAxisMode mode_p = GpuAxisMode::xl_cartesian;
                int dim_p = 1;
                int offset = 0;
                int count = 0;
                double max_scr = 0.0;
            };
            std::array<std::vector<Df3cAuxCandD0>, 32> aux_bkt_vecs;
            for (int sa = aux_beg; sa < aux_end; ++sa) {
                const auto ia = static_cast<std::size_t>(sa);
                const auto& sp = aux_cache.host_shells[ia];
                if (sp.nprim_pairs <= 0) continue;

                double sv = 0.0;
                if (has_sb_d0) {
                    sv = sb->aux_schwarz_norm(sa);
                    if (!(sv * abs_ps > 0.0)) continue;
                } else if (use_ln_scr) {
                    sv = aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)];
                    if (sv < ln_cut) continue;
                }

                Df3cAuxCandD0 ac{};
                ac.aux_sh = sa;
                ac.r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
                ac.scr_val = sv;
                const int b_id = sp.l * 4 + static_cast<int>(sp.axis_mode);
                aux_bkt_vecs[static_cast<std::size_t>(b_id)].push_back(ac);
            }

            auto df_nprim_tier = [](int np) noexcept -> int {
                if (np <= 1) return 0;
                if (np <= 2) return 1;
                if (np <= 4) return 2;
                if (np <= 8) return 3;
                return 4;
            };

            std::vector<AuxBucketInfo> active_aux_bkts;
            std::vector<Df3cAuxCandD0> flat_aux_cands;
            flat_aux_cands.reserve(static_cast<std::size_t>(aux_end - aux_beg));
            const auto* d_aux_host_shells = aux_cache.host_shells.data();
            for (int b_id = 0; b_id < 32; ++b_id) {
                auto& vec = aux_bkt_vecs[static_cast<std::size_t>(b_id)];
                if (vec.empty()) continue;
                if (vec.size() > 1) {
                    std::stable_sort(
                        vec.begin(), vec.end(),
                        [&](const Df3cAuxCandD0& a, const Df3cAuxCandD0& b) noexcept {
                            return df_nprim_tier(d_aux_host_shells[a.aux_sh].nprim_pairs) <
                                   df_nprim_tier(d_aux_host_shells[b.aux_sh].nprim_pairs);
                        });
                }
                double max_sv_aux = 0.0;
                for (const auto& ac : vec) {
                    if (ac.scr_val > max_sv_aux) max_sv_aux = ac.scr_val;
                }
                const int lp = b_id / 4;
                const auto mode_p = static_cast<GpuAxisMode>(b_id % 4);
                AuxBucketInfo info{};
                info.lp = lp;
                info.mode_p = mode_p;
                info.dim_p = gpu_axis_output_dim(lp, mode_p);
                info.offset = static_cast<int>(flat_aux_cands.size());
                info.count = static_cast<int>(vec.size());
                info.max_scr = max_sv_aux;
                flat_aux_cands.insert(flat_aux_cands.end(), vec.begin(), vec.end());
                active_aux_bkts.push_back(info);
            }

            if (!flat_aux_cands.empty()) {
                // 2. Bucket orbital shell pairs by `(l_hi, mode_hi, l_lo, mode_lo)` (`7*4 * 7*4 = 784` slots)
                struct ObsBucketInfo {
                    int l_hi = 0;
                    GpuAxisMode mode_hi = GpuAxisMode::xl_cartesian;
                    int l_lo = 0;
                    GpuAxisMode mode_lo = GpuAxisMode::xl_cartesian;
                    int dim_cd = 1;
                    int ncart_cd = 1;
                    int offset = 0;
                    int count = 0;
                    int max_nprim = 0;
                    double max_scr = 0.0;
                };
                std::vector<std::vector<Df3cObsPairCandD0>> obs_bkt_vecs(784);
                std::vector<int> non_empty_obs_ids;
                non_empty_obs_ids.reserve(32);

                const bool use_post_sym_planes =
                    is_xs_xx && use_pair_sym &&
                    (obs1_beg == obs2_beg) && (obs1_end == obs2_end) &&
                    (n2 == n3) && (n2 >= 64u) && (chunk_total >= (1u << 20));

                const auto* d_obs_host_pairs = obs_cache.host_shell_pairs.data();
                for (int o1 = obs1_beg; o1 < obs1_end; ++o1) {
                    const auto io1 = static_cast<std::size_t>(o1);
                    const int r_o1 = static_cast<int>(obs_sh2bf[io1] - bf_obs1_base);
                    const bool o1_in_ov = use_pair_sym && (o1 >= ov_begin && o1 < ov_end);

                    for (int o2 = obs2_beg; o2 < obs2_end; ++o2) {
                        const bool both_in_ov = o1_in_ov && (o2 >= ov_begin && o2 < ov_end);
                        if (both_in_ov && o2 > o1) continue;

                        const int p_hi = std::max(o1, o2);
                        const int p_lo = std::min(o1, o2);
                        const std::size_t tri =
                            static_cast<std::size_t>(p_hi) *
                                (static_cast<std::size_t>(p_hi) + 1u) / 2u +
                            static_cast<std::size_t>(p_lo);
                        const int pair_idx = obs_cache.host_tri_to_pair_idx[tri];
                        if (pair_idx < 0) continue;

                        double sv = 0.0;
                        if (has_sb_d0) {
                            sv = d_obs_host_pairs[pair_idx].schwarz_norm;
                            if (!(sv > 0.0)) continue;
                        } else if (use_ln_scr) {
                            sv = estimate_pair_ln_scr(
                                obs_host_shells[io1],
                                obs_host_shells[static_cast<std::size_t>(o2)],
                                scr_method);
                            if (sv < ln_cut) continue;
                        }

                        const auto io2 = static_cast<std::size_t>(o2);
                        const bool emit_inline_mirror =
                            both_in_ov && (o1 != o2) && !use_post_sym_planes;
                        Df3cObsPairCandD0 oc{};
                        oc.obs_pair_idx = pair_idx;
                        oc.r_o1 = r_o1;
                        oc.r_o2 = static_cast<int>(obs_sh2bf[io2] - bf_obs2_base);
                        oc.mirror_r_o1 = emit_inline_mirror
                            ? static_cast<int>(obs_sh2bf[io2] - bf_obs1_base)
                            : -1;
                        oc.mirror_r_o2 = emit_inline_mirror
                            ? static_cast<int>(obs_sh2bf[io1] - bf_obs2_base)
                            : -1;
                        oc.swapped_obs = (o1 < o2) ? 1u : 0u;
                        oc.scr_val = sv;

                        const Shell& sh_hi = obs_host_shells[static_cast<std::size_t>(p_hi)];
                        const Shell& sh_lo = obs_host_shells[static_cast<std::size_t>(p_lo)];
                        const int l_hi = sh_hi.contr[0].l;
                        const int l_lo = sh_lo.contr[0].l;
                        const auto mode_hi = (l_hi <= 0)
                            ? GpuAxisMode::xl_cartesian
                            : (sh_hi.contr[0].pure
                                   ? (obs_cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                                                    : GpuAxisMode::pure_standard)
                                   : (obs_cache.cached_cart_norm ==
                                              CartesianShellNormalization::uniform
                                          ? GpuAxisMode::uniform_cartesian
                                          : GpuAxisMode::xl_cartesian));
                        const auto mode_lo = (l_lo <= 0)
                            ? GpuAxisMode::xl_cartesian
                            : (sh_lo.contr[0].pure
                                   ? (obs_cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                                                    : GpuAxisMode::pure_standard)
                                   : (obs_cache.cached_cart_norm ==
                                              CartesianShellNormalization::uniform
                                          ? GpuAxisMode::uniform_cartesian
                                          : GpuAxisMode::xl_cartesian));

                        const int key_hi = l_hi * 4 + static_cast<int>(mode_hi);
                        const int key_lo = l_lo * 4 + static_cast<int>(mode_lo);
                        const int b_id = key_hi * 28 + key_lo;
                        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
                        if (vec.empty()) non_empty_obs_ids.push_back(b_id);
                        vec.push_back(oc);
                    }
                }

                if (!non_empty_obs_ids.empty()) {
                    std::sort(non_empty_obs_ids.begin(), non_empty_obs_ids.end());
                    std::vector<ObsBucketInfo> active_obs_bkts;
                    active_obs_bkts.reserve(non_empty_obs_ids.size());
                    std::vector<Df3cObsPairCandD0> flat_obs_cands;

                    for (const int b_id : non_empty_obs_ids) {
                        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
                        if (vec.size() > 1) {
                            std::stable_sort(
                                vec.begin(), vec.end(),
                                [&](const Df3cObsPairCandD0& a,
                                    const Df3cObsPairCandD0& b) noexcept {
                                    return df_nprim_tier(
                                               d_obs_host_pairs[a.obs_pair_idx].nprim_pairs) <
                                           df_nprim_tier(
                                               d_obs_host_pairs[b.obs_pair_idx].nprim_pairs);
                                });
                        }
                        const int key_hi = b_id / 28;
                        const int key_lo = b_id % 28;
                        const int l_hi = key_hi / 4;
                        const auto mode_hi = static_cast<GpuAxisMode>(key_hi % 4);
                        const int l_lo = key_lo / 4;
                        const auto mode_lo = static_cast<GpuAxisMode>(key_lo % 4);
                        const int dim_cd_val =
                            gpu_axis_output_dim(l_hi, mode_hi) *
                            gpu_axis_output_dim(l_lo, mode_lo);
                        const int ncart_cd_val = gpu_ncart(l_hi) * gpu_ncart(l_lo);

                        auto emit_obs_sub = [&](std::size_t sbeg, std::size_t send) {
                            if (sbeg >= send) return;
                            ObsBucketInfo info{};
                            info.l_hi = l_hi;
                            info.mode_hi = mode_hi;
                            info.l_lo = l_lo;
                            info.mode_lo = mode_lo;
                            info.dim_cd = dim_cd_val;
                            info.ncart_cd = ncart_cd_val;
                            info.offset = static_cast<int>(flat_obs_cands.size());
                            info.count = static_cast<int>(send - sbeg);
                            int max_np = 0;
                            double max_sv = 0.0;
                            for (std::size_t idx = sbeg; idx < send; ++idx) {
                                const auto& item = vec[idx];
                                const int np = d_obs_host_pairs[item.obs_pair_idx].nprim_pairs;
                                if (np > max_np) max_np = np;
                                if (item.scr_val > max_sv) max_sv = item.scr_val;
                            }
                            info.max_nprim = max_np;
                            info.max_scr = max_sv;
                            flat_obs_cands.insert(
                                flat_obs_cands.end(),
                                vec.begin() + static_cast<std::ptrdiff_t>(sbeg),
                                vec.begin() + static_cast<std::ptrdiff_t>(send));
                            active_obs_bkts.push_back(info);
                        };

                        if (vec.size() >= 32u) {
                            std::size_t cut1 = 0;
                            while (cut1 < vec.size() &&
                                   d_obs_host_pairs[vec[cut1].obs_pair_idx].nprim_pairs <= 1) {
                                ++cut1;
                            }
                            std::size_t cut4 = cut1;
                            while (cut4 < vec.size() &&
                                   d_obs_host_pairs[vec[cut4].obs_pair_idx].nprim_pairs <= 4) {
                                ++cut4;
                            }
                            if (cut1 >= 8u && cut1 < vec.size()) {
                                emit_obs_sub(0u, cut1);
                                if ((cut4 - cut1) >= 8u && (vec.size() - cut4) >= 4u) {
                                    emit_obs_sub(cut1, cut4);
                                    emit_obs_sub(cut4, vec.size());
                                } else {
                                    emit_obs_sub(cut1, vec.size());
                                }
                            } else if (cut4 >= 8u && (vec.size() - cut4) >= 4u) {
                                emit_obs_sub(0u, cut4);
                                emit_obs_sub(cut4, vec.size());
                            } else {
                                emit_obs_sub(0u, vec.size());
                            }
                        } else {
                            emit_obs_sub(0u, vec.size());
                        }
                    }

                    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
                    Df3cAuxCandD0* d_aux_cands =
                        scratch.alloc<Df3cAuxCandD0>(flat_aux_cands.size());
                    Df3cObsPairCandD0* d_obs_cands =
                        scratch.alloc<Df3cObsPairCandD0>(flat_obs_cands.size());
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        d_aux_cands, flat_aux_cands.data(),
                        flat_aux_cands.size() * sizeof(Df3cAuxCandD0),
                        cudaMemcpyHostToDevice, stream));
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        d_obs_cands, flat_obs_cands.data(),
                        flat_obs_cands.size() * sizeof(Df3cObsPairCandD0),
                        cudaMemcpyHostToDevice, stream));

                    const unsigned int max_high_l_blocks = static_cast<unsigned int>(
                        std::max(1, 32 * ws_impl.multi_processor_count));
                    double* d_high_cart = nullptr;
                    double* d_high_xform = nullptr;
                    std::size_t alloc_high_elems = 0;

                    bool need_obs_e_cache = false;
                    for (const auto& ab : active_aux_bkts) {
                        for (const auto& ob : active_obs_bkts) {
                            if (!pass_d0_pair_screen_device(
                                    scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                                continue;
                            }
                            const int l_cd = ob.l_hi + ob.l_lo;
                            const int L = ab.lp + l_cd;
                            if (L >= 1 && l_cd >= 1 && ab.lp <= 4 &&
                                ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10) {
                                need_obs_e_cache = true;
                                break;
                            }
                        }
                        if (need_obs_e_cache) break;
                    }
                    const bool have_obs_e_cache =
                        need_obs_e_cache && obs_cache.ensure_e_tilde_cache(tables_view, stream);
                    const std::int64_t* obs_e_offsets =
                        have_obs_e_cache ? obs_cache.d_pair_e_offsets.data() : nullptr;
                    const double* obs_e_tilde =
                        have_obs_e_cache ? obs_cache.d_e_tilde.data() : nullptr;

                    for (const auto& ab : active_aux_bkts) {
                        for (const auto& ob : active_obs_bkts) {
                            if (!pass_d0_pair_screen_device(
                                    scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                                continue;
                            }

                            const Df3cAuxCandD0* d_ab = d_aux_cands + ab.offset;
                            const Df3cObsPairCandD0* d_ob = d_obs_cands + ob.offset;
                            const int l_cd = ob.l_hi + ob.l_lo;
                            const int L = ab.lp + l_cd;
                            const int e_cd_sz = gpu_num_hermite(l_cd) * ob.dim_cd;

                            if (L == 0) {
                                const dim3 block(16u, 8u);
                                const unsigned int gx =
                                    static_cast<unsigned int>((ob.count + 15) / 16);
                                const unsigned int gy = std::min<unsigned int>(
                                    65535u, static_cast<unsigned int>((ab.count + 7) / 8));
                                const bool pure_unit_coul =
                                    (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
                                if (pure_unit_coul) {
                                    df_3c_d0_sss_2d_kernel<true><<<dim3(gx, gy), block, 0, stream>>>(
                                        d_ab, ab.count, d_ob, ob.count, is_xs_xx,
                                        scr_mode, abs_ps, scr_thresh,
                                        aux_cache.d_shells.data(),
                                        aux_cache.d_md_prim_pairs.data(),
                                        obs_cache.d_shell_pairs.data(),
                                        obs_cache.d_md_prim_pairs.data(),
                                        rsh, prescale, tables_view.boys_grid_cheb,
                                        n2, n3, d_dst);
                                } else {
                                    df_3c_d0_sss_2d_kernel<false><<<dim3(gx, gy), block, 0, stream>>>(
                                        d_ab, ab.count, d_ob, ob.count, is_xs_xx,
                                        scr_mode, abs_ps, scr_thresh,
                                        aux_cache.d_shells.data(),
                                        aux_cache.d_md_prim_pairs.data(),
                                        obs_cache.d_shell_pairs.data(),
                                        obs_cache.d_md_prim_pairs.data(),
                                        rsh, prescale, tables_view.boys_grid_cheb,
                                        n2, n3, d_dst);
                                }
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            } else if (try_launch_df_3c_d0_fast_md(
                                           ws_impl.scratch_arena, stream,
                                           d_ab, ab.count, ab.lp, ab.mode_p, ab.dim_p,
                                           d_ob, ob.count, ob.max_nprim,
                                           ob.l_hi, ob.mode_hi, ob.l_lo, ob.mode_lo, ob.dim_cd,
                                           is_xs_xx, scr_mode, abs_ps, scr_thresh,
                                           aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
                                           rsh, prescale, tables_view, n2, n3, d_dst)) {
                            } else if (L <= 4) {
                                const dim3 block(16u, 8u);
                                const unsigned int gx =
                                    static_cast<unsigned int>((ob.count + 15) / 16);
                                const unsigned int gy = std::min<unsigned int>(
                                    65535u, static_cast<unsigned int>((ab.count + 7) / 8));
                                df_3c_d0_low_l_2d_kernel<<<dim3(gx, gy), block, 0, stream>>>(
                                    d_ab, ab.count, d_ob, ob.count, is_xs_xx,
                                    scr_mode, abs_ps, scr_thresh,
                                    aux_cache.d_shells.data(),
                                    aux_cache.d_prim_pairs.data(),
                                    obs_cache.d_shells.data(),
                                    obs_cache.d_shell_pairs.data(),
                                    obs_cache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    n2, n3, d_dst);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            } else if (ab.lp <= 4 && ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10 &&
                                       ob.dim_cd <= 64 &&
                                       e_cd_sz <= kDfHermiteMaxECdDoubles) {
                                const bool use_compact =
                                    (e_cd_sz <= 512 && L <= 6 &&
                                     e_cd_sz + 8 * gpu_num_hermite(L) <= kDfHermiteCompactPoolDoubles);
                                auto launch_hermite = [&](auto pool_tag) {
                                    constexpr int kPool = decltype(pool_tag)::value;
                                    auto launch_cfg = [&](auto ntx_tag, auto cpt_tag, auto maxr_tag) {
                                        constexpr int kNtx = decltype(ntx_tag)::value;
                                        constexpr int kCpt = decltype(cpt_tag)::value;
                                        constexpr int kMaxR = decltype(maxr_tag)::value;
                                        constexpr int kMaxM = (kDfHermiteThreads / kNtx) * kMaxR;
                                        const int tile_p =
                                            std::clamp(kMaxM / std::max(1, ab.dim_p), 1, 32);
                                        const unsigned int gx = static_cast<unsigned int>(ob.count);
                                        const unsigned int gy = std::min<unsigned int>(
                                            65535u,
                                            static_cast<unsigned int>(
                                                (ab.count + tile_p - 1) / tile_p));
                                        df_3c_d0_hermite_tiled_kernel<kPool, kNtx, kCpt, kMaxR><<<
                                            dim3(gx, gy), kDfHermiteThreads, 0, stream>>>(
                                            d_ab, ab.count, d_ob, ob.count, tile_p, is_xs_xx,
                                            ab.lp, ab.mode_p,
                                            ob.l_hi, ob.mode_hi, ob.l_lo, ob.mode_lo,
                                            scr_mode, abs_ps, scr_thresh,
                                            aux_cache.d_shells.data(),
                                            aux_cache.d_prim_pairs.data(),
                                            obs_cache.d_shells.data(),
                                            obs_cache.d_shell_pairs.data(),
                                            obs_cache.d_prim_pairs.data(),
                                            obs_e_offsets, obs_e_tilde,
                                            rsh, prescale, tables_view,
                                            n2, n3, d_dst);
                                    };
                                    if (ob.dim_cd <= 4) {
                                        launch_cfg(
                                            std::integral_constant<int, 4>{},
                                            std::integral_constant<int, 1>{},
                                            std::integral_constant<int, 8>{});
                                    } else if (ob.dim_cd <= 16) {
                                        launch_cfg(
                                            std::integral_constant<int, 8>{},
                                            std::integral_constant<int, 2>{},
                                            std::integral_constant<int, 10>{});
                                    } else if (ob.dim_cd <= 32) {
                                        launch_cfg(
                                            std::integral_constant<int, 16>{},
                                            std::integral_constant<int, 2>{},
                                            std::integral_constant<int, 10>{});
                                    } else {
                                        launch_cfg(
                                            std::integral_constant<int, 16>{},
                                            std::integral_constant<int, 4>{},
                                            std::integral_constant<int, 6>{});
                                    }
                                };
                                if (use_compact) {
                                    launch_hermite(
                                        std::integral_constant<int, kDfHermiteCompactPoolDoubles>{});
                                } else {
                                    launch_hermite(
                                        std::integral_constant<int, kDfHermitePoolDoubles>{});
                                }
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            } else {
                                const std::size_t n_pairs =
                                    static_cast<std::size_t>(ob.count) *
                                    static_cast<std::size_t>(ab.count);
                                const int ncart3 = gpu_ncart(ab.lp) * ob.ncart_cd;
                                unsigned int grid = static_cast<unsigned int>(
                                    std::min<std::size_t>(n_pairs, max_high_l_blocks));
                                std::size_t stride = 0;
                                if (ncart3 > 1536) {
                                    stride = static_cast<std::size_t>(ncart3);
                                    const unsigned int mem_cap = static_cast<unsigned int>(
                                        std::max<std::size_t>(
                                            1u, kMaxDfDeviceDoubles / (2u * stride)));
                                    grid = std::min(grid, mem_cap);
                                    const std::size_t need =
                                        static_cast<std::size_t>(grid) * stride;
                                    if (need > alloc_high_elems) {
                                        d_high_cart = scratch.alloc<double>(need);
                                        d_high_xform = scratch.alloc<double>(need);
                                        alloc_high_elems = need;
                                    }
                                }
                                df_3c_d0_high_l_2d_kernel<<<
                                    grid, kDfTier2Threads, 0, stream>>>(
                                    d_ab, ab.count, d_ob, ob.count, is_xs_xx,
                                    scr_mode, abs_ps, scr_thresh,
                                    aux_cache.d_shells.data(),
                                    aux_cache.d_prim_pairs.data(),
                                    obs_cache.d_shells.data(),
                                    obs_cache.d_shell_pairs.data(),
                                    obs_cache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    n2, n3,
                                    d_high_cart, d_high_xform, stride,
                                    d_dst);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    }

                    if (use_post_sym_planes) {
                        const int n_obs_i = static_cast<int>(n2);
                        const int n_aux_i = static_cast<int>(chunk_n1);
                        const int n_tiles = (n_obs_i + 31) / 32;
                        const unsigned int n_tri_tiles =
                            static_cast<unsigned int>(n_tiles * (n_tiles + 1) / 2);
                        const unsigned int gy_sym = std::min<unsigned int>(
                            65535u, static_cast<unsigned int>(n_aux_i));
                        if (n_tri_tiles > 0u && gy_sym > 0u) {
                            df_3c_symmetrize_lower_to_upper_kernel<<<
                                dim3(n_tri_tiles, gy_sym), dim3(32u, 8u), 0, stream>>>(
                                d_dst, n_obs_i, n_aux_i, n_tiles);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        } else {
            tier1_tasks.clear();
            tier2_tasks.clear();
            int max_tier2_ncart3 = 0;

            for (int o1 = obs1_beg; o1 < obs1_end; ++o1) {
                const auto io1 = static_cast<std::size_t>(o1);
                const int r_o1 = static_cast<int>(obs_sh2bf[io1] - bf_obs1_base);
                const bool o1_in_ov = use_pair_sym && (o1 >= ov_begin && o1 < ov_end);

                for (int o2 = obs2_beg; o2 < obs2_end; ++o2) {
                    const bool both_in_ov = o1_in_ov && (o2 >= ov_begin && o2 < ov_end);
                    if (both_in_ov && o2 > o1) continue;

                    const int p_hi = std::max(o1, o2);
                    const int p_lo = std::min(o1, o2);
                    const std::size_t tri =
                        static_cast<std::size_t>(p_hi) *
                            (static_cast<std::size_t>(p_hi) + 1u) / 2u +
                        static_cast<std::size_t>(p_lo);
                    const int pair_idx = obs_cache.host_tri_to_pair_idx[tri];
                    if (pair_idx < 0) continue;

                    double obs_est = 0.0;
                    if (use_ln_scr) {
                        obs_est = estimate_pair_ln_scr(
                            obs_host_shells[io1],
                            obs_host_shells[static_cast<std::size_t>(o2)],
                            scr_method);
                        if (obs_est < ln_cut) continue;
                    }

                    const auto io2 = static_cast<std::size_t>(o2);
                    const int r_o2 = static_cast<int>(obs_sh2bf[io2] - bf_obs2_base);
                    const int mirror_o1 =
                        (both_in_ov && o1 != o2)
                            ? static_cast<int>(obs_sh2bf[io2] - bf_obs1_base)
                            : -1;
                    const int mirror_o2 =
                        (both_in_ov && o1 != o2)
                            ? static_cast<int>(obs_sh2bf[io1] - bf_obs2_base)
                            : -1;
                    const std::uint8_t swapped = (o1 < o2) ? 1u : 0u;

                    const int l_hi = obs_host_shells[static_cast<std::size_t>(p_hi)].contr[0].l;
                    const int l_lo = obs_host_shells[static_cast<std::size_t>(p_lo)].contr[0].l;
                    const int nc_obs = gpu_ncart(l_hi) * gpu_ncart(l_lo);

                    for (int sa = aux_beg; sa < aux_end; ++sa) {
                        const auto ia = static_cast<std::size_t>(sa);
                        const auto& sp = aux_cache.host_shells[ia];
                        if (sp.nprim_pairs <= 0) continue;

                        if (eff_cutoff > 0.0) {
                            if (sb != nullptr) {
                                if (deriv == 1) {
                                    if (sb->has_aux() && sb->has_deriv1() &&
                                        sb->has_aux_deriv1() &&
                                        sb->max_triplet_bound_d1(sa, o1, o2) * abs_ps <
                                            eff_cutoff) {
                                        continue;
                                    }
                                } else if (deriv == 2) {
                                    if (sb->has_aux() && sb->has_deriv2() &&
                                        sb->has_aux_deriv2() &&
                                        sb->max_triplet_bound_d2(sa, o1, o2) * abs_ps <
                                            eff_cutoff) {
                                        continue;
                                    }
                                }
                            } else if (use_ln_scr) {
                                const double ae =
                                    aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)];
                                if (!pass_ln_pair(ae, obs_est, ln_cut)) continue;
                            }
                        }

                        const int r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
                        Df3cTask t{};
                        t.aux_sh = sa;
                        t.obs_pair_idx = pair_idx;
                        t.r1 = is_xs_xx ? r_aux : r_o1;
                        t.r2 = is_xs_xx ? r_o1 : r_o2;
                        t.r3 = is_xs_xx ? r_o2 : r_aux;
                        t.mirror_r_o1 = mirror_o1;
                        t.mirror_r_o2 = mirror_o2;
                        t.swapped_obs = swapped;

                        const int l_tot = sp.l + l_hi + l_lo;
                        const int tier1_limit = (deriv == 1) ? 2 : 1;
                        if (l_tot <= tier1_limit) {
                            tier1_tasks.push_back(t);
                        } else {
                            tier2_tasks.push_back(t);
                            max_tier2_ncart3 =
                                std::max(max_tier2_ncart3, gpu_ncart(sp.l) * nc_obs);
                        }
                    }
                }
            }

            const std::size_t n_t1 = tier1_tasks.size();
            const std::size_t n_t2 = tier2_tasks.size();
            if (n_t1 + n_t2 > 0) {
                GpuScratchScope scratch(ws_impl.scratch_arena, stream);
                std::vector<Df3cTask> all_tasks;
                all_tasks.reserve(n_t1 + n_t2);
                all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
                all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
                ws_impl.d_df_3c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

                if (deriv == 1) {
                    if (n_t1 > 0) {
                        constexpr unsigned int kThreads = 128;
                        const unsigned int grid =
                            static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                        df_3c_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            ws_impl.d_df_3c_tasks.data(),
                            static_cast<int>(n_t1),
                            is_xs_xx,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            n2, n3, chunk_vol, d_dst);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int max_d1_blocks = static_cast<unsigned int>(
                            std::max(1, 16 * ws_impl.multi_processor_count));
                        unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_d1_blocks);
                        std::size_t stride = 0;
                        double* d_cart = nullptr;
                        double* d_xform = nullptr;
                        if (max_tier2_ncart3 > 512) {
                            stride = static_cast<std::size_t>(max_tier2_ncart3);
                            const unsigned int mem_cap = static_cast<unsigned int>(
                                std::max<std::size_t>(
                                    1u, kMaxDfDeviceDoubles / (7u * stride)));
                            grid = std::min(grid, mem_cap);
                            d_cart = scratch.alloc<double>(grid * 6u * stride);
                            d_xform = scratch.alloc<double>(grid * stride);
                        }
                        df_3c_d1_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                            ws_impl.d_df_3c_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            is_xs_xx,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            n2, n3, chunk_vol,
                            d_cart, d_xform, stride,
                            d_dst);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                } else {
                    if (n_t1 > 0) {
                        constexpr unsigned int kThreads = 128;
                        const unsigned int grid =
                            static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                        df_3c_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            ws_impl.d_df_3c_tasks.data(),
                            static_cast<int>(n_t1),
                            is_xs_xx,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            n2, n3, chunk_vol, d_dst);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int grid = std::min(
                            static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        std::size_t stride = 0;
                        double* d_cart = nullptr;
                        double* d_xform = nullptr;
                        if (max_tier2_ncart3 > kSmallCartCapD2) {
                            stride = static_cast<std::size_t>(max_tier2_ncart3);
                            d_cart = scratch.alloc<double>(grid * 21u * stride);
                            d_xform = scratch.alloc<double>(grid * stride);
                        }
                        df_3c_d2_tier2_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                            ws_impl.d_df_3c_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            is_xs_xx,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            n2, n3, chunk_vol,
                            d_cart, d_xform, stride,
                            d_dst);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (!out_is_device) {
            const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n23;
            if (single_pass) {
                ws_impl.d_df_out.download(out_or_d_out, chunk_total, stream);
            } else {
                for (std::size_t set = 0; set < nsets; ++set) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + set * vol + r1_dst_off,
                        ws_impl.d_df_out.data() + set * chunk_vol,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_s1 = next_s1;
    }
}

void eval_df3c_block_d0_strip_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb,
    double eff_cutoff,
    const double* host_c_shell_l1,
    const double* dev_c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    double* d_3c_strip,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const std::size_t strip_naux = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t total_elems = strip_naux * nbf * nbf;
    if (total_elems == 0) return;

    LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_3c_strip, 0, total_elems * sizeof(double), stream));

    auto& aux_cache = ws_impl.aux_cache_a;
    auto& obs_cache = ws_impl.basis_cache;
    if (obs_cache.host_shell_pairs.empty()) return;

    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const bool has_sb_d0 =
        use_sb && (eff_cutoff > 0.0) && (sb != nullptr) && sb->has_aux();
    const bool have_dev_l1 = has_sb_d0 && (host_c_shell_l1 == nullptr) && (dev_c_shell_l1 != nullptr);
    const GpuD0ScreenMode scr_mode =
        has_sb_d0 ? GpuD0ScreenMode::schwarz : GpuD0ScreenMode::none;
    const double scr_thresh = has_sb_d0 ? eff_cutoff : 0.0;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();
    const std::size_t bf_aux_base = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    struct AuxBucketInfo {
        int lp = 0;
        GpuAxisMode mode_p = GpuAxisMode::xl_cartesian;
        int dim_p = 1;
        int offset = 0;
        int count = 0;
        double max_scr = 0.0;
    };
    std::array<std::vector<Df3cAuxCandD0>, 32> aux_bkt_vecs;
    for (int sa = aux_sh_begin; sa < aux_sh_end; ++sa) {
        const auto ia = static_cast<std::size_t>(sa);
        const auto& sp = aux_cache.host_shells[ia];
        if (sp.nprim_pairs <= 0) continue;

        double sv = 0.0;
        if (has_sb_d0) {
            sv = sb->aux_schwarz_norm(sa);
            if (!(sv * abs_ps > 0.0)) continue;
        }
        Df3cAuxCandD0 ac{};
        ac.aux_sh = sa;
        ac.r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
        ac.scr_val = sv;
        const int b_id = sp.l * 4 + static_cast<int>(sp.axis_mode);
        aux_bkt_vecs[static_cast<std::size_t>(b_id)].push_back(ac);
    }

    std::vector<AuxBucketInfo> active_aux_bkts;
    std::vector<Df3cAuxCandD0> flat_aux_cands;
    flat_aux_cands.reserve(static_cast<std::size_t>(aux_sh_end - aux_sh_begin));
    for (int b_id = 0; b_id < 32; ++b_id) {
        auto& vec = aux_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (vec.empty()) continue;
        if (has_sb_d0 && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const Df3cAuxCandD0& a, const Df3cAuxCandD0& b) noexcept {
                    return a.scr_val > b.scr_val;
                });
        }
        const int lp = b_id / 4;
        const auto mode_p = static_cast<GpuAxisMode>(b_id % 4);
        AuxBucketInfo info{};
        info.lp = lp;
        info.mode_p = mode_p;
        info.dim_p = gpu_axis_output_dim(lp, mode_p);
        info.offset = static_cast<int>(flat_aux_cands.size());
        info.count = static_cast<int>(vec.size());
        info.max_scr = vec.front().scr_val;
        flat_aux_cands.insert(flat_aux_cands.end(), vec.begin(), vec.end());
        active_aux_bkts.push_back(info);
    }
    if (flat_aux_cands.empty()) return;

    struct ObsBucketInfo {
        int l_hi = 0;
        GpuAxisMode mode_hi = GpuAxisMode::xl_cartesian;
        int l_lo = 0;
        GpuAxisMode mode_lo = GpuAxisMode::xl_cartesian;
        int dim_cd = 1;
        int ncart_cd = 1;
        int offset = 0;
        int count = 0;
        int max_nprim = 0;
        double max_scr = 0.0;
    };
    std::vector<std::vector<Df3cObsPairCandD0>> obs_bkt_vecs(784);
    std::vector<int> non_empty_obs_ids;
    non_empty_obs_ids.reserve(32);

    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        if (kp.nprim_pairs <= 0) continue;
        const int o1 = kp.i;
        const int o2 = kp.j;
        const auto io1 = static_cast<std::size_t>(o1);
        const auto io2 = static_cast<std::size_t>(o2);

        double c_fac = 1.0;
        if (host_c_shell_l1 != nullptr) {
            c_fac = std::max(host_c_shell_l1[io1], host_c_shell_l1[io2]);
            if (!(c_fac > 0.0)) continue;
        }
        double sv = 0.0;
        if (has_sb_d0) {
            sv = sb->schwarz_norm(o1, o2) * sb_scale * c_fac;
            if (!(sv > 0.0)) continue;
        }

        const auto& s_hi = obs_cache.host_shells[io1];
        const auto& s_lo = obs_cache.host_shells[io2];
        Df3cObsPairCandD0 oc{};
        oc.obs_pair_idx = pair_idx;
        oc.r_o1 = static_cast<int>(obs_sh2bf[io1]);
        oc.r_o2 = static_cast<int>(obs_sh2bf[io2]);
        oc.mirror_r_o1 = (o1 != o2) ? oc.r_o2 : -1;
        oc.mirror_r_o2 = (o1 != o2) ? oc.r_o1 : -1;
        oc.swapped_obs = 0u;
        oc.scr_val = sv;

        const int key_hi = s_hi.l * 4 + static_cast<int>(s_hi.axis_mode);
        const int key_lo = s_lo.l * 4 + static_cast<int>(s_lo.axis_mode);
        const int b_id = key_hi * 28 + key_lo;
        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (vec.empty()) non_empty_obs_ids.push_back(b_id);
        vec.push_back(oc);
    }
    if (non_empty_obs_ids.empty()) return;

    std::sort(non_empty_obs_ids.begin(), non_empty_obs_ids.end());
    std::vector<ObsBucketInfo> active_obs_bkts;
    active_obs_bkts.reserve(non_empty_obs_ids.size());
    std::vector<Df3cObsPairCandD0> flat_obs_cands;

    for (const int b_id : non_empty_obs_ids) {
        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (has_sb_d0 && !have_dev_l1 && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const Df3cObsPairCandD0& a, const Df3cObsPairCandD0& b) noexcept {
                    return a.scr_val > b.scr_val;
                });
        }
        const int key_hi = b_id / 28;
        const int key_lo = b_id % 28;
        const int l_hi = key_hi / 4;
        const auto mode_hi = static_cast<GpuAxisMode>(key_hi % 4);
        const int l_lo = key_lo / 4;
        const auto mode_lo = static_cast<GpuAxisMode>(key_lo % 4);

        ObsBucketInfo info{};
        info.l_hi = l_hi;
        info.mode_hi = mode_hi;
        info.l_lo = l_lo;
        info.mode_lo = mode_lo;
        info.dim_cd =
            gpu_axis_output_dim(l_hi, mode_hi) * gpu_axis_output_dim(l_lo, mode_lo);
        info.ncart_cd = gpu_ncart(l_hi) * gpu_ncart(l_lo);
        info.offset = static_cast<int>(flat_obs_cands.size());
        info.count = static_cast<int>(vec.size());
        int max_np = 0;
        for (const auto& item : vec) {
            const int np =
                obs_cache.host_shell_pairs[static_cast<std::size_t>(item.obs_pair_idx)].nprim_pairs;
            if (np > max_np) max_np = np;
        }
        info.max_nprim = max_np;
        info.max_scr = have_dev_l1 ? std::numeric_limits<double>::infinity() : vec.front().scr_val;
        flat_obs_cands.insert(flat_obs_cands.end(), vec.begin(), vec.end());
        active_obs_bkts.push_back(info);
    }

    const GpuMathTablesView tables_view = *ws_impl.tables;
    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    Df3cAuxCandD0* d_aux_cands = scratch.alloc<Df3cAuxCandD0>(flat_aux_cands.size());
    Df3cObsPairCandD0* d_obs_cands = scratch.alloc<Df3cObsPairCandD0>(flat_obs_cands.size());
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_aux_cands, flat_aux_cands.data(),
        flat_aux_cands.size() * sizeof(Df3cAuxCandD0),
        cudaMemcpyHostToDevice, stream));
    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
        d_obs_cands, flat_obs_cands.data(),
        flat_obs_cands.size() * sizeof(Df3cObsPairCandD0),
        cudaMemcpyHostToDevice, stream));

    if (have_dev_l1) {
        const unsigned int n_obs_u = static_cast<unsigned int>(flat_obs_cands.size());
        const unsigned int grid = (n_obs_u + 127u) / 128u;
        df_3c_scale_obs_cands_by_mo_l1_kernel<<<grid, 128u, 0, stream>>>(
            d_obs_cands, static_cast<int>(n_obs_u),
            obs_cache.d_shell_pairs.data(), dev_c_shell_l1);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    bool need_obs_e_cache = false;
    for (const auto& ab : active_aux_bkts) {
        for (const auto& ob : active_obs_bkts) {
            if (!have_dev_l1 &&
                !pass_d0_pair_screen_device(scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                continue;
            }
            const int l_cd = ob.l_hi + ob.l_lo;
            const int L = ab.lp + l_cd;
            if (L >= 1 && l_cd >= 1 && ab.lp <= 4 &&
                ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10) {
                need_obs_e_cache = true;
                break;
            }
        }
        if (need_obs_e_cache) break;
    }
    const bool have_obs_e_cache =
        need_obs_e_cache && obs_cache.ensure_e_tilde_cache(tables_view, stream);
    const std::int64_t* obs_e_offsets =
        have_obs_e_cache ? obs_cache.d_pair_e_offsets.data() : nullptr;
    const double* obs_e_tilde =
        have_obs_e_cache ? obs_cache.d_e_tilde.data() : nullptr;

    const unsigned int max_high_l_blocks = static_cast<unsigned int>(
        std::max(1, 32 * ws_impl.multi_processor_count));
    double* d_high_cart = nullptr;
    double* d_high_xform = nullptr;
    std::size_t alloc_high_elems = 0;

    for (const auto& ab : active_aux_bkts) {
        for (const auto& ob : active_obs_bkts) {
            if (!have_dev_l1 &&
                !pass_d0_pair_screen_device(scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                continue;
            }

            const Df3cAuxCandD0* d_ab = d_aux_cands + ab.offset;
            const Df3cObsPairCandD0* d_ob = d_obs_cands + ob.offset;
            const int l_cd = ob.l_hi + ob.l_lo;
            const int L = ab.lp + l_cd;
            const int e_cd_sz = gpu_num_hermite(l_cd) * ob.dim_cd;

            if (L == 0) {
                const dim3 block(16u, 8u);
                const unsigned int gx = static_cast<unsigned int>((ob.count + 15) / 16);
                const unsigned int gy = std::min<unsigned int>(
                    65535u, static_cast<unsigned int>((ab.count + 7) / 8));
                const bool pure_unit_coul =
                    (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
                if (pure_unit_coul) {
                    df_3c_d0_sss_2d_kernel<true><<<dim3(gx, gy), block, 0, stream>>>(
                        d_ab, ab.count, d_ob, ob.count, /*aux_on_bra=*/true,
                        scr_mode, abs_ps, scr_thresh,
                        aux_cache.d_shells.data(),
                        aux_cache.d_md_prim_pairs.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_md_prim_pairs.data(),
                        rsh, prescale, tables_view.boys_grid_cheb, nbf, nbf, d_3c_strip);
                } else {
                    df_3c_d0_sss_2d_kernel<false><<<dim3(gx, gy), block, 0, stream>>>(
                        d_ab, ab.count, d_ob, ob.count, /*aux_on_bra=*/true,
                        scr_mode, abs_ps, scr_thresh,
                        aux_cache.d_shells.data(),
                        aux_cache.d_md_prim_pairs.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_md_prim_pairs.data(),
                        rsh, prescale, tables_view.boys_grid_cheb, nbf, nbf, d_3c_strip);
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (try_launch_df_3c_d0_fast_md(
                           ws_impl.scratch_arena, stream,
                           d_ab, ab.count, ab.lp, ab.mode_p, ab.dim_p,
                           d_ob, ob.count, ob.max_nprim,
                           ob.l_hi, ob.mode_hi, ob.l_lo, ob.mode_lo, ob.dim_cd,
                           /*aux_on_bra=*/true, scr_mode, abs_ps, scr_thresh,
                           aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
                           rsh, prescale, tables_view, nbf, nbf, d_3c_strip)) {
            } else if (L <= 4) {
                const dim3 block(16u, 8u);
                const unsigned int gx = static_cast<unsigned int>((ob.count + 15) / 16);
                const unsigned int gy = std::min<unsigned int>(
                    65535u, static_cast<unsigned int>((ab.count + 7) / 8));
                df_3c_d0_low_l_2d_kernel<<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab.count, d_ob, ob.count, /*aux_on_bra=*/true,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view, nbf, nbf, d_3c_strip);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (ab.lp <= 4 && ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10 &&
                       ob.dim_cd <= 64 && e_cd_sz <= kDfHermiteMaxECdDoubles) {
                const bool use_compact =
                    (e_cd_sz <= 512 && L <= 6 &&
                     e_cd_sz + 8 * gpu_num_hermite(L) <= kDfHermiteCompactPoolDoubles);
                auto launch_hermite = [&](auto pool_tag) {
                    constexpr int kPool = decltype(pool_tag)::value;
                    auto launch_cfg = [&](auto ntx_tag, auto cpt_tag, auto maxr_tag) {
                        constexpr int kNtx = decltype(ntx_tag)::value;
                        constexpr int kCpt = decltype(cpt_tag)::value;
                        constexpr int kMaxR = decltype(maxr_tag)::value;
                        constexpr int kMaxM = (kDfHermiteThreads / kNtx) * kMaxR;
                        const int tile_p =
                            std::clamp(kMaxM / std::max(1, ab.dim_p), 1, 32);
                        const unsigned int gx = static_cast<unsigned int>(ob.count);
                        const unsigned int gy = std::min<unsigned int>(
                            65535u,
                            static_cast<unsigned int>((ab.count + tile_p - 1) / tile_p));
                        df_3c_d0_hermite_tiled_kernel<kPool, kNtx, kCpt, kMaxR><<<
                            dim3(gx, gy), kDfHermiteThreads, 0, stream>>>(
                            d_ab, ab.count, d_ob, ob.count, tile_p, /*aux_on_bra=*/true,
                            ab.lp, ab.mode_p,
                            ob.l_hi, ob.mode_hi, ob.l_lo, ob.mode_lo,
                            scr_mode, abs_ps, scr_thresh,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            obs_e_offsets, obs_e_tilde,
                            rsh, prescale, tables_view,
                            nbf, nbf, d_3c_strip);
                    };
                    if (ob.dim_cd <= 4) {
                        launch_cfg(
                            std::integral_constant<int, 4>{},
                            std::integral_constant<int, 1>{},
                            std::integral_constant<int, 8>{});
                    } else if (ob.dim_cd <= 16) {
                        launch_cfg(
                            std::integral_constant<int, 8>{},
                            std::integral_constant<int, 2>{},
                            std::integral_constant<int, 10>{});
                    } else if (ob.dim_cd <= 32) {
                        launch_cfg(
                            std::integral_constant<int, 16>{},
                            std::integral_constant<int, 2>{},
                            std::integral_constant<int, 10>{});
                    } else {
                        launch_cfg(
                            std::integral_constant<int, 16>{},
                            std::integral_constant<int, 4>{},
                            std::integral_constant<int, 6>{});
                    }
                };
                if (use_compact) {
                    launch_hermite(
                        std::integral_constant<int, kDfHermiteCompactPoolDoubles>{});
                } else {
                    launch_hermite(
                        std::integral_constant<int, kDfHermitePoolDoubles>{});
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else {
                const std::size_t n_pairs =
                    static_cast<std::size_t>(ob.count) * static_cast<std::size_t>(ab.count);
                const int ncart3 = gpu_ncart(ab.lp) * ob.ncart_cd;
                unsigned int grid = static_cast<unsigned int>(
                    std::min<std::size_t>(n_pairs, max_high_l_blocks));
                std::size_t stride = 0;
                if (ncart3 > 1536) {
                    stride = static_cast<std::size_t>(ncart3);
                    const unsigned int mem_cap = static_cast<unsigned int>(
                        std::max<std::size_t>(1u, kMaxDfDeviceDoubles / (2u * stride)));
                    grid = std::min(grid, mem_cap);
                    const std::size_t need = static_cast<std::size_t>(grid) * stride;
                    if (need > alloc_high_elems) {
                        d_high_cart = scratch.alloc<double>(need);
                        d_high_xform = scratch.alloc<double>(need);
                        alloc_high_elems = need;
                    }
                }
                df_3c_d0_high_l_2d_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                    d_ab, ab.count, d_ob, ob.count, /*aux_on_bra=*/true,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    nbf, nbf,
                    d_high_cart, d_high_xform, stride,
                    d_3c_strip);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
}

}  // namespace detail

void compute_matrix(
    const Evaluator& ev,
    double* out,
    Workspace& ws)
{
    (void)ev.nshellsets();
    compute_matrix_block(
        ev,
        0, ev.bra_basis().nshells(),
        0, ev.ket_basis().nshells(),
        out, ws, -1.0);
}

void compute_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (ev.braket() != BraKet::x_x && ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_matrix_block: cutoff must be finite");
    }
    if (ev.braket() == BraKet::x_x) {
        detail::compute_one_body_matrix_block(
            ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, ws);
        return;
    }
    detail::rys_or_general_compute2c_block_gpu(
        ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

void compute3c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute3c_block_gpu(
        ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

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

    if (out_len > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        std::fill_n(out_buf, out_len, 0.0);
    }
    if (naux > 0 && D_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D_aux buffer");
    }
    if (dnorms != nullptr &&
        (dnorms->nshells != aux_basis.nshells() || dnorms->nbf != naux)) {
        throw std::invalid_argument(std::string(caller) + ": dnorms dimension mismatch");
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
                    norms->pair_l1[static_cast<std::size_t>(p * nsh + q)];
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
    ws_impl.d_df_2c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);
    ws_impl.d_D.upload(D_aux, naux2, stream);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    if (required_deriv == 1) {
        ws_impl.d_grad.zero(out_len, stream);
        if (n_t1 > 0) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
            detail::df_2c_contract_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_df_2c_tasks.data(),
                static_cast<int>(n_t1),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                naux, rsh, prescale, tables_view,
                ws_impl.d_grad.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const unsigned int grid = std::min(
                static_cast<unsigned int>(n_t2), max_blocks);
            detail::df_2c_contract_d1_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                ws_impl.d_df_2c_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                naux, rsh, prescale, tables_view,
                ws_impl.d_grad.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        ws_impl.d_grad.download(out_buf, out_len, stream);
    } else {
        ws_impl.d_hess.zero(out_len, stream);
        if (n_t1 > 0) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
            detail::df_2c_contract_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_df_2c_tasks.data(),
                static_cast<int>(n_t1),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                naux, ncoords, rsh, prescale, tables_view,
                ws_impl.d_hess.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const unsigned int grid = std::min(
                static_cast<unsigned int>(n_t2), max_blocks);
            detail::df_2c_contract_d2_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                ws_impl.d_df_2c_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                naux, ncoords, rsh, prescale, tables_view,
                ws_impl.d_hess.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        ws_impl.d_hess.download(out_buf, out_len, stream);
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
