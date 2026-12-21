// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 12 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`) multi-density batch
// RI-J and MO half-transformation contractions:
//   - `gpu::contract_3c_to_aux_batch`
//   - `gpu::contract_3c_from_aux_batch`
//   - `gpu::contract_3c_half_transform`
//   - `gpu::contract_3c_half_transform_aux_range`

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "df_batch_half_kernels.cuh"
#include "ao_transform.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "linalg.cuh"
#include "md_block_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// ---------------------------------------------------------------------------
// 1. `contract_3c_to_aux_batch` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 ("1 Warp = 1 Density", `sub_nd <= 4`):
//    Static shared memory = 41,096 B (`40.13 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_to_aux_batch_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux_batch)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w_cart_all[kMaxDf3cBatchSubSize * 36];
    double w_tmp[36];
    contract_3c_to_aux_batch_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_D_batch, sub_nd, nbf, naux, rsh, prescale, tables,
        w_cart_all, w_tmp, d_v_aux_batch);
}

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_to_aux_batch_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux_batch)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w_cart[kMaxDf3cBatchSubSize][784];
    __shared__ double s_xform_tmp[784];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ const double* s_w_ptr;
    __shared__ int s_total_roots;
    __shared__ unsigned int s_active_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const std::size_t nbf2 = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        if (tid == 0) s_active_mask = 0u;
        __syncthreads();

        for (int d = 0; d < sub_nd; ++d) {
            const double* d_D = d_D_batch + static_cast<std::size_t>(d) * nbf2;
            for (int idx = tid; idx < total_obs_dim; idx += kDf3cBatchThreads) {
                const int a = idx / dim_lo;
                const int b = idx % dim_lo;
                const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                s_w_cart[d][idx] = same_obs
                    ? d_D[mu * nbf + nu]
                    : (d_D[mu * nbf + nu] + d_D[nu * nbf + mu]);
            }
            __syncthreads();

            if (tid == 0) {
                s_w_ptr = transform_2c_weight_transpose_serial_device(
                    l_hi, l_lo,
                    static_cast<GpuAxisMode>(s_hi.axis_mode),
                    static_cast<GpuAxisMode>(s_lo.axis_mode),
                    prescale, *tables.fused_xform,
                    s_w_cart[d], s_xform_tmp);
            }
            __syncthreads();

            if (s_w_ptr != s_w_cart[d]) {
                for (int k = tid; k < ncart_obs; k += kDf3cBatchThreads) {
                    s_w_cart[d][k] = s_xform_tmp[k];
                }
                __syncthreads();
            }

            if (tid == 0) {
                for (int k = 0; k < ncart_obs; ++k) {
                    if (s_w_cart[d][k] != 0.0) {
                        s_active_mask |= (1u << d);
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const unsigned int active_mask = s_active_mask;
        if (active_mask == 0u) continue;

        const bool warp_active =
            (warp_id < sub_nd) && ((active_mask & (1u << warp_id)) != 0u);
        double u_loc[36];
        if (warp_active) {
            for (int ia = 0; ia < np; ++ia) u_loc[ia] = 0.0;
        }

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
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

                if (tid == 0) {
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

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    if (warp_active) {
                        const double* w_d = s_w_cart[warp_id];
                        for (int bc = lane_id; bc < ncart_obs; bc += 32) {
                            const double w = w_d[bc];
                            if (w == 0.0) continue;
                            const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
                            const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
                            const int off_x = cl.lx * s_l + ch.lx * s_k;
                            const int off_y = cl.ly * s_l + ch.ly * s_k;
                            const int off_z = cl.lz * s_l + ch.lz * s_k;
                            for (int ia = 0; ia < np; ++ia) {
                                const GpuCcaComp cp = gpu_cca_component(lp, ia);
                                const double v =
                                    vrr_x[off_x + cp.lx] *
                                    vrr_y[off_y + cp.ly] *
                                    vrr_z[off_z + cp.lz];
                                u_loc[ia] = std::fma(w, v, u_loc[ia]);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (warp_active) {
            double* u_cart_d = s_xform_tmp + warp_id * 72;
            double* u_out_d = u_cart_d + 36;
            for (int ia = 0; ia < np; ++ia) {
                const double wsum = warp_reduce_sum_f64(u_loc[ia]);
                if (lane_id == 0) u_cart_d[ia] = wsum;
            }
            if (lane_id == 0) {
                transform_xl_axis_serial_device(
                    lp, static_cast<GpuAxisMode>(sp.axis_mode),
                    1, 1, 1.0, *tables.fused_xform, u_cart_d, u_out_d);
            }
        }
        __syncthreads();

        if (warp_active) {
            const double* u_out_d = s_xform_tmp + warp_id * 72 + 36;
            double* dst =
                d_v_aux_batch + static_cast<std::size_t>(warp_id) * naux +
                static_cast<std::size_t>(sp.bf_offset);
            for (int a = lane_id; a < sp.dim_out; a += 32) {
                gpu_atomic_add_f64(dst + a, u_out_d[a]);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_from_aux_batch` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 ("1 Warp = 1 Auxiliary Vector", `sub_nv <= 4`):
//    Static shared memory = 42,540 B (`41.54 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_from_aux_batch_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_batch)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double j_cart_all[kMaxDf3cBatchSubSize * 36];
    double j_tmp[36];
    contract_3c_from_aux_batch_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux_batch, sub_nv, nbf, naux, rsh, prescale, tables,
        j_cart_all, j_tmp, d_J_batch);
}

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_from_aux_batch_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_batch)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_j_cart[kMaxDf3cBatchSubSize][784];
    __shared__ double s_xform_tmp[784];
    __shared__ double s_c_cart[kMaxDf3cBatchSubSize][36];
    __shared__ double s_c_tmp[36];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ const double* s_j_blk;
    __shared__ int s_total_roots;
    __shared__ unsigned int s_active_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const std::size_t nbf2 = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        if (tid == 0) {
            unsigned int mask = 0u;
            for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
                (void)load_aux_shell_weight_cart_serial_device(
                    sp, d_c_aux_batch + static_cast<std::size_t>(v_idx) * naux,
                    1.0, *tables.fused_xform, s_c_tmp, s_c_cart[v_idx]);
                for (int ia = 0; ia < np; ++ia) {
                    if (s_c_cart[v_idx][ia] != 0.0) {
                        mask |= (1u << v_idx);
                        break;
                    }
                }
            }
            s_active_mask = mask;
        }
        __syncthreads();

        const unsigned int active_mask = s_active_mask;
        if (active_mask == 0u) continue;

        const bool warp_active =
            (warp_id < sub_nv) && ((active_mask & (1u << warp_id)) != 0u);
        if (warp_active) {
            for (int bc = lane_id; bc < ncart_obs; bc += 32) {
                s_j_cart[warp_id][bc] = 0.0;
            }
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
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

                if (tid == 0) {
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

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    if (warp_active) {
                        const double* c_v = s_c_cart[warp_id];
                        double* j_v = s_j_cart[warp_id];
                        for (int bc = lane_id; bc < ncart_obs; bc += 32) {
                            const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
                            const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
                            const int off_x = cl.lx * s_l + ch.lx * s_k;
                            const int off_y = cl.ly * s_l + ch.ly * s_k;
                            const int off_z = cl.lz * s_l + ch.lz * s_k;
                            double sum = 0.0;
                            for (int ia = 0; ia < np; ++ia) {
                                const double ca = c_v[ia];
                                if (ca == 0.0) continue;
                                const GpuCcaComp cp = gpu_cca_component(lp, ia);
                                const double v =
                                    vrr_x[off_x + cp.lx] *
                                    vrr_y[off_y + cp.ly] *
                                    vrr_z[off_z + cp.lz];
                                sum = std::fma(ca, v, sum);
                            }
                            j_v[bc] += sum;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
            if ((active_mask & (1u << v_idx)) == 0u) continue;
            if (tid == 0) {
                s_j_blk = transform_2c_axes_serial_device(
                    l_hi, l_lo,
                    static_cast<GpuAxisMode>(s_hi.axis_mode),
                    static_cast<GpuAxisMode>(s_lo.axis_mode),
                    prescale, *tables.fused_xform,
                    s_j_cart[v_idx], s_xform_tmp);
            }
            __syncthreads();

            const double* j_blk = s_j_blk;
            double* d_J = d_J_batch + static_cast<std::size_t>(v_idx) * nbf2;
            for (int idx = tid; idx < total_obs_dim; idx += kDf3cBatchThreads) {
                const int a = idx / dim_lo;
                const int b = idx % dim_lo;
                const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                const double val = j_blk[idx];
                gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
                if (!same_obs) {
                    gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
                }
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_3c_half_transform[_aux_range]` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 36,612 B (`35.75 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_half_transform_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_B_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double buf0[54];
    double buf1[54];
    contract_3c_half_transform_serial_device<64>(
        tasks[tid], aux_bf_base, aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_mo, nbf, sub_nmo, rsh, prescale, tables,
        buf0, buf1, d_B_out);
}

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_half_transform_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_B_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDf3cHalfSmallCartCap];
    __shared__ double s_small1[kDf3cHalfSmallCartCap];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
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

        const bool use_small = (ncart3 <= kDf3cHalfSmallCartCap);
        double* cart0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* cart1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = tid; idx < ncart3; idx += kDf3cBatchThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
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

                if (tid == 0) {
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

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    const int n_hilo = n_hi * n_lo;
                    for (int idx = tid; idx < ncart3; idx += kDf3cBatchThreads) {
                        const int ia = idx / n_hilo;
                        const int rem = idx % n_hilo;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        const double v =
                            vrr_x[cl.lx * s_l + ch.lx * s_k + cp.lx] *
                            vrr_y[cl.ly * s_l + ch.ly * s_k + cp.ly] *
                            vrr_z[cl.lz * s_l + ch.lz * s_k + cp.lz];
                        cart0[idx] += v;
                    }
                    __syncthreads();
                }
            }
        }

        // Cooperative 3-axis transformation `[np, n_hi, n_lo]` -> `[dim_p, dim_hi, dim_lo]`
        const double* cur = block_transform_3axis_scaled_device(
            lp, l_hi, l_lo,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform, cart0, cart1);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;

        const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        // Coalesced contraction along `m` (`0 <= m < sub_nmo`) for `mu in i`
        const std::size_t total_hi_work =
            static_cast<std::size_t>(dim_p * dim_hi) * sub_nmo;
        for (std::size_t idx = static_cast<std::size_t>(tid);
             idx < total_hi_work;
             idx += static_cast<std::size_t>(kDf3cBatchThreads)) {
            const std::size_t m = idx % sub_nmo;
            const std::size_t ab = idx / sub_nmo;
            const int a = static_cast<int>(ab / static_cast<std::size_t>(dim_hi));
            const int b = static_cast<int>(ab % static_cast<std::size_t>(dim_hi));
            const double* row_ab = cur + (a * dim_hi + b) * dim_lo;
            double sum = 0.0;
            for (int c = 0; c < dim_lo; ++c) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                sum = std::fma(row_ab[c], d_C_mo[nu * sub_nmo + m], sum);
            }
            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
            const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
            gpu_atomic_add_f64(d_B_out + (P_rel * nbf + mu) * sub_nmo + m, sum);
        }

        // Mirror contraction for `nu in j` when `kp.i != kp.j`
        if (!same_obs) {
            const std::size_t total_lo_work =
                static_cast<std::size_t>(dim_p * dim_lo) * sub_nmo;
            for (std::size_t idx = static_cast<std::size_t>(tid);
                 idx < total_lo_work;
                 idx += static_cast<std::size_t>(kDf3cBatchThreads)) {
                const std::size_t m = idx % sub_nmo;
                const std::size_t ac = idx / sub_nmo;
                const int a = static_cast<int>(ac / static_cast<std::size_t>(dim_lo));
                const int c = static_cast<int>(ac % static_cast<std::size_t>(dim_lo));
                double sum = 0.0;
                for (int b = 0; b < dim_hi; ++b) {
                    const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
                    sum = std::fma(
                        cur[(a * dim_hi + b) * dim_lo + c],
                        d_C_mo[mu * sub_nmo + m],
                        sum);
                }
                const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                gpu_atomic_add_f64(d_B_out + (P_rel * nbf + nu) * sub_nmo + m, sum);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. Phase Next: Asynchronous Device MO-Shell L1 Norm + McMurchie-Davidson
//    AO-Hermite J-Engine (`to_aux` & `from_aux`) for `lp, li, lj <= 4, L <= 10`
// ---------------------------------------------------------------------------
inline constexpr std::size_t kMaxDf3cStripDoubles = 32u << 20;   // 32M doubles (256 MB)
inline constexpr std::size_t kMaxJEngineHermDoubles = 16u << 20; // 16M doubles (128 MB)

struct Df3cJEngineObsCand {
    int obs_pair_idx = 0;
    int l_cd = 0;
    std::int64_t herm_offset = 0;
    double scr_val = 0.0;
};

struct Df3cJEngineAuxCand {
    int aux_sh = 0;
    int lp = 0;
    int p_beg = 0;
    int pad = 0;
    std::int64_t herm_offset = 0;
    double scr_val = 0.0;
};

struct Df3cJEngineLcdSlices {
    int off[10]{};  // slice `[off[l_cd], off[l_cd + 1])` for `0 <= l_cd <= 8`
};

struct Df3cJEngineLpSlices {
    int off[6]{};   // slice `[off[lp], off[lp + 1])` for `0 <= lp <= 4`
};

// Computes per-shell MO column L1 envelope asynchronously on GPU:
// `out_shell_l1[s] = max_{m < sub_nmo} sum_{a < dim_s} |d_C[(bf_s + a) * sub_nmo + m]|`.
__global__ void df_3c_compute_device_mo_shell_l1_kernel(
    int nshells,
    const GpuShellData* __restrict__ shells,
    const double* __restrict__ d_C,
    std::size_t sub_nmo,
    double* __restrict__ out_shell_l1)
{
    __shared__ double s_warp_max[4];
    const int s = static_cast<int>(blockIdx.x);
    if (s >= nshells) return;

    const GpuShellData sh = shells[s];
    const auto bf0 = static_cast<std::size_t>(sh.bf_offset);
    const int dim = sh.dim_out;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    double local_max = 0.0;
    for (std::size_t m = static_cast<std::size_t>(tid);
         m < sub_nmo;
         m += static_cast<std::size_t>(blockDim.x)) {
        double l1 = 0.0;
        for (int a = 0; a < dim; ++a) {
            l1 += std::fabs(gpu_ldg(d_C + (bf0 + static_cast<std::size_t>(a)) * sub_nmo + m));
        }
        if (l1 > local_max) local_max = l1;
    }

    for (int off = 16; off >= 1; off >>= 1) {
        const double other = __shfl_down_sync(0xffffffffu, local_max, off);
        if (other > local_max) local_max = other;
    }
    if (lane == 0) s_warp_max[warp_id] = local_max;
    __syncthreads();

    if (tid == 0) {
        double mx = s_warp_max[0];
        if (s_warp_max[1] > mx) mx = s_warp_max[1];
        if (s_warp_max[2] > mx) mx = s_warp_max[2];
        if (s_warp_max[3] > mx) mx = s_warp_max[3];
        out_shell_l1[s] = mx;
    }
}

// RI-J `to_aux` Step 1 (`O(N_obs^2)`): pre-contracts folded `W^{(d)}_{mu,nu}` with
// pre-cached `obs_e_tilde` into `d_D_herm[herm_offset + (ik * sub_nd + d) * nherm_cd + q]`.
// 1 warp (32 lanes) per orbital shell pair; 4 warps (128 threads) per block.
// Static shared memory: `4 * 225 * 8 + 165 * 3 = 7,695 B` (`7.5 KB`).
__global__ __launch_bounds__(128, 4) void df_3c_to_aux_precontract_d_herm_kernel(
    Df3cJEngineObsCand* __restrict__ obs_cands,
    int num_obs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    double prescale,
    bool compute_l1_on_device,
    bool use_sb,
    GpuMathTablesView tables,
    double* __restrict__ d_D_herm)
{
    __shared__ double s_w[4][225];
    __shared__ std::uint8_t s_tuv[165][3];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        const auto& H12 = *tables.hermite12;
        for (int ord = 0; ord <= 8; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int warp_step = static_cast<int>(gridDim.x) * 4;
    const std::size_t nbf2 = nbf * nbf;
    constexpr unsigned int kFullMask = 0xffffffffu;

    for (int obs_idx = global_warp; obs_idx < num_obs; obs_idx += warp_step) {
        const Df3cJEngineObsCand oc = obs_cands[obs_idx];
        const GpuShellPairEntry kp = obs_pairs[oc.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[kp.i];
        const GpuShellData s_lo = obs_shells[kp.j];
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int dim_cd = dim_hi * dim_lo;
        const int nherm_cd = gpu_num_hermite(oc.l_cd);
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp.i == kp.j);
        const std::int64_t e_base = obs_e_offsets[oc.obs_pair_idx];
        const std::int64_t e_stride = static_cast<std::int64_t>(nherm_cd) * dim_cd;
        double* w_buf = s_w[warp_id];

        double max_d_l1 = 0.0;
        for (int d = 0; d < sub_nd; ++d) {
            const double* D_d = d_D_batch + static_cast<std::size_t>(d) * nbf2;
            double l1_part = 0.0;
            for (int ab = lane; ab < dim_cd; ab += 32) {
                const std::size_t mu = bf_hi + static_cast<std::size_t>(ab / dim_lo);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(ab % dim_lo);
                if (same_obs) {
                    const double v = gpu_ldg(D_d + mu * nbf + nu);
                    w_buf[ab] = v;
                    l1_part += std::fabs(v);
                } else {
                    const double v1 = gpu_ldg(D_d + mu * nbf + nu);
                    const double v2 = gpu_ldg(D_d + nu * nbf + mu);
                    w_buf[ab] = v1 + v2;
                    l1_part += std::fabs(v1) + std::fabs(v2);
                }
            }
            const double d_l1 = warp_reduce_sum_f64(l1_part);
            if (lane == 0 && d_l1 > max_d_l1) max_d_l1 = d_l1;
            __syncwarp(kFullMask);

            for (int ik = 0; ik < kp.nprim_pairs; ++ik) {
                const double* g_e_prim = obs_e_tilde + e_base + static_cast<std::int64_t>(ik) * e_stride;
                double* dst = d_D_herm + oc.herm_offset +
                              static_cast<std::int64_t>(ik * sub_nd + d) * nherm_cd;
                for (int q = lane; q < nherm_cd; q += 32) {
                    const double* g_e = g_e_prim + q * dim_cd;
                    double acc = 0.0;
                    for (int ab = 0; ab < dim_cd; ++ab) {
                        acc = std::fma(gpu_ldg(g_e + ab), w_buf[ab], acc);
                    }
                    const int parity = (static_cast<int>(s_tuv[q][0]) +
                                        static_cast<int>(s_tuv[q][1]) +
                                        static_cast<int>(s_tuv[q][2])) & 1;
                    dst[q] = (parity ? -prescale : prescale) * acc;
                }
            }
            __syncwarp(kFullMask);
        }

        if (compute_l1_on_device && lane == 0) {
            if (!(max_d_l1 > 0.0)) {
                obs_cands[obs_idx].scr_val = -1.0;
            } else if (use_sb) {
                obs_cands[obs_idx].scr_val = oc.scr_val * max_d_l1;
            }
        }
        __syncwarp(kFullMask);
    }
}

// RI-J `to_aux` Step 2: Hybrid 1-Thread-Per-Pair (`L <= 4`) + 4-Warp (`5 <= L <= 10`)
// McMurchie-Davidson AO-Hermite J-Engine (`lp, li, lj <= 4`, `L <= 10`).
//   - `<1>` (single-density RI-J): `13.2 KB < 16 KB` -> **3 blocks/SM (384 threads/SM)**!
//   - `<4>` (batch RI-J): `16.6 KB < 24 KB` -> **2 blocks/SM (256 threads/SM)**!
template <int MaxSubNd>
__global__ __launch_bounds__(128, (MaxSubNd == 1) ? 3 : 2)
void df_3c_to_aux_hermite_j_kernel(
    const Df3cJEngineAuxCand* __restrict__ aux_cands,
    int num_aux,
    int split_k,
    const Df3cJEngineObsCand* __restrict__ obs_cands,
    Df3cJEngineLcdSlices lcd_slices,
    bool use_sb,
    bool obs_sorted_by_scr,
    double eff_cutoff,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_herm,
    int sub_nd,
    std::size_t naux,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux_batch)
{
    __shared__ double s_R_pool[1280];
    __shared__ double s_U_warp[4][MaxSubNd][35];
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ GpuSmallAxisCsr s_csr_tmp;
    __shared__ std::uint8_t s_tuv[165][3];

    const int aux_idx = static_cast<int>(blockIdx.x);
    if (aux_idx >= num_aux) return;
    const int sp_slice = static_cast<int>(blockIdx.y);

    const Df3cJEngineAuxCand ac = aux_cands[aux_idx];
    const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
    if (sp.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const auto& H12 = *tables.hermite12;
    const int lp = sp.l;
    const int nherm_p = gpu_num_hermite(lp);

    if (tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(lp, static_cast<GpuAxisMode>(sp.axis_mode), ftab, s_csr_tmp);
        init_aux_sparse_ehat_serial_device(s_csr_tmp, s_R_pool, s_ehat_p);
        for (int ord = 0; ord <= 8; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    for (int idx = tid; idx < 4 * MaxSubNd * 35; idx += 128) {
        const int w = idx / (MaxSubNd * 35);
        const int rem = idx % (MaxSubNd * 35);
        s_U_warp[w][rem / 35][rem % 35] = 0.0;
    }
    __syncthreads();

    const bool pure_top = (s_ehat_p.pure_top_only != 0);
    const int p_beg = (pure_top && lp > 0) ? gpu_num_hermite(lp - 1) : 0;
    const int p_cnt = nherm_p - p_beg;
    const int group_sz =
        (p_cnt == 1) ? 32 : ((p_cnt <= 4) ? 8 : ((p_cnt <= 8) ? 4 : 2));
    const int g_id = lane / group_sz;
    const int g_lane = lane & (group_sz - 1);

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    constexpr unsigned int kFullMask = 0xffffffffu;

    for (int l_cd = 0; l_cd <= 8; ++l_cd) {
        const int beg = lcd_slices.off[l_cd];
        const int end = lcd_slices.off[l_cd + 1];
        if (beg >= end) continue;
        const int L = lp + l_cd;
        if (L > 10) continue;

        const int nherm_cd = gpu_num_hermite(l_cd);

        if (L == 0) {
            // 128 parallel `(s|ss)` pairs/block, stack-free `F_0`
            double u_reg[MaxSubNd];
            LIBAOINT_GPU_UNROLL
            for (int d = 0; d < MaxSubNd; ++d) u_reg[d] = 0.0;

            const int step = split_k * 128;
            for (int obs_idx = beg + sp_slice * 128 + tid; obs_idx < end; obs_idx += step) {
                const Df3cJEngineObsCand oc = obs_cands[obs_idx];
                if (oc.scr_val < 0.0) continue;
                if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) {
                    if (obs_sorted_by_scr) break;
                    continue;
                }
                const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
                const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;
                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuRysPreparedPair kp = k_pp[ik];
                    const double* d_herm_ik =
                        d_D_herm + oc.herm_offset + static_cast<std::int64_t>(ik * sub_nd);
                    double r_sum = 0.0;
                    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                        const GpuRysPreparedPair bp = b_pp[ib];
                        const double pq[3] = {
                            bp.center[0] - kp.center[0],
                            bp.center[1] - kp.center[1],
                            bp.center[2] - kp.center[2],
                        };
                        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                        const double rho = bp.zeta * kp.zeta * ex41;
                        const double base_pref = kGpuTwoPi52 * bp.pref * std::sqrt(ex41);
                        r_sum += eval_rsh_boys_f0_device(rho, pq, base_pref, rsh);
                    }
                    for (int d = 0; d < sub_nd; ++d) {
                        u_reg[d] = std::fma(r_sum, gpu_ldg(d_herm_ik + d), u_reg[d]);
                    }
                }
            }
            for (int d = 0; d < sub_nd; ++d) {
                const double v = warp_reduce_sum_f64(u_reg[d]);
                if (lane == 0) s_U_warp[warp_id][d][0] += v;
            }
        } else if (L <= 4 && pure_top && sub_nd * p_cnt <= 16) {
            // 1 thread per pair: 128 (`L <= 2`), 64 (`L == 3`), 32 (`L == 4`) parallel pairs/block!
            const int n_act = (L <= 2) ? 128 : ((L == 3) ? 64 : 32);
            const int r_stride = (L <= 2) ? 10 : ((L == 3) ? 20 : 35);
            if (tid < n_act) {
                double* my_R = s_R_pool + tid * r_stride;
                const int n_acc = sub_nd * p_cnt;
                double u_reg[16];
                for (int k = 0; k < n_acc; ++k) u_reg[k] = 0.0;

                const int step = split_k * n_act;
                for (int obs_idx = beg + sp_slice * n_act + tid; obs_idx < end; obs_idx += step) {
                    const Df3cJEngineObsCand oc = obs_cands[obs_idx];
                    if (oc.scr_val < 0.0) continue;
                    if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) {
                        if (obs_sorted_by_scr) break;
                        continue;
                    }
                    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
                    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;
                    for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                        const GpuRysPreparedPair kp = k_pp[ik];
                        const double* d_herm_ik =
                            d_D_herm + oc.herm_offset +
                            static_cast<std::int64_t>(ik * sub_nd) * nherm_cd;
                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuRysPreparedPair bp = b_pp[ib];
                            const double pq[3] = {
                                bp.center[0] - kp.center[0],
                                bp.center[1] - kp.center[1],
                                bp.center[2] - kp.center[2],
                            };
                            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                            const double rho = bp.zeta * kp.zeta * ex41;
                            const double base_pref =
                                kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp) *
                                std::sqrt(ex41);
                            eval_rsh_hermite_r4_serial_device(
                                L, rho, pq, base_pref, rsh, tables, my_R);

                            for (int ip = 0; ip < p_cnt; ++ip) {
                                const int p = p_beg + ip;
                                const int tp = static_cast<int>(s_tuv[p][0]);
                                const int up = static_cast<int>(s_tuv[p][1]);
                                const int vp = static_cast<int>(s_tuv[p][2]);
                                for (int q = 0; q < nherm_cd; ++q) {
                                    const int h_pq = H12.index
                                        [tp + static_cast<int>(s_tuv[q][0])]
                                        [up + static_cast<int>(s_tuv[q][1])]
                                        [vp + static_cast<int>(s_tuv[q][2])];
                                    const double rv = my_R[h_pq];
                                    for (int d = 0; d < sub_nd; ++d) {
                                        u_reg[d * p_cnt + ip] = std::fma(
                                            rv,
                                            gpu_ldg(d_herm_ik + d * nherm_cd + q),
                                            u_reg[d * p_cnt + ip]);
                                    }
                                }
                            }
                        }
                    }
                }
                for (int d = 0; d < sub_nd; ++d) {
                    for (int ip = 0; ip < p_cnt; ++ip) {
                        const double v = warp_reduce_sum_f64(u_reg[d * p_cnt + ip]);
                        if (lane == 0) s_U_warp[warp_id][d][p_beg + ip] += v;
                    }
                }
            }
            __syncthreads();
        } else {
            // 4-warp cooperative path (`5 <= L <= 10`, Cartesian `d/f/g`, or large batch)
            double* s_R_w = s_R_pool + warp_id * 286;
            const int stride_obs = split_k * 4;
            for (int obs_idx = beg + sp_slice * 4 + warp_id; obs_idx < end; obs_idx += stride_obs) {
                const Df3cJEngineObsCand oc = obs_cands[obs_idx];
                if (oc.scr_val < 0.0) continue;
                if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) {
                    if (obs_sorted_by_scr) break;
                    continue;
                }
                const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
                const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuRysPreparedPair kp = k_pp[ik];
                    const double* d_herm_ik =
                        d_D_herm + oc.herm_offset + static_cast<std::int64_t>(ik * sub_nd) * nherm_cd;

                    if (pure_top) {
                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuRysPreparedPair bp = b_pp[ib];
                            const double pq[3] = {
                                bp.center[0] - kp.center[0],
                                bp.center[1] - kp.center[1],
                                bp.center[2] - kp.center[2],
                            };
                            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                            const double rho = bp.zeta * kp.zeta * ex41;
                            const double base_pref =
                                kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, lp) *
                                std::sqrt(ex41);
                            eval_rsh_hermite_r12_warp_device(
                                L, rho, pq, base_pref, rsh, tables, s_R_w);

                            double acc_d[MaxSubNd];
                            LIBAOINT_GPU_UNROLL
                            for (int d = 0; d < MaxSubNd; ++d) acc_d[d] = 0.0;

                            if (g_id < p_cnt) {
                                const int p = p_beg + g_id;
                                const int tp = static_cast<int>(s_tuv[p][0]);
                                const int up = static_cast<int>(s_tuv[p][1]);
                                const int vp = static_cast<int>(s_tuv[p][2]);
                                for (int q = g_lane; q < nherm_cd; q += group_sz) {
                                    const int h_pq = H12.index
                                        [tp + static_cast<int>(s_tuv[q][0])]
                                        [up + static_cast<int>(s_tuv[q][1])]
                                        [vp + static_cast<int>(s_tuv[q][2])];
                                    const double rv = s_R_w[h_pq];
                                    for (int d = 0; d < sub_nd; ++d) {
                                        acc_d[d] = std::fma(
                                            rv, gpu_ldg(d_herm_ik + d * nherm_cd + q), acc_d[d]);
                                    }
                                }
                            }
                            for (int d = 0; d < sub_nd; ++d) {
                                double v = acc_d[d];
                                for (int off = group_sz >> 1; off >= 1; off >>= 1) {
                                    v += __shfl_down_sync(kFullMask, v, off, group_sz);
                                }
                                if (g_lane == 0 && g_id < p_cnt) {
                                    s_U_warp[warp_id][d][p_beg + g_id] += v;
                                }
                            }
                            __syncwarp(kFullMask);
                        }
                    } else {
                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuRysPreparedPair bp = b_pp[ib];
                            const double pq[3] = {
                                bp.center[0] - kp.center[0],
                                bp.center[1] - kp.center[1],
                                bp.center[2] - kp.center[2],
                            };
                            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                            const double rho = bp.zeta * kp.zeta * ex41;
                            const double base_pref = kGpuTwoPi52 * bp.pref * std::sqrt(ex41);
                            eval_rsh_hermite_r12_warp_device(
                                L, rho, pq, base_pref, rsh, tables, s_R_w);

                            for (int p = lane; p < nherm_p; p += 32) {
                                const int tp = static_cast<int>(s_tuv[p][0]);
                                const int up = static_cast<int>(s_tuv[p][1]);
                                const int vp = static_cast<int>(s_tuv[p][2]);
                                const int ord_p = tp + up + vp;
                                if (((lp - ord_p) & 1) != 0) continue;
                                const double sc_p = gpu_int_pow_small(bp.half_inv, (lp + ord_p) >> 1);

                                double acc_d[MaxSubNd];
                                LIBAOINT_GPU_UNROLL
                                for (int d = 0; d < MaxSubNd; ++d) acc_d[d] = 0.0;
                                for (int q = 0; q < nherm_cd; ++q) {
                                    const int h_pq = H12.index
                                        [tp + static_cast<int>(s_tuv[q][0])]
                                        [up + static_cast<int>(s_tuv[q][1])]
                                        [vp + static_cast<int>(s_tuv[q][2])];
                                    const double rv = s_R_w[h_pq];
                                    for (int d = 0; d < sub_nd; ++d) {
                                        acc_d[d] = std::fma(
                                            rv, gpu_ldg(d_herm_ik + d * nherm_cd + q), acc_d[d]);
                                    }
                                }
                                for (int d = 0; d < sub_nd; ++d) {
                                    s_U_warp[warp_id][d][p] = std::fma(sc_p, acc_d[d], s_U_warp[warp_id][d][p]);
                                }
                            }
                            __syncwarp(kFullMask);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    __syncthreads();

    // Reduce 4 warps into `s_U_warp[0]` and apply sparse `\hat{E}^P` once
    for (int idx = tid; idx < sub_nd * nherm_p; idx += 128) {
        const int d = idx / nherm_p;
        const int p = idx % nherm_p;
        s_U_warp[0][d][p] = s_U_warp[0][d][p] + s_U_warp[1][d][p] +
                            s_U_warp[2][d][p] + s_U_warp[3][d][p];
    }
    __syncthreads();

    const int dim_p = s_ehat_p.dim_out;
    for (int idx = tid; idx < sub_nd * dim_p; idx += 128) {
        const int d = idx / dim_p;
        const int a_p = idx % dim_p;
        double sum = 0.0;
        const int e_end = s_ehat_p.row_ptr[a_p + 1];
        for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
            const int h_p = H12.index
                [static_cast<int>(s_ehat_p.t1[e])]
                [static_cast<int>(s_ehat_p.u1[e])]
                [static_cast<int>(s_ehat_p.v1[e])];
            sum = std::fma(s_ehat_p.val[e], s_U_warp[0][d][h_p], sum);
        }
        if (sum != 0.0) {
            double* dst =
                d_v_aux_batch + static_cast<std::size_t>(d) * naux +
                static_cast<std::size_t>(sp.bf_offset + a_p);
            if (split_k == 1) {
                *dst += sum;
            } else {
                gpu_atomic_add_f64(dst, sum);
            }
        }
    }
}

// RI-J `from_aux` Step 1 (`O(N_aux)`): pre-contracts `c^{(v)}_{P_a}` with sparse
// `\hat{E}^P * bp.pref * half_inv^{spow}` into `d_C_herm`, and computes exact
// device-side `env_l1` Schwarz weights when `compute_l1_on_device == true`.
// 1 warp (32 lanes) per aux shell; 4 warps (128 threads) per block.
__global__ __launch_bounds__(128, 4) void df_3c_from_aux_precontract_c_herm_kernel(
    Df3cJEngineAuxCand* __restrict__ aux_cands,
    int num_aux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t naux,
    bool compute_l1_on_device,
    bool use_sb,
    GpuMathTablesView tables,
    double* __restrict__ d_C_herm)
{
    __shared__ GpuAuxSparseEHat s_ehat[4];
    __shared__ GpuSmallAxisCsr s_csr[4];
    __shared__ double s_e1d[4][kSmallHermiteEAxisStride4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int warp_step = static_cast<int>(gridDim.x) * 4;
    const auto& H12 = *tables.hermite12;
    const auto& ftab = *tables.fused_xform;
    constexpr unsigned int kFullMask = 0xffffffffu;

    for (int aux_idx = global_warp; aux_idx < num_aux; aux_idx += warp_step) {
        const Df3cJEngineAuxCand ac = aux_cands[aux_idx];
        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        if (sp.nprim_pairs <= 0) {
            if (lane == 0) aux_cands[aux_idx].scr_val = -1.0;
            continue;
        }
        const int lp = sp.l;
        const int nherm_p = gpu_num_hermite(lp);
        const int dim_p = sp.dim_out;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);

        if (lane == 0) {
            init_small_axis_csr_serial_device(
                lp, static_cast<GpuAxisMode>(sp.axis_mode), ftab, s_csr[warp_id]);
            init_aux_sparse_ehat_serial_device(
                s_csr[warp_id], s_e1d[warp_id], s_ehat[warp_id]);
        }
        __syncwarp(kFullMask);

        const GpuAuxSparseEHat& ehat = s_ehat[warp_id];
        if (lane == 0) {
            aux_cands[aux_idx].p_beg =
                (ehat.pure_top_only != 0 && lp > 0) ? gpu_num_hermite(lp - 1) : 0;
            if (compute_l1_on_device) {
                double env_l1 = 0.0;
                for (int v = 0; v < sub_nv; ++v) {
                    const double* cv = d_c_aux_batch + static_cast<std::size_t>(v) * naux + bf_p;
                    double l1 = 0.0;
                    for (int a = 0; a < dim_p; ++a) l1 += std::fabs(gpu_ldg(cv + a));
                    if (l1 > env_l1) env_l1 = l1;
                }
                if (!(env_l1 > 0.0)) {
                    aux_cands[aux_idx].scr_val = -1.0;
                } else if (use_sb) {
                    aux_cands[aux_idx].scr_val = ac.scr_val * env_l1;
                } else {
                    aux_cands[aux_idx].scr_val = 1.0;
                }
            }
        }
        __syncwarp(kFullMask);

        if (aux_cands[aux_idx].scr_val < 0.0) continue;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int v = 0; v < sub_nv; ++v) {
                double* dst = d_C_herm + ac.herm_offset +
                              static_cast<std::int64_t>(ib * sub_nv + v) * nherm_p;
                for (int p = lane; p < nherm_p; p += 32) dst[p] = 0.0;
                __syncwarp(kFullMask);

                if (lane == 0) {
                    const double* cv =
                        d_c_aux_batch + static_cast<std::size_t>(v) * naux + bf_p;
                    for (int a = 0; a < dim_p; ++a) {
                        const double ca = gpu_ldg(cv + a) * bp.pref;
                        if (ca == 0.0) continue;
                        const int e_end = ehat.row_ptr[a + 1];
                        for (int e = ehat.row_ptr[a]; e < e_end; ++e) {
                            const int h_p = H12.index
                                [static_cast<int>(ehat.t1[e])]
                                [static_cast<int>(ehat.u1[e])]
                                [static_cast<int>(ehat.v1[e])];
                            const double sc =
                                ehat.val[e] *
                                gpu_int_pow_small(bp.half_inv, static_cast<int>(ehat.sigma_pow[e]));
                            dst[h_p] = std::fma(ca, sc, dst[h_p]);
                        }
                    }
                }
                __syncwarp(kFullMask);
            }
        }
    }
}

// RI-J `from_aux` Step 2: Hybrid 1-Thread-Per-Pair (`L <= 4`) + 4-Warp (`5 <= L <= 10`)
// atomic-free McMurchie-Davidson AO-Hermite J-Engine (`lp, li, lj <= 4`, `L <= 10`).
// Static shared memory:
//   - `<10, 16, 35, 4, 1280>`  (`l_cd <= 2`): `12.1 KB < 12,288 B` -> **4 blocks/SM (512 threads/SM)!**
//   - `<84, 100, 84, 6, 1280>` (`3 <= l_cd <= 6`): `24.4 KB < 24,576 B` -> **2 blocks/SM!**
//   - `<165, 225, 165, 8, 1144>` (`l_cd = 7, 8`): `38.0 KB < 49,152 B`!
template <int MaxNHermCd, int MaxDimCd, int MaxTuv, int MaxTuvOrd, int RPoolDoubles>
__global__ __launch_bounds__(128, (MaxNHermCd <= 10) ? 4 : ((MaxNHermCd <= 84) ? 2 : 1))
void df_3c_from_aux_hermite_j_kernel(
    const Df3cJEngineObsCand* __restrict__ obs_cands,
    int num_obs,
    const Df3cJEngineAuxCand* __restrict__ aux_cands,
    Df3cJEngineLpSlices lp_slices,
    bool use_sb,
    bool aux_sorted_by_scr,
    double eff_cutoff,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const double* __restrict__ d_C_herm,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_e_offsets,
    const double* __restrict__ obs_e_tilde,
    int sub_nv,
    std::size_t nbf,
    double prescale,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ d_J_batch)
{
    __shared__ double s_R_pool[RPoolDoubles];
    __shared__ double s_V_warp[4][4][MaxNHermCd];
    __shared__ double s_J_pair[4][MaxDimCd];
    __shared__ std::uint8_t s_tuv[MaxTuv][3];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const auto& H12 = *tables.hermite12;

    if (tid == 0) {
        for (int ord = 0; ord <= MaxTuvOrd; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();

    const std::size_t nbf2 = nbf * nbf;
    constexpr unsigned int kFullMask = 0xffffffffu;

    for (int obs_idx = static_cast<int>(blockIdx.x);
         obs_idx < num_obs;
         obs_idx += static_cast<int>(gridDim.x)) {
        const Df3cJEngineObsCand oc = obs_cands[obs_idx];
        const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
        if (kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int dim_cd = dim_hi * dim_lo;
        const int l_cd = oc.l_cd;
        const int nherm_cd = gpu_num_hermite(l_cd);
        const std::int64_t e_base = obs_e_offsets[oc.obs_pair_idx];
        const std::int64_t e_stride = static_cast<std::int64_t>(nherm_cd) * dim_cd;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int idx = tid; idx < sub_nv * dim_cd; idx += 128) {
            s_J_pair[idx / dim_cd][idx % dim_cd] = 0.0;
        }
        __syncthreads();

        // Ultra-fast fused `(s|ss)` pass: parallelize across ALL `(ik, a_idx)` jobs simultaneously!
        const int lp_start = (l_cd == 0) ? 1 : 0;
        if (l_cd == 0) {
            const int beg0 = lp_slices.off[0];
            const int end0 = lp_slices.off[1];
            const int n_aux0 = end0 - beg0;
            if (n_aux0 > 0) {
                double j_reg[4] = {0.0, 0.0, 0.0, 0.0};
                const int total_jobs = n_aux0 * kp_entry.nprim_pairs;
                for (int job = tid; job < total_jobs; job += 128) {
                    const int ik = job / n_aux0;
                    const int a_idx = beg0 + (job % n_aux0);
                    const Df3cJEngineAuxCand ac = aux_cands[a_idx];
                    if (ac.scr_val < 0.0) continue;
                    if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) continue;

                    const GpuRysPreparedPair kp = k_pp[ik];
                    const double e0 = gpu_ldg(obs_e_tilde + e_base + ik);
                    const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
                    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
                    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                        const GpuRysPreparedPair bp = b_pp[ib];
                        const double pq[3] = {
                            bp.center[0] - kp.center[0],
                            bp.center[1] - kp.center[1],
                            bp.center[2] - kp.center[2],
                        };
                        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                        const double rho = bp.zeta * kp.zeta * ex41;
                        const double base_pref = kGpuTwoPi52 * std::sqrt(ex41);
                        const double w_r = e0 * eval_rsh_boys_f0_device(rho, pq, base_pref, rsh);
                        const double* c_herm_ib =
                            d_C_herm + ac.herm_offset + static_cast<std::int64_t>(ib * sub_nv);
                        for (int v = 0; v < sub_nv; ++v) {
                            j_reg[v] = std::fma(w_r, gpu_ldg(c_herm_ib + v), j_reg[v]);
                        }
                    }
                }
                for (int v = 0; v < sub_nv; ++v) {
                    const double wv = warp_reduce_sum_f64(j_reg[v]);
                    if (lane == 0) s_V_warp[warp_id][v][0] = wv;
                }
                __syncthreads();
                if (tid < sub_nv) {
                    s_J_pair[tid][0] = prescale * (s_V_warp[0][tid][0] + s_V_warp[1][tid][0] +
                                                   s_V_warp[2][tid][0] + s_V_warp[3][tid][0]);
                }
                __syncthreads();
            }
        }

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];

            for (int idx = tid; idx < 4 * sub_nv * nherm_cd; idx += 128) {
                const int w = idx / (sub_nv * nherm_cd);
                const int rem = idx % (sub_nv * nherm_cd);
                s_V_warp[w][rem / nherm_cd][rem % nherm_cd] = 0.0;
            }
            __syncthreads();

            for (int lp = lp_start; lp <= 4; ++lp) {
                const int beg = lp_slices.off[lp];
                const int end = lp_slices.off[lp + 1];
                if (beg >= end) continue;
                const int L = lp + l_cd;
                if (L > 10) continue;
                const int nherm_p = gpu_num_hermite(lp);

                if (RPoolDoubles >= 1280 && L <= 4 && sub_nv * nherm_cd <= 20) {
                    const int n_act = (L <= 2) ? 128 : ((L == 3) ? 64 : 32);
                    const int r_stride = (L <= 2) ? 10 : ((L == 3) ? 20 : 35);
                    if (tid < n_act) {
                        double* my_R = s_R_pool + tid * r_stride;
                        const int n_acc = sub_nv * nherm_cd;
                        double v_reg[20];
                        for (int k = 0; k < n_acc; ++k) v_reg[k] = 0.0;

                        for (int a_idx = beg + tid; a_idx < end; a_idx += n_act) {
                            const Df3cJEngineAuxCand ac = aux_cands[a_idx];
                            if (ac.scr_val < 0.0) continue;
                            if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) {
                                if (aux_sorted_by_scr) break;
                                continue;
                            }
                            const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
                            const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
                            const int p_beg = ac.p_beg;

                            for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                                const GpuRysPreparedPair bp = b_pp[ib];
                                const double pq[3] = {
                                    bp.center[0] - kp.center[0],
                                    bp.center[1] - kp.center[1],
                                    bp.center[2] - kp.center[2],
                                };
                                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                                const double rho = bp.zeta * kp.zeta * ex41;
                                const double base_pref = kGpuTwoPi52 * std::sqrt(ex41);

                                eval_rsh_hermite_r4_serial_device(
                                    L, rho, pq, base_pref, rsh, tables, my_R);

                                const double* c_herm_ib =
                                    d_C_herm + ac.herm_offset +
                                    static_cast<std::int64_t>(ib * sub_nv) * nherm_p;
                                for (int q = 0; q < nherm_cd; ++q) {
                                    const int tq = static_cast<int>(s_tuv[q][0]);
                                    const int uq = static_cast<int>(s_tuv[q][1]);
                                    const int vq = static_cast<int>(s_tuv[q][2]);
                                    for (int p = p_beg; p < nherm_p; ++p) {
                                        const int h_pq = H12.index
                                            [static_cast<int>(s_tuv[p][0]) + tq]
                                            [static_cast<int>(s_tuv[p][1]) + uq]
                                            [static_cast<int>(s_tuv[p][2]) + vq];
                                        const double rv = my_R[h_pq];
                                        for (int v = 0; v < sub_nv; ++v) {
                                            v_reg[v * nherm_cd + q] = std::fma(
                                                gpu_ldg(c_herm_ib + v * nherm_p + p),
                                                rv,
                                                v_reg[v * nherm_cd + q]);
                                        }
                                    }
                                }
                            }
                        }
                        for (int v = 0; v < sub_nv; ++v) {
                            for (int q = 0; q < nherm_cd; ++q) {
                                const double val = warp_reduce_sum_f64(v_reg[v * nherm_cd + q]);
                                if (lane == 0) s_V_warp[warp_id][v][q] += val;
                            }
                        }
                    }
                    __syncthreads();
                } else {
                    double* s_R_w = s_R_pool + warp_id * 286;
                    for (int a_idx = beg + warp_id; a_idx < end; a_idx += 4) {
                        const Df3cJEngineAuxCand ac = aux_cands[a_idx];
                        if (ac.scr_val < 0.0) continue;
                        if (use_sb && (ac.scr_val * oc.scr_val < eff_cutoff)) {
                            if (aux_sorted_by_scr) break;
                            continue;
                        }
                        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
                        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
                        const int p_beg = ac.p_beg;

                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuRysPreparedPair bp = b_pp[ib];
                            const double pq[3] = {
                                bp.center[0] - kp.center[0],
                                bp.center[1] - kp.center[1],
                                bp.center[2] - kp.center[2],
                            };
                            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                            const double rho = bp.zeta * kp.zeta * ex41;
                            const double base_pref = kGpuTwoPi52 * std::sqrt(ex41);

                            eval_rsh_hermite_r12_warp_device(
                                L, rho, pq, base_pref, rsh, tables, s_R_w);

                            const double* c_herm_ib =
                                d_C_herm + ac.herm_offset +
                                static_cast<std::int64_t>(ib * sub_nv) * nherm_p;
                            for (int q = lane; q < nherm_cd; q += 32) {
                                const int tq = static_cast<int>(s_tuv[q][0]);
                                const int uq = static_cast<int>(s_tuv[q][1]);
                                const int vq = static_cast<int>(s_tuv[q][2]);
                                double acc_v[kMaxDf3cBatchSubSize];
                                LIBAOINT_GPU_UNROLL
                                for (int v = 0; v < kMaxDf3cBatchSubSize; ++v) acc_v[v] = 0.0;
                                for (int p = p_beg; p < nherm_p; ++p) {
                                    const int h_pq = H12.index
                                        [static_cast<int>(s_tuv[p][0]) + tq]
                                        [static_cast<int>(s_tuv[p][1]) + uq]
                                        [static_cast<int>(s_tuv[p][2]) + vq];
                                    const double rv = s_R_w[h_pq];
                                    for (int v = 0; v < sub_nv; ++v) {
                                        acc_v[v] = std::fma(
                                            gpu_ldg(c_herm_ib + v * nherm_p + p), rv, acc_v[v]);
                                    }
                                }
                                for (int v = 0; v < sub_nv; ++v) {
                                    s_V_warp[warp_id][v][q] += acc_v[v];
                                }
                            }
                            __syncwarp(kFullMask);
                        }
                    }
                    __syncthreads();
                }
            }

            // Reduce 4 warps into `s_V_warp[0]` and fold `prescale * (-1)^{|q|}`
            for (int idx = tid; idx < sub_nv * nherm_cd; idx += 128) {
                const int v = idx / nherm_cd;
                const int q = idx % nherm_cd;
                const int parity = (static_cast<int>(s_tuv[q][0]) +
                                    static_cast<int>(s_tuv[q][1]) +
                                    static_cast<int>(s_tuv[q][2])) & 1;
                const double sc = parity ? -prescale : prescale;
                s_V_warp[0][v][q] = sc * (s_V_warp[0][v][q] + s_V_warp[1][v][q] +
                                          s_V_warp[2][v][q] + s_V_warp[3][v][q]);
            }
            __syncthreads();

            // Final contraction with cached `obs_e_tilde` ONCE per `ik`
            const double* g_e_prim = obs_e_tilde + e_base + static_cast<std::int64_t>(ik) * e_stride;
            for (int idx = tid; idx < sub_nv * dim_cd; idx += 128) {
                const int v = idx / dim_cd;
                const int ab = idx % dim_cd;
                double sum = 0.0;
                for (int q = 0; q < nherm_cd; ++q) {
                    sum = std::fma(s_V_warp[0][v][q], gpu_ldg(g_e_prim + q * dim_cd + ab), sum);
                }
                s_J_pair[v][ab] += sum;
            }
            __syncthreads();
        }

        // Direct atomic-free scatter into `J` (both `(mu, nu)` and `(nu, mu)` for `i != j`)
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);
        for (int idx = tid; idx < sub_nv * dim_cd; idx += 128) {
            const int v = idx / dim_cd;
            const int ab = idx % dim_cd;
            const double val = s_J_pair[v][ab];
            if (val == 0.0) continue;
            const std::size_t mu = bf_hi + static_cast<std::size_t>(ab / dim_lo);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(ab % dim_lo);
            double* J_v = d_J_batch + static_cast<std::size_t>(v) * nbf2;
            J_v[mu * nbf + nu] += val;
            if (!same_obs) {
                J_v[nu * nbf + mu] += val;
            }
        }
        __syncthreads();
    }
}

}  // namespace

void eval_df3c_half_transform_chunk_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb,
    double eff_cutoff,
    const double* c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t sub_nmo,
    double* d_B_chunk_out,
    Workspace& ws,
    const double* d_C_sub_override)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;

    const std::size_t chunk_naux = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t chunk_elems = chunk_naux * nbf * sub_nmo;
    if (chunk_elems == 0) return;

    LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_B_chunk_out, 0, chunk_elems * sizeof(double), stream));
    if (obs_cache.host_shell_pairs.empty()) return;

    const double* d_C_ptr =
        (d_C_sub_override != nullptr) ? d_C_sub_override : ws_impl.d_D.data();

    // Fast path: strip-tiled 2D AO-Hermite `(P_strip | mu nu)` + register-tiled DGEMM
    // (`0` global atomics, full cached `E_tilde` reuse, async GPU MO-L1 Schwarz screening!).
    std::size_t max_aux_dim = 1u;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_aux_dim = std::max(max_aux_dim, aux_basis.shell_size(p));
    }
    const std::size_t nbf2 = nbf * nbf;
    if (nbf2 > 0 && (nbf >= 48 || sub_nmo >= 8) && max_aux_dim <= kMaxDf3cStripDoubles / nbf2) {
        GpuScratchScope scratch(ws_impl.scratch_arena, stream);

        const bool want_sb =
            use_sb && (eff_cutoff > 0.0) && (sb != nullptr) && sb->has_aux();
        double* d_c_shell_l1 = nullptr;
        if (want_sb && c_shell_l1 == nullptr) {
            const int nsh_obs = obs_cache.nshells;
            d_c_shell_l1 = scratch.alloc<double>(static_cast<std::size_t>(nsh_obs));
            df_3c_compute_device_mo_shell_l1_kernel<<<
                static_cast<unsigned int>(nsh_obs), 128u, 0, stream>>>(
                nsh_obs, obs_cache.d_shells.data(), d_C_ptr, sub_nmo, d_c_shell_l1);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        const std::size_t max_strip_naux =
            std::min(chunk_naux, kMaxDf3cStripDoubles / nbf2);
        double* d_3c_strip = scratch.alloc<double>(max_strip_naux * nbf2);
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const std::size_t chunk_bf_base = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

        int cur_sh = aux_sh_begin;
        while (cur_sh < aux_sh_end) {
            int next_sh = cur_sh + 1;
            while (next_sh < aux_sh_end) {
                const std::size_t cand = aux_basis.shell_range_nbf(cur_sh, next_sh + 1);
                if (cand * nbf2 > kMaxDf3cStripDoubles) break;
                ++next_sh;
            }
            const std::size_t strip_naux = aux_basis.shell_range_nbf(cur_sh, next_sh);
            if (strip_naux > 0) {
                eval_df3c_block_d0_strip_to_device(
                    aux_basis, obs_basis, cur_sh, next_sh,
                    sb, sb_scale, want_sb, eff_cutoff,
                    c_shell_l1, d_c_shell_l1,
                    rsh, prescale, d_3c_strip, ws);

                const std::size_t p_rel =
                    aux_sh2bf[static_cast<std::size_t>(cur_sh)] - chunk_bf_base;
                launch_gpu_dgemm(
                    /*trans_a=*/false,
                    /*trans_b=*/false,
                    /*M=*/strip_naux * nbf,
                    /*N=*/sub_nmo,
                    /*K=*/nbf,
                    /*alpha=*/1.0,
                    d_3c_strip,
                    nbf,
                    d_C_ptr,
                    sub_nmo,
                    /*beta=*/0.0,
                    d_B_chunk_out + p_rel * nbf * sub_nmo,
                    sub_nmo,
                    stream);
            }
            cur_sh = next_sh;
        }
        return;
    }

    const bool have_c_l1 = (c_shell_l1 != nullptr);
    const bool eff_use_sb = use_sb && have_c_l1;

    struct AuxCand {
        int p = 0;
        int l = 0;
        int np = 1;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    aux_cands.reserve(static_cast<std::size_t>(aux_sh_end - aux_sh_begin));
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        const double an = eff_use_sb ? sb->aux_schwarz_norm(p) : 1.0;
        if (eff_use_sb && !(an > 0.0)) continue;
        aux_cands.push_back({p, sp.l, gpu_ncart(sp.l), an});
    }
    if (aux_cands.empty()) return;
    if (eff_use_sb && aux_cands.size() > 1) {
        std::stable_sort(
            aux_cands.begin(), aux_cands.end(),
            [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
    }
    const double max_aux_norm = aux_cands.front().norm;
    const double abs_ps = std::abs(prescale);
    const std::size_t chunk_bf_base = aux_basis.shell2bf()[static_cast<std::size_t>(aux_sh_begin)];
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;
    int max_t2_ncart3 = 0;

    auto flush_batch = [&]() {
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
        upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
        ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

        if (n_t1 > 0) {
            const unsigned int grid = static_cast<unsigned int>(
                (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
            df_3c_half_transform_tier1_kernel<<<
                grid, kDf3cBatchThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data(),
                static_cast<int>(n_t1),
                chunk_bf_base,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                d_C_ptr,
                nbf, sub_nmo, rsh, prescale, tables_view,
                d_B_chunk_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const unsigned int grid =
                std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
            std::size_t stride = 0;
            double* cart_scr = nullptr;
            double* xform_scr = nullptr;
            if (max_t2_ncart3 > kDf3cHalfSmallCartCap) {
                stride = static_cast<std::size_t>(max_t2_ncart3);
                ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(grid) * stride, stream);
                ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(grid) * stride, stream);
                cart_scr = ws_impl.d_block_cart_scratch.data();
                xform_scr = ws_impl.d_block_xform_scratch.data();
            }
            df_3c_half_transform_tier2_kernel<<<
                grid, kDf3cBatchThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                chunk_bf_base,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                d_C_ptr,
                nbf, sub_nmo, rsh, prescale, tables_view,
                cart_scr, xform_scr, stride,
                d_B_chunk_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        tier1_tasks.clear();
        tier2_tasks.clear();
        max_t2_ncart3 = 0;
    };

    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        const auto ui = static_cast<std::size_t>(kp.i);
        const auto uj = static_cast<std::size_t>(kp.j);
        double c_pair_fac = 1.0;
        if (have_c_l1) {
            c_pair_fac = std::max(c_shell_l1[ui], c_shell_l1[uj]);
            if (!(c_pair_fac > 0.0)) continue;
        }

        double obs_fac = 0.0;
        if (eff_use_sb) {
            obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * c_pair_fac;
            if (max_aux_norm * obs_fac < eff_cutoff) continue;
        }

        const int li = obs_shells[ui].contr[0].l;
        const int lj = obs_shells[uj].contr[0].l;
        const int l_obs_sum = li + lj;
        const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);

        for (const auto& ac : aux_cands) {
            if (eff_use_sb && ac.norm * obs_fac < eff_cutoff) break;
            const Df3cContractTask t{ac.p, pair_idx};
            if (ac.l + l_obs_sum <= 4) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
                max_t2_ncart3 = std::max(max_t2_ncart3, ac.np * n_obs2);
            }
            if (tier1_tasks.size() + tier2_tasks.size() >= kMaxDf3cBatchTasksPerWave) {
                flush_batch();
            }
        }
    }
    flush_batch();
}

void rys_or_general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    double* v_aux_or_d_v,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, obs_basis, caller);
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_size(ndens, nbf2, caller);
    const std::size_t v_elems = checked_mul_size(ndens, naux, caller);

    if (ndens > 0 && d_elems > 0 && D_or_d_D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (!io_is_device) {
        validate_host_finite(D_or_d_D, d_elems, "D", caller);
    }
    if (v_elems > 0) {
        if (v_aux_or_d_v == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null v_aux_out buffer");
        }
        if (buffers_overlap(D_or_d_D, d_elems, v_aux_or_d_v, v_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": D and v_aux_out must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_to_aux_batch_gpu(
            ev, ndens, D_or_d_D, v_aux_or_d_v, io_is_device, ws, cutoff, dnorms_envelope);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (v_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                v_aux_or_d_v, 0, v_elems * sizeof(double), stream));
        } else {
            std::fill_n(v_aux_or_d_v, v_elems, 0.0);
        }
    }
    if (v_elems == 0 || d_elems == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* env_ptr = dnorms_envelope;
    if (env_ptr == nullptr && !io_is_device) {
        if (ndens == 1u) {
            local_env = compute_shell_block_norms(obs_basis, D_or_d_D);
        } else {
            local_env = compute_batch_shell_block_norms(obs_basis, ndens, D_or_d_D);
        }
        env_ptr = &local_env;
    }
    if (env_ptr != nullptr && !(env_ptr->global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign(rsh)) {
        auto_sb = build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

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
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    const bool use_sb_host = (env_ptr != nullptr) && use_sb;
    struct AuxCand {
        int p = 0;
        int l = 0;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    aux_cands.reserve(static_cast<std::size_t>(aux_cache.nshells));
    for (int p = 0; p < aux_cache.nshells; ++p) {
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        const double an = use_sb ? sb->aux_schwarz_norm(p) : 1.0;
        if (use_sb && !(an > 0.0)) continue;
        aux_cands.push_back({p, sp.l, an});
    }
    if (aux_cands.empty() || obs_cache.host_shell_pairs.empty()) return;
    if (use_sb && aux_cands.size() > 1) {
        std::stable_sort(
            aux_cands.begin(), aux_cands.end(),
            [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
    }
    const double max_aux_norm = aux_cands.front().norm;

    const std::size_t max_sub_by_mem =
        (!io_is_device && nbf2 > 0)
            ? std::max<std::size_t>(1u, kMaxDf3cBatchDeviceDoubles / nbf2)
            : static_cast<std::size_t>(kMaxDf3cBatchSubSize);
    const std::size_t sub_cap = std::min<std::size_t>(
        static_cast<std::size_t>(kMaxDf3cBatchSubSize),
        max_sub_by_mem);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const auto nsh_obs_u = static_cast<std::size_t>(obs_basis.nshells());
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    // Prepare persistent `E_tilde` cache and check whether AO-Hermite J-Engine applies
    std::vector<Df3cJEngineAuxCand> herm_aux_cands;
    herm_aux_cands.reserve(aux_cands.size());
    for (const auto& ac : aux_cands) {
        if (ac.l <= 4) {
            Df3cJEngineAuxCand hac{};
            hac.aux_sh = ac.p;
            hac.lp = ac.l;
            hac.scr_val = ac.norm;
            herm_aux_cands.push_back(hac);
        }
    }

    const bool have_e_cache =
        !herm_aux_cands.empty() && obs_cache.ensure_e_tilde_cache(tables_view, stream);

    std::vector<Df3cJEngineObsCand> herm_obs_cands;
    Df3cJEngineLcdSlices obs_lcd_slices{};
    const bool obs_sorted_by_scr = (env_ptr != nullptr && use_sb);
    std::size_t herm_d_per_dens_doubles = 0;
    if (have_e_cache) {
        std::array<std::vector<Df3cJEngineObsCand>, 9> obs_by_lcd;
        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            if (obs_cache.host_pair_e_offsets[static_cast<std::size_t>(pair_idx)] < 0) continue;
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const auto ui = static_cast<std::size_t>(kp.i);
            const auto uj = static_cast<std::size_t>(kp.j);
            const int li = obs_shells[ui].contr[0].l;
            const int lj = obs_shells[uj].contr[0].l;
            if (li > 4 || lj > 4) continue;

            double obs_sv = 1.0;
            if (env_ptr != nullptr) {
                const double w_l1 = (kp.i == kp.j)
                    ? env_ptr->pair_l1[ui * nsh_obs_u + ui]
                    : (env_ptr->pair_l1[ui * nsh_obs_u + uj] +
                       env_ptr->pair_l1[uj * nsh_obs_u + ui]);
                if (!(w_l1 > 0.0)) continue;
                if (use_sb) {
                    obs_sv = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * w_l1;
                    if (max_aux_norm * obs_sv < eff_cutoff) continue;
                }
            } else if (use_sb) {
                obs_sv = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps;
                if (!(obs_sv > 0.0)) continue;
            }

            const int l_cd = li + lj;
            const int nherm_cd = gpu_num_hermite(l_cd);
            Df3cJEngineObsCand hoc{};
            hoc.obs_pair_idx = pair_idx;
            hoc.l_cd = l_cd;
            hoc.herm_offset = static_cast<std::int64_t>(herm_d_per_dens_doubles);
            hoc.scr_val = obs_sv;
            obs_by_lcd[static_cast<std::size_t>(l_cd)].push_back(hoc);
            herm_d_per_dens_doubles +=
                static_cast<std::size_t>(kp.nprim_pairs) * static_cast<std::size_t>(nherm_cd);
        }

        herm_obs_cands.reserve(static_cast<std::size_t>(num_obs_pairs));
        for (int l_cd = 0; l_cd <= 8; ++l_cd) {
            auto& vec = obs_by_lcd[static_cast<std::size_t>(l_cd)];
            obs_lcd_slices.off[l_cd] = static_cast<int>(herm_obs_cands.size());
            if (obs_sorted_by_scr && vec.size() > 1) {
                std::stable_sort(
                    vec.begin(), vec.end(),
                    [](const Df3cJEngineObsCand& a, const Df3cJEngineObsCand& b) noexcept {
                        return a.scr_val > b.scr_val;
                    });
            }
            herm_obs_cands.insert(herm_obs_cands.end(), vec.begin(), vec.end());
        }
        obs_lcd_slices.off[9] = static_cast<int>(herm_obs_cands.size());
    }

    const bool use_hermite_j =
        have_e_cache && !herm_aux_cands.empty() && !herm_obs_cands.empty() &&
        (herm_d_per_dens_doubles * sub_cap <= kMaxJEngineHermDoubles);

    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;

    for (std::size_t d0 = 0; d0 < ndens; d0 += sub_cap) {
        const std::size_t sub_nd = std::min(sub_cap, ndens - d0);
        const double* d_D_sub = nullptr;
        double* d_v_sub = nullptr;
        if (!io_is_device) {
            ws_impl.d_D.upload(D_or_d_D + d0 * nbf2, sub_nd * nbf2, stream);
            ws_impl.d_aux_vec.zero(sub_nd * naux, stream);
            d_D_sub = ws_impl.d_D.data();
            d_v_sub = ws_impl.d_aux_vec.data();
        } else {
            d_D_sub = D_or_d_D + d0 * nbf2;
            d_v_sub = v_aux_or_d_v + d0 * naux;
        }

        if (use_hermite_j) {
            GpuScratchScope j_scratch(ws_impl.scratch_arena, stream);
            const std::size_t n_obs_h = herm_obs_cands.size();
            const std::size_t n_aux_h = herm_aux_cands.size();
            const std::size_t d_herm_elems = herm_d_per_dens_doubles * sub_nd;

            std::vector<Df3cJEngineObsCand> scaled_obs_cands = herm_obs_cands;
            for (auto& oc : scaled_obs_cands) {
                oc.herm_offset *= static_cast<std::int64_t>(sub_nd);
            }

            Df3cJEngineObsCand* d_obs_h = j_scratch.alloc<Df3cJEngineObsCand>(n_obs_h);
            Df3cJEngineAuxCand* d_aux_h = j_scratch.alloc<Df3cJEngineAuxCand>(n_aux_h);
            double* d_D_herm = j_scratch.alloc<double>(d_herm_elems);

            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_obs_h, scaled_obs_cands.data(),
                n_obs_h * sizeof(Df3cJEngineObsCand), cudaMemcpyHostToDevice, stream));
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_aux_h, herm_aux_cands.data(),
                n_aux_h * sizeof(Df3cJEngineAuxCand), cudaMemcpyHostToDevice, stream));

            // Step 1: O(N_obs^2) AO -> Hermite density pre-contraction
            const unsigned int pre_blocks = std::min<unsigned int>(
                static_cast<unsigned int>((n_obs_h + 3u) / 4u),
                static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count)));
            df_3c_to_aux_precontract_d_herm_kernel<<<pre_blocks, 128u, 0, stream>>>(
                d_obs_h, static_cast<int>(n_obs_h),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_pair_e_offsets.data(),
                obs_cache.d_e_tilde.data(),
                d_D_sub, static_cast<int>(sub_nd), nbf, prescale,
                /*compute_l1_on_device=*/(env_ptr == nullptr),
                use_sb, tables_view, d_D_herm);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            // Step 2: O(N_aux * N_obs^2) Hybrid Low-L / 4-Warp Hermite J-Engine
            const int target_blocks = std::max(1, 8 * ws_impl.multi_processor_count);
            const int split_k = std::clamp(
                target_blocks / std::max(1, static_cast<int>(n_aux_h)), 1, 16);
            if (sub_nd == 1u) {
                df_3c_to_aux_hermite_j_kernel<1><<<
                    dim3(static_cast<unsigned int>(n_aux_h), static_cast<unsigned int>(split_k)),
                    128u, 0, stream>>>(
                    d_aux_h, static_cast<int>(n_aux_h), split_k,
                    d_obs_h, obs_lcd_slices,
                    use_sb, obs_sorted_by_scr, eff_cutoff,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_D_herm, static_cast<int>(sub_nd), naux,
                    rsh, tables_view, d_v_sub);
            } else {
                df_3c_to_aux_hermite_j_kernel<kMaxDf3cBatchSubSize><<<
                    dim3(static_cast<unsigned int>(n_aux_h), static_cast<unsigned int>(split_k)),
                    128u, 0, stream>>>(
                    d_aux_h, static_cast<int>(n_aux_h), split_k,
                    d_obs_h, obs_lcd_slices,
                    use_sb, obs_sorted_by_scr, eff_cutoff,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_D_herm, static_cast<int>(sub_nd), naux,
                    rsh, tables_view, d_v_sub);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        auto flush_batch = [&]() {
            const std::size_t n_t1 = tier1_tasks.size();
            const std::size_t n_t2 = tier2_tasks.size();
            if (n_t1 + n_t2 == 0) return;

            upload_buf.clear();
            upload_buf.reserve(n_t1 + n_t2);
            upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
            upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                df_3c_to_aux_batch_tier1_kernel<<<
                    grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_D_sub,
                    static_cast<int>(sub_nd),
                    nbf, naux, rsh, prescale, tables_view,
                    d_v_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                df_3c_to_aux_batch_tier2_kernel<<<
                    grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_D_sub,
                    static_cast<int>(sub_nd),
                    nbf, naux, rsh, prescale, tables_view,
                    d_v_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            tier1_tasks.clear();
            tier2_tasks.clear();
        };

        const bool need_rys_fallback =
            !use_hermite_j || (aux_cache.max_l > 4) || (obs_cache.max_l > 4) ||
            (aux_cache.max_l + 2 * obs_cache.max_l > 10);
        if (need_rys_fallback) {
            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                const auto ui = static_cast<std::size_t>(kp.i);
                const auto uj = static_cast<std::size_t>(kp.j);
                double obs_fac = 0.0;
                if (env_ptr != nullptr) {
                    const double w_l1 = (kp.i == kp.j)
                        ? env_ptr->pair_l1[ui * nsh_obs_u + ui]
                        : (env_ptr->pair_l1[ui * nsh_obs_u + uj] +
                           env_ptr->pair_l1[uj * nsh_obs_u + ui]);
                    if (!(w_l1 > 0.0)) continue;
                    if (use_sb_host) {
                        obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * w_l1;
                        if (max_aux_norm * obs_fac < eff_cutoff) continue;
                    }
                }

                const int li = obs_shells[ui].contr[0].l;
                const int lj = obs_shells[uj].contr[0].l;
                const int l_obs_sum = li + lj;
                const bool obs_covered = use_hermite_j && (li <= 4 && lj <= 4);
                for (const auto& ac : aux_cands) {
                    if (use_sb_host && ac.norm * obs_fac < eff_cutoff) break;
                    if (obs_covered && ac.l <= 4 && ac.l + l_obs_sum <= 10) continue;
                    const Df3cContractTask t{ac.p, pair_idx};
                    if (ac.l + l_obs_sum <= 4) {
                        tier1_tasks.push_back(t);
                    } else {
                        tier2_tasks.push_back(t);
                    }
                    if (tier1_tasks.size() + tier2_tasks.size() >= kMaxDf3cBatchTasksPerWave) {
                        flush_batch();
                    }
                }
            }
            flush_batch();
        }

        if (!io_is_device) {
            ws_impl.d_aux_vec.download(v_aux_or_d_v + d0 * naux, sub_nd * naux, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void rys_or_general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_or_d_c,
    double* J_or_d_J,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t c_elems = checked_mul_size(nvecs, naux, caller);
    const std::size_t j_elems = checked_mul_size(nvecs, nbf2, caller);

    if (nvecs > 0 && c_elems > 0 && c_aux_or_d_c == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null c_aux buffer");
    }
    if (!io_is_device) {
        validate_host_finite(c_aux_or_d_c, c_elems, "c_aux", caller);
    }
    if (j_elems > 0) {
        if (J_or_d_J == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null J_out buffer");
        }
        if (buffers_overlap(c_aux_or_d_c, c_elems, J_or_d_J, j_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": c_aux and J_out must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_from_aux_batch_gpu(
            ev, nvecs, c_aux_or_d_c, J_or_d_J, io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (j_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                J_or_d_J, 0, j_elems * sizeof(double), stream));
        } else {
            std::fill_n(J_or_d_J, j_elems, 0.0);
        }
    }
    if (j_elems == 0 || c_elems == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign(rsh)) {
        auto_sb = build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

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
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);
    if (obs_cache.host_shell_pairs.empty()) return;

    const int nsh_aux = aux_cache.nshells;
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const bool use_sb_any = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    const bool use_sb = !io_is_device && use_sb_any;

    const std::size_t max_sub_by_mem =
        (!io_is_device && nbf2 > 0)
            ? std::max<std::size_t>(1u, kMaxDf3cBatchDeviceDoubles / nbf2)
            : static_cast<std::size_t>(kMaxDf3cBatchSubSize);
    const std::size_t sub_cap = std::min<std::size_t>(
        static_cast<std::size_t>(kMaxDf3cBatchSubSize),
        max_sub_by_mem);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    // Build reusable AO-Hermite J-Engine orbital pair lists (`l_cd <= 2`, `3..6`, `7..8`)
    const bool have_e_cache = obs_cache.ensure_e_tilde_cache(tables_view, stream);
    std::vector<Df3cJEngineObsCand> herm_obs_le2;
    std::vector<Df3cJEngineObsCand> herm_obs_36;
    std::vector<Df3cJEngineObsCand> herm_obs_78;
    if (have_e_cache) {
        herm_obs_le2.reserve(static_cast<std::size_t>(num_obs_pairs));
        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            if (obs_cache.host_pair_e_offsets[static_cast<std::size_t>(pair_idx)] < 0) continue;
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const int li = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
            const int lj = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
            if (li > 4 || lj > 4) continue;
            const double obs_sv =
                use_sb_any ? (sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps) : 1.0;
            if (use_sb_any && !(obs_sv > 0.0)) continue;
            Df3cJEngineObsCand hoc{};
            hoc.obs_pair_idx = pair_idx;
            hoc.l_cd = li + lj;
            hoc.scr_val = obs_sv;
            if (hoc.l_cd <= 2) {
                herm_obs_le2.push_back(hoc);
            } else if (hoc.l_cd <= 6) {
                herm_obs_36.push_back(hoc);
            } else {
                herm_obs_78.push_back(hoc);
            }
        }
    }

    struct WeightedAuxCand {
        int p = 0;
        int l = 0;
        double weighted_norm = 0.0;
    };
    std::vector<WeightedAuxCand> aux_cands;
    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;

    for (std::size_t v0 = 0; v0 < nvecs; v0 += sub_cap) {
        const std::size_t sub_nv = std::min(sub_cap, nvecs - v0);

        aux_cands.clear();
        aux_cands.reserve(static_cast<std::size_t>(nsh_aux));
        std::array<std::vector<Df3cJEngineAuxCand>, 5> herm_aux_by_lp;
        std::size_t c_herm_per_vec_doubles = 0;

        for (int p = 0; p < nsh_aux; ++p) {
            const auto sp_u = static_cast<std::size_t>(p);
            const auto& sp = aux_cache.host_shells[sp_u];
            if (sp.nprim_pairs <= 0) continue;
            if (!io_is_device) {
                const std::size_t sz_p = aux_basis.shell_size(p);
                const std::size_t bf_p = aux_sh2bf[sp_u];
                double env_l1 = 0.0;
                for (std::size_t v_rel = 0; v_rel < sub_nv; ++v_rel) {
                    const double* c_v = c_aux_or_d_c + (v0 + v_rel) * naux + bf_p;
                    double s_l1 = 0.0;
                    for (std::size_t a = 0; a < sz_p; ++a) s_l1 += std::abs(c_v[a]);
                    env_l1 = std::max(env_l1, s_l1);
                }
                if (!(env_l1 > 0.0)) continue;
                const double an = use_sb_any ? sb->aux_schwarz_norm(p) : 1.0;
                const double wn = use_sb ? (an * env_l1) : env_l1;
                if (use_sb && !(wn > 0.0)) continue;
                aux_cands.push_back({p, sp.l, wn});
                if (have_e_cache && sp.l <= 4) {
                    Df3cJEngineAuxCand hac{};
                    hac.aux_sh = p;
                    hac.lp = sp.l;
                    hac.herm_offset = static_cast<std::int64_t>(c_herm_per_vec_doubles * sub_nv);
                    hac.scr_val = use_sb ? wn : 1.0;
                    herm_aux_by_lp[static_cast<std::size_t>(sp.l)].push_back(hac);
                    c_herm_per_vec_doubles +=
                        static_cast<std::size_t>(sp.nprim_pairs) *
                        static_cast<std::size_t>(gpu_num_hermite(sp.l));
                }
            } else {
                const double an = use_sb_any ? sb->aux_schwarz_norm(p) : 1.0;
                if (use_sb_any && !(an > 0.0)) continue;
                aux_cands.push_back({p, sp.l, 1.0});
                if (have_e_cache && sp.l <= 4) {
                    Df3cJEngineAuxCand hac{};
                    hac.aux_sh = p;
                    hac.lp = sp.l;
                    hac.herm_offset = static_cast<std::int64_t>(c_herm_per_vec_doubles * sub_nv);
                    hac.scr_val = an;
                    herm_aux_by_lp[static_cast<std::size_t>(sp.l)].push_back(hac);
                    c_herm_per_vec_doubles +=
                        static_cast<std::size_t>(sp.nprim_pairs) *
                        static_cast<std::size_t>(gpu_num_hermite(sp.l));
                }
            }
        }
        if (aux_cands.empty()) continue;
        if (use_sb && aux_cands.size() > 1) {
            std::stable_sort(
                aux_cands.begin(), aux_cands.end(),
                [](const WeightedAuxCand& a, const WeightedAuxCand& b) noexcept {
                    return a.weighted_norm > b.weighted_norm;
                });
        }
        const double max_wn = aux_cands.front().weighted_norm;

        const bool aux_sorted_by_scr = (!io_is_device && use_sb);
        std::vector<Df3cJEngineAuxCand> herm_aux_cands;
        Df3cJEngineLpSlices aux_lp_slices{};
        herm_aux_cands.reserve(aux_cands.size());
        for (int lp = 0; lp <= 4; ++lp) {
            auto& vec = herm_aux_by_lp[static_cast<std::size_t>(lp)];
            aux_lp_slices.off[lp] = static_cast<int>(herm_aux_cands.size());
            if (aux_sorted_by_scr && vec.size() > 1) {
                std::stable_sort(
                    vec.begin(), vec.end(),
                    [](const Df3cJEngineAuxCand& a, const Df3cJEngineAuxCand& b) noexcept {
                        return a.scr_val > b.scr_val;
                    });
            }
            herm_aux_cands.insert(herm_aux_cands.end(), vec.begin(), vec.end());
        }
        aux_lp_slices.off[5] = static_cast<int>(herm_aux_cands.size());

        const double* d_c_sub = nullptr;
        double* d_J_sub = nullptr;
        if (!io_is_device) {
            ws_impl.d_aux_vec.upload(c_aux_or_d_c + v0 * naux, sub_nv * naux, stream);
            ws_impl.d_J.zero(sub_nv * nbf2, stream);
            d_c_sub = ws_impl.d_aux_vec.data();
            d_J_sub = ws_impl.d_J.data();
        } else {
            d_c_sub = c_aux_or_d_c + v0 * naux;
            d_J_sub = J_or_d_J + v0 * nbf2;
        }

        const bool use_hermite_j =
            have_e_cache && !herm_aux_cands.empty() &&
            (!herm_obs_le2.empty() || !herm_obs_36.empty() || !herm_obs_78.empty()) &&
            (c_herm_per_vec_doubles * sub_nv <= kMaxJEngineHermDoubles);

        if (use_hermite_j) {
            GpuScratchScope j_scratch(ws_impl.scratch_arena, stream);
            const std::size_t n_aux_h = herm_aux_cands.size();
            const std::size_t c_herm_elems = std::max<std::size_t>(1u, c_herm_per_vec_doubles * sub_nv);

            Df3cJEngineAuxCand* d_aux_h = j_scratch.alloc<Df3cJEngineAuxCand>(n_aux_h);
            double* d_C_herm = j_scratch.alloc<double>(c_herm_elems);
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_aux_h, herm_aux_cands.data(),
                n_aux_h * sizeof(Df3cJEngineAuxCand), cudaMemcpyHostToDevice, stream));

            // Step 1: O(N_aux) auxiliary vector -> Hermite pre-contraction + optional GPU env_l1
            const unsigned int pre_blocks = std::min<unsigned int>(
                static_cast<unsigned int>((n_aux_h + 3u) / 4u),
                static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count)));
            df_3c_from_aux_precontract_c_herm_kernel<<<pre_blocks, 128u, 0, stream>>>(
                d_aux_h, static_cast<int>(n_aux_h),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                d_c_sub, static_cast<int>(sub_nv), naux,
                /*compute_l1_on_device=*/io_is_device,
                use_sb_any, tables_view, d_C_herm);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            // Step 2: O(N_obs^2 * N_aux) atomic-free Hybrid Low-L / 4-Warp Hermite J-Engine
            if (!herm_obs_le2.empty()) {
                Df3cJEngineObsCand* d_obs_le2 =
                    j_scratch.alloc<Df3cJEngineObsCand>(herm_obs_le2.size());
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    d_obs_le2, herm_obs_le2.data(),
                    herm_obs_le2.size() * sizeof(Df3cJEngineObsCand),
                    cudaMemcpyHostToDevice, stream));
                const unsigned int grid = std::min<unsigned int>(
                    static_cast<unsigned int>(herm_obs_le2.size()),
                    static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count)));
                df_3c_from_aux_hermite_j_kernel<10, 16, 35, 4, 1280><<<grid, 128u, 0, stream>>>(
                    d_obs_le2, static_cast<int>(herm_obs_le2.size()),
                    d_aux_h, aux_lp_slices,
                    use_sb_any, aux_sorted_by_scr, eff_cutoff,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    d_C_herm,
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    obs_cache.d_pair_e_offsets.data(),
                    obs_cache.d_e_tilde.data(),
                    static_cast<int>(sub_nv), nbf, prescale,
                    rsh, tables_view, d_J_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (!herm_obs_36.empty()) {
                Df3cJEngineObsCand* d_obs_36 =
                    j_scratch.alloc<Df3cJEngineObsCand>(herm_obs_36.size());
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    d_obs_36, herm_obs_36.data(),
                    herm_obs_36.size() * sizeof(Df3cJEngineObsCand),
                    cudaMemcpyHostToDevice, stream));
                const unsigned int grid = std::min<unsigned int>(
                    static_cast<unsigned int>(herm_obs_36.size()),
                    static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count)));
                df_3c_from_aux_hermite_j_kernel<84, 100, 84, 6, 1280><<<grid, 128u, 0, stream>>>(
                    d_obs_36, static_cast<int>(herm_obs_36.size()),
                    d_aux_h, aux_lp_slices,
                    use_sb_any, aux_sorted_by_scr, eff_cutoff,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    d_C_herm,
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    obs_cache.d_pair_e_offsets.data(),
                    obs_cache.d_e_tilde.data(),
                    static_cast<int>(sub_nv), nbf, prescale,
                    rsh, tables_view, d_J_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (!herm_obs_78.empty()) {
                Df3cJEngineObsCand* d_obs_78 =
                    j_scratch.alloc<Df3cJEngineObsCand>(herm_obs_78.size());
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    d_obs_78, herm_obs_78.data(),
                    herm_obs_78.size() * sizeof(Df3cJEngineObsCand),
                    cudaMemcpyHostToDevice, stream));
                const unsigned int grid = std::min<unsigned int>(
                    static_cast<unsigned int>(herm_obs_78.size()),
                    static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count)));
                df_3c_from_aux_hermite_j_kernel<165, 225, 165, 8, 1144><<<grid, 128u, 0, stream>>>(
                    d_obs_78, static_cast<int>(herm_obs_78.size()),
                    d_aux_h, aux_lp_slices,
                    use_sb_any, aux_sorted_by_scr, eff_cutoff,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    d_C_herm,
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    obs_cache.d_pair_e_offsets.data(),
                    obs_cache.d_e_tilde.data(),
                    static_cast<int>(sub_nv), nbf, prescale,
                    rsh, tables_view, d_J_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        auto flush_batch = [&]() {
            const std::size_t n_t1 = tier1_tasks.size();
            const std::size_t n_t2 = tier2_tasks.size();
            if (n_t1 + n_t2 == 0) return;

            upload_buf.clear();
            upload_buf.reserve(n_t1 + n_t2);
            upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
            upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                df_3c_from_aux_batch_tier1_kernel<<<
                    grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_sub,
                    static_cast<int>(sub_nv),
                    nbf, naux, rsh, prescale, tables_view,
                    d_J_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                df_3c_from_aux_batch_tier2_kernel<<<
                    grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_sub,
                    static_cast<int>(sub_nv),
                    nbf, naux, rsh, prescale, tables_view,
                    d_J_sub);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            tier1_tasks.clear();
            tier2_tasks.clear();
        };

        const bool need_rys_fallback =
            !use_hermite_j || (aux_cache.max_l > 4) || (obs_cache.max_l > 4) ||
            (aux_cache.max_l + 2 * obs_cache.max_l > 10);
        if (need_rys_fallback) {
            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                double obs_fac = 0.0;
                if (use_sb) {
                    obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps;
                    if (max_wn * obs_fac < eff_cutoff) continue;
                }

                const int li = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
                const int lj = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
                const int l_obs_sum = li + lj;
                const bool obs_covered = use_hermite_j && (li <= 4 && lj <= 4);
                for (const auto& ac : aux_cands) {
                    if (use_sb && ac.weighted_norm * obs_fac < eff_cutoff) break;
                    if (obs_covered && ac.l <= 4 && ac.l + l_obs_sum <= 10) continue;
                    const Df3cContractTask t{ac.p, pair_idx};
                    if (ac.l + l_obs_sum <= 4) {
                        tier1_tasks.push_back(t);
                    } else {
                        tier2_tasks.push_back(t);
                    }
                    if (tier1_tasks.size() + tier2_tasks.size() >= kMaxDf3cBatchTasksPerWave) {
                        flush_batch();
                    }
                }
            }
            flush_batch();
        }

        if (!io_is_device) {
            ws_impl.d_J.download(J_or_d_J + v0 * nbf2, sub_nv * nbf2, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void rys_or_general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_elems = checked_mul_size(nbf, nmo, caller);
    const std::size_t b_elems = checked_mul_size(naux_sub, c_elems, caller);

    if (c_elems > 0 && C_mo_or_d == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null C_mo buffer");
    }
    if (!io_is_device) {
        validate_host_finite(C_mo_or_d, c_elems, "C_mo", caller);
    }
    if (b_elems > 0) {
        if (B_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null B_out buffer");
        }
        if (buffers_overlap(C_mo_or_d, c_elems, B_out_or_d, b_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": C_mo and B_out buffers must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_half_transform_aux_range_gpu(
            ev, aux_sh_begin, aux_sh_end, C_mo_or_d, nmo, B_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (b_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                B_out_or_d, 0, b_elems * sizeof(double), stream));
        } else {
            std::fill_n(B_out_or_d, b_elems, 0.0);
        }
    }
    if (b_elems == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign(rsh)) {
        auto_sb = build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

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
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);
    if (obs_cache.host_shell_pairs.empty()) return;

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    if (io_is_device) {
        eval_df3c_half_transform_chunk_to_device(
            aux_basis, obs_basis, aux_sh_begin, aux_sh_end,
            sb, sb_scale, use_sb, eff_cutoff,
            /*c_shell_l1=*/nullptr, rsh, prescale, nmo,
            B_out_or_d, ws, C_mo_or_d);
        return;
    }

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const std::size_t global_aux_bf0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    std::size_t max_aux_shell_dim = 1u;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_aux_shell_dim = std::max(max_aux_shell_dim, aux_basis.shell_size(p));
    }
    const std::size_t min_per_mo = max_aux_shell_dim * nbf;
    const std::size_t mo_chunk_cap =
        (min_per_mo > 0)
            ? std::max<std::size_t>(1u, std::min(nmo, kMaxDf3cBatchDeviceDoubles / min_per_mo))
            : nmo;

    std::vector<double> host_b_sub;

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_chunk_cap) {
        const std::size_t sub_nmo = std::min(mo_chunk_cap, nmo - m0);
        const bool full_mo = (sub_nmo == nmo);

        const std::vector<double> c_shell_l1 =
            compute_shell_mo_col_l1_max(obs_basis, C_mo_or_d, nmo, m0, m0 + sub_nmo);
        double max_c_l1 = 0.0;
        for (const double v : c_shell_l1) max_c_l1 = std::max(max_c_l1, v);
        if (!(max_c_l1 > 0.0)) continue;

        slice_matrix_cols_to_device(
            C_mo_or_d, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, ws_impl.d_D, stream);

        const std::size_t plane_elems = nbf * sub_nmo;
        int cur_aux = aux_sh_begin;
        while (cur_aux < aux_sh_end) {
            int next_aux = cur_aux + 1;
            while (next_aux < aux_sh_end) {
                const std::size_t cand_naux = aux_basis.shell_range_nbf(cur_aux, next_aux + 1);
                if (cand_naux * plane_elems > kMaxDf3cBatchDeviceDoubles) break;
                ++next_aux;
            }

            const std::size_t chunk_naux = aux_basis.shell_range_nbf(cur_aux, next_aux);
            const std::size_t chunk_bf_base = aux_sh2bf[static_cast<std::size_t>(cur_aux)];
            const std::size_t chunk_elems = chunk_naux * plane_elems;
            if (chunk_elems == 0) {
                cur_aux = next_aux;
                continue;
            }

            ws_impl.d_df_out.ensure(chunk_elems, stream);
            eval_df3c_half_transform_chunk_to_device(
                aux_basis, obs_basis, cur_aux, next_aux,
                sb, sb_scale, use_sb, eff_cutoff,
                c_shell_l1.data(), rsh, prescale, sub_nmo,
                ws_impl.d_df_out.data(), ws);

            const std::size_t rel_p0 = chunk_bf_base - global_aux_bf0;
            if (full_mo) {
                ws_impl.d_df_out.download(
                    B_out_or_d + rel_p0 * nbf * nmo, chunk_elems, stream);
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                host_b_sub.resize(chunk_elems);
                ws_impl.d_df_out.download(host_b_sub.data(), chunk_elems, stream);
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                const std::size_t rows = chunk_naux * nbf;
                double* dst_base = B_out_or_d + rel_p0 * nbf * nmo + m0;
                for (std::size_t r = 0; r < rows; ++r) {
                    std::copy_n(
                        host_b_sub.data() + r * sub_nmo,
                        sub_nmo,
                        dst_base + r * nmo);
                }
            }

            cur_aux = next_aux;
        }
    }
}

}  // namespace detail

void contract_3c_to_aux_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* v_aux_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev, ndens, D_batch, v_aux_batch_out, /*io_is_device=*/false,
        ws, cutoff, dnorms_envelope, "libaoint::gpu::contract_3c_to_aux_batch");
}

void contract_3c_from_aux_batch(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch,
    double* J_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev, nvecs, c_aux_batch, J_batch_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_from_aux_batch");
}

void contract_3c_half_transform(
    const Evaluator& ev,
    const double* C_mo,
    std::size_t nmo,
    double* B_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_half_transform: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    contract_3c_half_transform_aux_range(
        ev, 0, aux_basis.nshells(), C_mo, nmo, B_out, ws, cutoff);
}

void contract_3c_half_transform_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_half_transform_aux_range_gpu(
        ev, aux_sh_begin, aux_sh_end, C_mo, nmo, B_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_half_transform_aux_range");
}

}  // namespace libaoint::gpu
