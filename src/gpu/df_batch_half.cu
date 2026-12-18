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
    if (sb == nullptr && env_ptr != nullptr && eff_cutoff > 0.0 &&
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

    const bool use_sb =
        (env_ptr != nullptr) && (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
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
                if (use_sb) {
                    obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * w_l1;
                    if (max_aux_norm * obs_fac < eff_cutoff) continue;
                }
            }

            const int l_obs_sum = obs_shells[ui].contr[0].l + obs_shells[uj].contr[0].l;
            for (const auto& ac : aux_cands) {
                if (use_sb && ac.norm * obs_fac < eff_cutoff) break;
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
    if (!io_is_device && sb == nullptr && eff_cutoff > 0.0 &&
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
    const bool use_sb = !io_is_device && (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());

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
                const double wn = use_sb ? (sb->aux_schwarz_norm(p) * env_l1) : env_l1;
                if (use_sb && !(wn > 0.0)) continue;
                aux_cands.push_back({p, sp.l, wn});
            } else {
                aux_cands.push_back({p, sp.l, 1.0});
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

        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            double obs_fac = 0.0;
            if (use_sb) {
                obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps;
                if (max_wn * obs_fac < eff_cutoff) continue;
            }

            const int l_obs_sum =
                obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
            for (const auto& ac : aux_cands) {
                if (use_sb && ac.weighted_norm * obs_fac < eff_cutoff) break;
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
    if (!io_is_device && sb == nullptr && eff_cutoff > 0.0 &&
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

    if (io_is_device) {
        eval_df3c_half_transform_chunk_to_device(
            aux_basis, obs_basis, aux_sh_begin, aux_sh_end,
            /*sb=*/nullptr, 1.0, /*use_sb=*/false, eff_cutoff,
            /*c_shell_l1=*/nullptr, rsh, prescale, nmo,
            B_out_or_d, ws, C_mo_or_d);
        return;
    }

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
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
