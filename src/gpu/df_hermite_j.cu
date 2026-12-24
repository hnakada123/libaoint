// SPDX-License-Identifier: Apache-2.0
//
// CUDA McMurchie-Davidson AO-Hermite J-Engine (`to_aux` & `from_aux`,
// `lp, li, lj <= 4, L <= 10`) and asynchronous device MO-shell L1 norm kernel.

#include "df_hermite_j.hpp"

#include "libaoint/context.h"
#include "libaoint/schwarz.h"

#include "md_block_kernels.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

// Computes per-shell MO column L1 envelope asynchronously on GPU:
// `out_shell_l1[s] = max_{m < sub_nmo} sum_{a < dim_s} |d_C[(bf_s + a) * sub_nmo + m]|`.
__global__ __launch_bounds__(128) void df_3c_compute_device_mo_shell_l1_kernel(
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
// `\hat{E}^P * bp.pref * half_inv^{spow}` into `d_C_herm`.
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

template <int MaxNHermCd, int MaxDimCd, int MaxTuv, int MaxTuvOrd, int RPoolDoubles>
void launch_from_aux_bucket(
    const std::vector<Df3cJEngineObsCand>& obs_vec,
    const Df3cJEngineAuxCand* d_aux_h,
    const Df3cJEngineLpSlices& aux_lp_slices,
    bool use_sb_any,
    bool aux_sorted_by_scr,
    double eff_cutoff,
    const double* d_C_herm,
    std::size_t sub_nv,
    std::size_t nbf,
    double prescale,
    const GpuRshParams& rsh,
    double* d_J_sub,
    unsigned int max_grid,
    GpuScratchScope& j_scratch,
    const GpuWorkspaceImpl& ws_impl)
{
    if (obs_vec.empty()) return;
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    Df3cJEngineObsCand* d_obs = j_scratch.upload(obs_vec.data(), obs_vec.size());
    const unsigned int grid =
        std::min<unsigned int>(static_cast<unsigned int>(obs_vec.size()), max_grid);
    df_3c_from_aux_hermite_j_kernel<
        MaxNHermCd, MaxDimCd, MaxTuv, MaxTuvOrd, RPoolDoubles><<<grid, 128u, 0, stream>>>(
        d_obs, static_cast<int>(obs_vec.size()),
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
        rsh, *ws_impl.tables, d_J_sub);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void launch_df3c_compute_device_mo_shell_l1(
    int nshells,
    const GpuShellData* d_shells,
    const double* d_C,
    std::size_t sub_nmo,
    double* d_out_shell_l1,
    cudaStream_t stream)
{
    if (nshells <= 0) return;
    df_3c_compute_device_mo_shell_l1_kernel<<<
        static_cast<unsigned int>(nshells), 128u, 0, stream>>>(
        nshells, d_shells, d_C, sub_nmo, d_out_shell_l1);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void Df3cToAuxHermitePlan::prepare(
    const BasisContext& obs_basis,
    const ShellBlockNorms* env_ptr,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb_in,
    double eff_cutoff_in,
    double abs_ps,
    const std::vector<Df3cJEngineAuxCand>& aux_cands_in,
    double max_aux_norm,
    std::size_t sub_cap,
    GpuWorkspaceImpl& ws_impl)
{
    aux_cands = aux_cands_in;
    obs_cands.clear();
    obs_lcd_slices = {};
    obs_sorted_by_scr = (env_ptr != nullptr && use_sb_in);
    use_sb = use_sb_in;
    eff_cutoff = eff_cutoff_in;
    herm_d_per_dens_doubles = 0;
    active = false;

    auto& obs_cache = ws_impl.basis_cache;
    const bool have_e_cache =
        !aux_cands.empty() && obs_cache.ensure_e_tilde_cache(*ws_impl.tables, ws_impl.stream);
    if (!have_e_cache) return;

    const auto nsh_obs_u = static_cast<std::size_t>(obs_basis.nshells());
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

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

    obs_cands.reserve(static_cast<std::size_t>(num_obs_pairs));
    for (int l_cd = 0; l_cd <= 8; ++l_cd) {
        auto& vec = obs_by_lcd[static_cast<std::size_t>(l_cd)];
        obs_lcd_slices.off[l_cd] = static_cast<int>(obs_cands.size());
        if (obs_sorted_by_scr && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const Df3cJEngineObsCand& a, const Df3cJEngineObsCand& b) noexcept {
                    return a.scr_val > b.scr_val;
                });
        }
        obs_cands.insert(obs_cands.end(), vec.begin(), vec.end());
    }
    obs_lcd_slices.off[9] = static_cast<int>(obs_cands.size());

    active = !aux_cands.empty() && !obs_cands.empty() &&
             (herm_d_per_dens_doubles * sub_cap <= kMaxJEngineHermDoubles);
}

void Df3cToAuxHermitePlan::execute_sub_batch(
    const double* d_D_sub,
    std::size_t sub_nd,
    std::size_t nbf,
    std::size_t naux,
    double prescale,
    const GpuRshParams& rsh,
    bool compute_l1_on_device,
    double* d_v_sub,
    GpuWorkspaceImpl& ws_impl) const
{
    if (!active) return;
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    const GpuMathTablesView tables_view = *ws_impl.tables;

    GpuScratchScope j_scratch(ws_impl.scratch_arena, stream);
    const std::size_t n_obs_h = obs_cands.size();
    const std::size_t n_aux_h = aux_cands.size();
    const std::size_t d_herm_elems = herm_d_per_dens_doubles * sub_nd;

    std::vector<Df3cJEngineObsCand> scaled_obs_cands = obs_cands;
    for (auto& oc : scaled_obs_cands) {
        oc.herm_offset *= static_cast<std::int64_t>(sub_nd);
    }

    Df3cJEngineObsCand* d_obs_h = j_scratch.upload(scaled_obs_cands.data(), n_obs_h);
    Df3cJEngineAuxCand* d_aux_h = j_scratch.upload(aux_cands.data(), n_aux_h);
    double* d_D_herm = j_scratch.alloc<double>(d_herm_elems);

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
        compute_l1_on_device, use_sb, tables_view, d_D_herm);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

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

void Df3cFromAuxHermitePlan::prepare_obs(
    const BasisContext& obs_basis,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb_any,
    double abs_ps,
    GpuWorkspaceImpl& ws_impl)
{
    obs_le2.clear();
    obs_36.clear();
    obs_78.clear();
    auto& obs_cache = ws_impl.basis_cache;
    have_e_cache = obs_cache.ensure_e_tilde_cache(*ws_impl.tables, ws_impl.stream);
    if (!have_e_cache) return;

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    obs_le2.reserve(static_cast<std::size_t>(num_obs_pairs));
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
            obs_le2.push_back(hoc);
        } else if (hoc.l_cd <= 6) {
            obs_36.push_back(hoc);
        } else {
            obs_78.push_back(hoc);
        }
    }
}

bool Df3cFromAuxHermitePlan::execute_sub_batch(
    const std::vector<Df3cJEngineAuxCand>& herm_aux_cands,
    const Df3cJEngineLpSlices& aux_lp_slices,
    std::size_t c_herm_per_vec_doubles,
    bool use_sb_any,
    bool aux_sorted_by_scr,
    double eff_cutoff,
    bool io_is_device,
    const double* d_c_sub,
    std::size_t sub_nv,
    std::size_t nbf,
    std::size_t naux,
    double prescale,
    const GpuRshParams& rsh,
    double* d_J_sub,
    GpuWorkspaceImpl& ws_impl) const
{
    if (!have_e_cache || herm_aux_cands.empty() || !has_obs() ||
        c_herm_per_vec_doubles * sub_nv > kMaxJEngineHermDoubles) {
        return false;
    }

    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const GpuMathTablesView tables_view = *ws_impl.tables;

    GpuScratchScope j_scratch(ws_impl.scratch_arena, stream);
    const std::size_t n_aux_h = herm_aux_cands.size();
    const std::size_t c_herm_elems = std::max<std::size_t>(1u, c_herm_per_vec_doubles * sub_nv);

    Df3cJEngineAuxCand* d_aux_h = j_scratch.upload(herm_aux_cands.data(), n_aux_h);
    double* d_C_herm = j_scratch.alloc<double>(c_herm_elems);

    const unsigned int max_grid =
        static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count));
    const unsigned int pre_blocks =
        std::min<unsigned int>(static_cast<unsigned int>((n_aux_h + 3u) / 4u), max_grid);
    df_3c_from_aux_precontract_c_herm_kernel<<<pre_blocks, 128u, 0, stream>>>(
        d_aux_h, static_cast<int>(n_aux_h),
        aux_cache.d_shells.data(),
        aux_cache.d_prim_pairs.data(),
        d_c_sub, static_cast<int>(sub_nv), naux,
        /*compute_l1_on_device=*/io_is_device,
        use_sb_any, tables_view, d_C_herm);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    launch_from_aux_bucket<10, 16, 35, 4, 1280>(
        obs_le2, d_aux_h, aux_lp_slices, use_sb_any, aux_sorted_by_scr, eff_cutoff,
        d_C_herm, sub_nv, nbf, prescale, rsh, d_J_sub, max_grid, j_scratch, ws_impl);
    launch_from_aux_bucket<84, 100, 84, 6, 1280>(
        obs_36, d_aux_h, aux_lp_slices, use_sb_any, aux_sorted_by_scr, eff_cutoff,
        d_C_herm, sub_nv, nbf, prescale, rsh, d_J_sub, max_grid, j_scratch, ws_impl);
    launch_from_aux_bucket<165, 225, 165, 8, 1144>(
        obs_78, d_aux_h, aux_lp_slices, use_sb_any, aux_sorted_by_scr, eff_cutoff,
        d_C_herm, sub_nv, nbf, prescale, rsh, d_J_sub, max_grid, j_scratch, ws_impl);
    return true;
}

}  // namespace libaoint::gpu::detail
