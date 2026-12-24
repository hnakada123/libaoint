// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`deriv_order == 0`) 2-pass separated batched-DGEMM
// pipeline kernels and host orchestrator.

#include "df/df_3c_d0_common.cuh"

#include "core/driver_common.hpp"
#include "core/linalg.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace libaoint::gpu::detail {

namespace {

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
template <int MaxNHermL, int RStride>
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
                        eval_rsh_hermite_r8_fast_strided_device<false, RStride>(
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
                            eval_rsh_hermite_r8_fast_strided_device<false, RStride>(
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
                            eval_rsh_hermite_r8_fast_strided_device<false, RStride>(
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
                const int max_wave_cap = (kRCols < 16) ? kRCols : 16;
                const int n_wave = (rem < max_wave_cap) ? rem : max_wave_cap;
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
                            eval_rsh_hermite_r8_fast_strided_device<false, RStride>(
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

}  // namespace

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

    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((ab_count + 15) / 16));

    for (int ob_off = 0; ob_off < ob_count; ob_off += chunk_cap) {
        const int cur_obs = std::min(chunk_cap, ob_count - ob_off);
        const Df3cObsPairCandD0* d_ob_chunk = d_ob + ob_off;
        const unsigned int gx = static_cast<unsigned int>(cur_obs);

        for (int ik = 0; ik < ob_max_nprim; ++ik) {
            auto launch_p1 = [&](auto nhl_tag, auto stride_tag) {
                constexpr int kMaxNHL = decltype(nhl_tag)::value;
                constexpr int kStride = decltype(stride_tag)::value;
                df_3c_d0_gemm_pass1_w_kernel<kMaxNHL, kStride><<<
                    dim3(gx, gy), 128u, 0, stream>>>(
                    d_ab, ab_count, d_ob_chunk, cur_obs, ik,
                    lp, mode_p, l_cd, scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    rsh, tables_view, d_W_low, d_W_top);
            };
            if (L > 8) {
                launch_p1(std::integral_constant<int, 287>{}, std::integral_constant<int, 17>{});
            } else if (L <= 6) {
                launch_p1(std::integral_constant<int, 84>{}, std::integral_constant<int, 33>{});
            } else {
                launch_p1(std::integral_constant<int, 165>{}, std::integral_constant<int, 17>{});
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

}  // namespace libaoint::gpu::detail
