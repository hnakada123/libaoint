// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`deriv_order == 0`) streaming AO-Hermite GPU
// kernels (`s_cd_stream`, `hermite_stream`) and fast-MD dispatch entry point.

#include "df/df_3c_d0_common.cuh"

#include "core/ao_transform.cuh"
#include "df/df_batch_half_kernels.cuh"
#include "core/driver_common.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace libaoint::gpu::detail {

namespace {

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
                    constexpr int kWorkers = 15;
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


}  // namespace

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

    if (try_launch_df_3c_d0_low_l_md(
            stream, d_ab, ab_count, lp, mode_p,
            d_ob, ob_count, l_hi, mode_hi, l_lo, mode_lo,
            aux_on_bra, scr_mode, abs_ps, scr_thresh,
            aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
            rsh, prescale, tables_view, n2, n3, d_dst)) {
        return true;
    }

    if (obs_e_offsets == nullptr || obs_e_tilde == nullptr || l_hi > 4 || l_lo > 4) {
        return false;
    }

    if (lp == 0 && l_cd >= 3 && l_cd <= 8 && dim_cd <= 64) {
        const int tile_aux = (l_cd >= 7) ? 16 : 32;
        const unsigned int gx = static_cast<unsigned int>(ob_count);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + tile_aux - 1) / tile_aux));
        auto launch_scd = [&](auto lcd_tag, auto ctag) {
            constexpr int kLcd = decltype(lcd_tag)::value;
            constexpr bool kPure = decltype(ctag)::value;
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
        case 3:
            with_coul([&](auto ctag) { launch_scd(std::integral_constant<int, 3>{}, ctag); });
            break;
        case 4:
            with_coul([&](auto ctag) { launch_scd(std::integral_constant<int, 4>{}, ctag); });
            break;
        case 5: launch_scd(std::integral_constant<int, 5>{}, std::false_type{}); break;
        case 6: launch_scd(std::integral_constant<int, 6>{}, std::false_type{}); break;
        case 7: launch_scd(std::integral_constant<int, 7>{}, std::false_type{}); break;
        default: launch_scd(std::integral_constant<int, 8>{}, std::false_type{}); break;
        }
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
        auto launch_tier = [&](auto ctag, auto nhl_tag, auto stride_tag) {
            constexpr bool kPure = decltype(ctag)::value;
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
            with_coul([&](auto ctag) {
                launch_tier(ctag, std::integral_constant<int, 84>{}, std::integral_constant<int, 33>{});
            });
        } else {
            launch_tier(std::false_type{}, std::integral_constant<int, 165>{}, std::integral_constant<int, 17>{});
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    return false;
}

}  // namespace libaoint::gpu::detail
