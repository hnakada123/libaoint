// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`deriv_order == 0`) 2D aux-tiled AO-Hermite GPU kernel
// and host launcher.

#include "df/df_3c_d0_common.cuh"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace libaoint::gpu::detail {

namespace {

// 3c DF `d0` 2D Aux-Tiled McMurchie-Davidson AO-Hermite Kernel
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

}  // namespace

void launch_df_3c_d0_hermite_tiled(
    cudaStream_t stream,
    const Df3cAuxBucketD0& ab,
    const Df3cObsBucketD0& ob,
    const Df3cAuxCandD0* d_ab,
    const Df3cObsPairCandD0* d_ob,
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
    const int l_cd = ob.l_hi + ob.l_lo;
    const int L = ab.lp + l_cd;
    const int e_cd_sz = gpu_num_hermite(l_cd) * ob.dim_cd;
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
            const int tile_p = std::clamp(kMaxM / std::max(1, ab.dim_p), 1, 32);
            const unsigned int gx = static_cast<unsigned int>(ob.count);
            const unsigned int gy = std::min<unsigned int>(
                65535u,
                static_cast<unsigned int>((ab.count + tile_p - 1) / tile_p));
            df_3c_d0_hermite_tiled_kernel<kPool, kNtx, kCpt, kMaxR><<<
                dim3(gx, gy), kDfHermiteThreads, 0, stream>>>(
                d_ab, ab.count, d_ob, ob.count, tile_p, aux_on_bra,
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
        launch_hermite(std::integral_constant<int, kDfHermiteCompactPoolDoubles>{});
    } else {
        launch_hermite(std::integral_constant<int, kDfHermitePoolDoubles>{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
