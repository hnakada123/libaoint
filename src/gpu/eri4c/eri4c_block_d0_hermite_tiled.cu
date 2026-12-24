// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) tiled `(H|ss)` and multi-outer-pair
// small-`dim` AO-Hermite GPU kernels (Regimes 4C-2A and 4C-2B-MultiOut) and launchers.

#include "eri4c/eri4c_block_d0_common.cuh"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "eri4c/eri4c_mo_kernels.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace libaoint::gpu::detail {

namespace {

// Regime 4C-2A: 2D Heavy-Pair x `(s, s)`-Tile McMurchie-Davidson AO-Hermite Kernel
template <int PoolDoubles, int Ntx, int ColsPerThread, int MaxRows>
__global__ __launch_bounds__(kEri4cHermiteThreads, (PoolDoubles <= 2000) ? 4 : 2)
void eri4c_block_d0_hermite_tiled_kernel(
    const Eri4cPairCandD0* __restrict__ heavy_cands,
    int num_heavy,
    const Eri4cPairCandD0* __restrict__ light_cands,
    int num_light,
    int tile_light,
    bool heavy_is_bra,
    bool braket_sym,
    int lh1,
    GpuAxisMode mode_h1,
    int lh2,
    GpuAxisMode mode_h2,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ heavy_pairs,
    const GpuRysPreparedPair* __restrict__ heavy_prim_pairs,
    const std::int64_t* __restrict__ heavy_e_offsets,
    const double* __restrict__ heavy_e_tilde,
    const GpuShellPairEntry* __restrict__ light_pairs,
    const GpuRysPreparedPair* __restrict__ light_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    constexpr int Nty = kEri4cHermiteThreads / Ntx;
    constexpr int MaxAcc = MaxRows * ColsPerThread;

    __shared__ double s_pool[PoolDoubles];
    __shared__ double s_e_ax[3 * kSmallHermiteEAxisStride4];
    __shared__ GpuSmallAxisCsr s_csr_h1;
    __shared__ GpuSmallAxisCsr s_csr_h2;
    __shared__ std::uint8_t s_tuv[165][3];
    __shared__ std::uint8_t s_active_list[32];
    __shared__ int s_n_active;

    const int heavy_idx = static_cast<int>(blockIdx.x);
    if (heavy_idx >= num_heavy) return;

    const Eri4cPairCandD0 hc = heavy_cands[heavy_idx];
    const GpuShellPairEntry hp_entry = heavy_pairs[hc.pair_idx];
    if (hp_entry.nprim_pairs <= 0) return;

    const std::int64_t pair_e_base =
        (heavy_e_offsets != nullptr && heavy_e_tilde != nullptr)
            ? heavy_e_offsets[hc.pair_idx]
            : -1;
    const bool use_cached_e = (pair_e_base >= 0);

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (Ntx - 1);
    const int ty = tid / Ntx;
    const auto& H12 = *tables.hermite12;
    const int l_H = lh1 + lh2;
    const int nherm_H = gpu_num_hermite(l_H);

    if (tid == 0 && !use_cached_e) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(lh1, mode_h1, ftab, s_csr_h1);
        init_small_axis_csr_serial_device(lh2, mode_h2, ftab, s_csr_h2);
        for (int ord = 0; ord <= l_H; ++ord) {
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

    const int dim_h1 = gpu_axis_output_dim(lh1, mode_h1);
    const int dim_h2 = gpu_axis_output_dim(lh2, mode_h2);
    const int dim_h = dim_h1 * dim_h2;
    const int e_H_sz = nherm_H * dim_h;
    double* s_E_H = s_pool;
    double* s_rest = s_pool + e_H_sz;
    const int rest_doubles = PoolDoubles - e_H_sz;
    const int max_r_slots = rest_doubles / nherm_H;
    const GpuRysPreparedPair* h_pp = heavy_prim_pairs + hp_entry.prim_pair_offset;

    const int step_y = static_cast<int>(gridDim.y) * tile_light;
    for (int l_tile_base = static_cast<int>(blockIdx.y) * tile_light;
         l_tile_base < num_light;
         l_tile_base += step_y) {
        const int l_count =
            (l_tile_base + tile_light <= num_light) ? tile_light : (num_light - l_tile_base);

        if (tid == 0) {
            int na = 0;
            for (int ll_idx = 0; ll_idx < l_count; ++ll_idx) {
                const Eri4cPairCandD0 lc_cand = light_cands[l_tile_base + ll_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, hc.scr_val, lc_cand.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (light_pairs[lc_cand.pair_idx].nprim_pairs <= 0) continue;
                s_active_list[na++] = static_cast<std::uint8_t>(ll_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        double acc[MaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < MaxAcc; ++k) acc[k] = 0.0;

        for (int ih = 0; ih < hp_entry.nprim_pairs; ++ih) {
            const GpuRysPreparedPair hp = h_pp[ih];
            if (use_cached_e) {
                load_cached_pair_ao_hermite_block_device(
                    heavy_e_tilde + pair_e_base + static_cast<std::int64_t>(ih) * e_H_sz,
                    dim_h, nherm_H, prescale, /*ket_sign=*/false, s_tuv, s_E_H);
            } else {
                build_pair_ao_hermite_block_device(
                    s_csr_h1, s_csr_h2, hp, prescale, /*ket_sign=*/false,
                    s_tuv, nherm_H, s_e_ax, s_E_H, kSmallHermiteEAxisStride4);
            }

            int act_off = 0;
            while (act_off < n_active) {
                const int rem = n_active - act_off;
                int max_kl_rem = 1;
                for (int w = 0; w < rem; ++w) {
                    const int np_l =
                        light_pairs[light_cands[l_tile_base + static_cast<int>(s_active_list[act_off + w])].pair_idx]
                            .nprim_pairs;
                    if (np_l > max_kl_rem) max_kl_rem = np_l;
                }

                int n_wave = 1;
                int workers_per_w = 1;
                bool need_tmp = false;
                if (max_kl_rem == 1) {
                    n_wave = rem < max_r_slots ? rem : max_r_slots;
                } else if (max_kl_rem <= 8 && max_r_slots >= max_kl_rem) {
                    workers_per_w = max_kl_rem;
                    const int by_r = max_r_slots / workers_per_w;
                    const int by_t = kEri4cHermiteThreads / workers_per_w;
                    n_wave = rem;
                    if (by_r < n_wave) n_wave = by_r;
                    if (by_t < n_wave) n_wave = by_t;
                } else {
                    const int pair_slots = max_r_slots / 2;
                    workers_per_w = 8;
                    if (max_kl_rem < workers_per_w) workers_per_w = max_kl_rem;
                    if (pair_slots < workers_per_w) workers_per_w = pair_slots;
                    if (workers_per_w < 1) workers_per_w = 1;
                    need_tmp = (max_kl_rem > workers_per_w);
                    const int slots_each = workers_per_w * (need_tmp ? 2 : 1);
                    const int by_r = max_r_slots / slots_each;
                    const int by_t = kEri4cHermiteThreads / workers_per_w;
                    n_wave = rem;
                    if (by_r < n_wave) n_wave = by_r;
                    if (by_t < n_wave) n_wave = by_t;
                    if (n_wave < 1) n_wave = 1;
                }

                const int slot_step = need_tmp ? 2 : 1;
                const int stride_per_w = workers_per_w * slot_step;
                const int total_r_workers = n_wave * workers_per_w;

                for (int idx = tid; idx < n_wave * stride_per_w * nherm_H; idx += kEri4cHermiteThreads) {
                    s_rest[idx] = 0.0;
                }
                __syncthreads();

                if (total_r_workers <= 4) {
                    const int warp_id = tid >> 5;
                    const int lane = tid & 31;
                    for (int job = warp_id; job < total_r_workers; job += 4) {
                        const int w = job / workers_per_w;
                        const int sub = job % workers_per_w;
                        const int ll_idx = static_cast<int>(s_active_list[act_off + w]);
                        const GpuShellPairEntry lp_entry =
                            light_pairs[light_cands[l_tile_base + ll_idx].pair_idx];
                        const GpuRysPreparedPair* l_pp =
                            light_prim_pairs + lp_entry.prim_pair_offset;
                        double* my_acc = s_rest + (job * slot_step) * nherm_H;
                        double* my_tmp = my_acc + nherm_H;

                        for (int il = sub; il < lp_entry.nprim_pairs; il += workers_per_w) {
                            const GpuRysPreparedPair lp_prim = l_pp[il];
                            const double pq[3] = {
                                hp.center[0] - lp_prim.center[0],
                                hp.center[1] - lp_prim.center[1],
                                hp.center[2] - lp_prim.center[2],
                            };
                            const double ex41 = 1.0 / (hp.zeta + lp_prim.zeta);
                            const double rho = hp.zeta * lp_prim.zeta * ex41;
                            const double base_pref =
                                kGpuTwoPi52 * lp_prim.pref * std::sqrt(ex41);
                            if (il == sub) {
                                eval_rsh_hermite_r12_warp_device(
                                    l_H, rho, pq, base_pref, rsh, tables, my_acc);
                            } else {
                                eval_rsh_hermite_r12_warp_device(
                                    l_H, rho, pq, base_pref, rsh, tables, my_tmp);
                                for (int h = lane; h < nherm_H; h += 32) {
                                    my_acc[h] += my_tmp[h];
                                }
                                __syncwarp(0xffffffffu);
                            }
                        }
                    }
                } else if (tid < total_r_workers) {
                    const int w = tid / workers_per_w;
                    const int sub = tid % workers_per_w;
                    const int ll_idx = static_cast<int>(s_active_list[act_off + w]);
                    const GpuShellPairEntry lp_entry =
                        light_pairs[light_cands[l_tile_base + ll_idx].pair_idx];
                    const GpuRysPreparedPair* l_pp =
                        light_prim_pairs + lp_entry.prim_pair_offset;
                    double* my_acc = s_rest + (tid * slot_step) * nherm_H;
                    double* my_tmp = my_acc + nherm_H;

                    for (int il = sub; il < lp_entry.nprim_pairs; il += workers_per_w) {
                        const GpuRysPreparedPair lp_prim = l_pp[il];
                        const double pq[3] = {
                            hp.center[0] - lp_prim.center[0],
                            hp.center[1] - lp_prim.center[1],
                            hp.center[2] - lp_prim.center[2],
                        };
                        const double ex41 = 1.0 / (hp.zeta + lp_prim.zeta);
                        const double rho = hp.zeta * lp_prim.zeta * ex41;
                        const double base_pref =
                            kGpuTwoPi52 * lp_prim.pref * std::sqrt(ex41);
                        if (il == sub) {
                            eval_rsh_hermite_r12_serial_device(
                                l_H, rho, pq, base_pref, rsh, tables, my_acc);
                        } else {
                            eval_rsh_hermite_r12_serial_device(
                                l_H, rho, pq, base_pref, rsh, tables, my_tmp);
                            for (int h = 0; h < nherm_H; ++h) {
                                my_acc[h] += my_tmp[h];
                            }
                        }
                    }
                }
                __syncthreads();

                if (workers_per_w > 1) {
                    for (int idx = tid; idx < n_wave * nherm_H; idx += kEri4cHermiteThreads) {
                        const int w = idx / nherm_H;
                        const int h = idx % nherm_H;
                        double* w_base = s_rest + (w * stride_per_w) * nherm_H + h;
                        double sum_r = w_base[0];
                        for (int sub = 1; sub < workers_per_w; ++sub) {
                            sum_r += w_base[(sub * slot_step) * nherm_H];
                        }
                        w_base[0] = sum_r;
                    }
                    __syncthreads();
                }

                const int wave_row0 = act_off;
                const int wave_row1 = act_off + n_wave;
                const int r_beg =
                    (wave_row0 > ty) ? ((wave_row0 - ty + Nty - 1) / Nty) : 0;
                int r_end =
                    (wave_row1 > ty) ? ((wave_row1 - 1 - ty) / Nty + 1) : 0;
                if (r_end > MaxRows) r_end = MaxRows;

                if (r_beg < r_end) {
                    for (int p = 0; p < nherm_H; ++p) {
                        const double* e_row = s_E_H + p * dim_h;
                        double ev[ColsPerThread];
                        LIBAOINT_GPU_UNROLL
                        for (int c = 0; c < ColsPerThread; ++c) {
                            const int col_c = tx + c * Ntx;
                            ev[c] = (col_c < dim_h) ? e_row[col_c] : 0.0;
                        }
                        LIBAOINT_GPU_UNROLL
                        for (int r = 0; r < MaxRows; ++r) {
                            if (r >= r_beg && r < r_end) {
                                const int w_pos = (ty + r * Nty) - wave_row0;
                                const double rv =
                                    s_rest[(w_pos * stride_per_w) * nherm_H + p];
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

                act_off += n_wave;
            }
        }

        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < MaxRows; ++r) {
            const int act_i = ty + r * Nty;
            if (act_i >= n_active) break;
            const int ll_idx = static_cast<int>(s_active_list[act_i]);
            const Eri4cPairCandD0 lc_cand = light_cands[l_tile_base + ll_idx];
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < ColsPerThread; ++c) {
                const int ab_h = tx + c * Ntx;
                if (ab_h >= dim_h) break;
                const int a_h = ab_h / dim_h2;
                const int b_h = ab_h % dim_h2;
                const double val = acc[r * ColsPerThread + c];
                if (heavy_is_bra) {
                    scatter_4c_cand_elem_d0_sym_device(
                        hc, lc_cand, a_h, b_h, 0, 0, val, braket_sym, n2, n3, n4, d_out);
                } else {
                    scatter_4c_cand_elem_d0_sym_device(
                        lc_cand, hc, 0, 0, a_h, b_h, val, braket_sym, n2, n3, n4, d_out);
                }
            }
        }
        __syncthreads();
    }
}


// Regime 4C-2B-MultiOut: Multi-Outer-Pair Batched Small-`dim` Mid-L AO-Hermite Kernel
// (`5 <= L <= 8`, `dim_out <= 32 / TileOut` (`TileOut in {2, 4, 8}`), `TileOut * w_per_q <= kMultiWPool`,
//  covering `(fs|fs)` `TileOut=4`, `(dp|dp)` `TileOut=2`, `(dd|ps)/(ff|ps)` `TileOut=8`,
//  `(fd|ds)/(ff|ds)` `TileOut=4`, `(fd|fs)/(ff|fs)` `TileOut=2`!).
//   - Eliminates Stage-1 & Stage-2 thread underutilization when `dim_out <= 16`!
//   - Reuses `g_e_in`, `g_top_in`, and `gpu_hermite_index` `TileOut`x per thread in Stage-1!
//   - Static shared memory: `<= 31.5 KB < 32,768 B` -> **3 concurrent blocks/SM on Pascal sm_61**!
template <bool IsPureUnitCoulomb, int MaxLTot, int TileOut, int MaxC>
__global__ __launch_bounds__(kEri4cHermiteThreads, 3)
void eri4c_block_d0_hermite_multi_out_kernel(
    const Eri4cPairCandD0* __restrict__ outer_cands,
    int num_outer,
    const Eri4cPairCandD0* __restrict__ inner_cands,
    int num_inner,
    int tile_in,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int lo1,
    GpuAxisMode mo1,
    int lo2,
    GpuAxisMode mo2,
    int li1,
    GpuAxisMode mi1,
    int li2,
    GpuAxisMode mi2,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ outer_pairs,
    const GpuMdPrimPair* __restrict__ outer_prim_pairs,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    const GpuShellPairEntry* __restrict__ inner_pairs,
    const GpuMdPrimPair* __restrict__ inner_prim_pairs,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    constexpr int kMultiWPool = (MaxLTot <= 6) ? 2400 : 2000;
    constexpr int kMaxNHL = (MaxLTot <= 6) ? 84 : 165;
    constexpr int kRSlots = (MaxLTot <= 6) ? 16 : 8;
    constexpr int kRSlotStride = kMaxNHL | 1;
    constexpr int kInBatchCap = kRSlots / TileOut;
    constexpr int kThreadsPerUo = kEri4cHermiteThreads / TileOut;
    constexpr int kNtySub = kThreadsPerUo / 16;
    constexpr int kMaxR = 4;
    constexpr int kMaxAcc = kMaxR * MaxC;

    __shared__ double s_W[kMultiWPool];
    __shared__ double s_R[kRSlots][kRSlotStride];
    __shared__ Eri4cPairCandD0 s_oc[TileOut];
    __shared__ GpuMdPrimPair s_op[TileOut];
    __shared__ double s_sigma_out[TileOut];
    __shared__ std::int64_t s_o_ebase[TileOut];
    __shared__ int s_o_nprim[TileOut];
    __shared__ int s_o_pp_off[TileOut];
    __shared__ double s_b_sigma_in[kInBatchCap];
    __shared__ std::uint8_t s_h_pq[1225];
    __shared__ std::uint8_t s_p_odd[128];
    __shared__ std::uint8_t s_active_in[32];
    __shared__ std::uint8_t s_pair_mask[32];
    __shared__ std::uint8_t s_batch_w[kInBatchCap];
    __shared__ std::uint8_t s_batch_ii[kInBatchCap];
    __shared__ std::uint8_t s_grp_w[kInBatchCap];
    __shared__ std::uint8_t s_grp_b0[kInBatchCap];
    __shared__ std::uint8_t s_grp_b1[kInBatchCap];
    __shared__ int s_max_ko;
    __shared__ int s_n_active;
    __shared__ int s_batch_cnt;
    __shared__ int s_n_grp;

    const int out_base = static_cast<int>(blockIdx.x) * TileOut;
    if (out_base >= num_outer) return;
    const int o_count =
        (out_base + TileOut <= num_outer) ? TileOut : (num_outer - out_base);

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < TileOut) {
        if (tid < o_count) {
            const Eri4cPairCandD0 oc = outer_cands[out_base + tid];
            const GpuShellPairEntry pe = outer_pairs[oc.pair_idx];
            s_oc[tid] = oc;
            s_o_nprim[tid] = pe.nprim_pairs;
            s_o_pp_off[tid] = pe.prim_pair_offset;
            s_o_ebase[tid] = outer_e_offsets[oc.pair_idx];
        } else {
            s_o_nprim[tid] = 0;
            s_o_pp_off[tid] = 0;
            s_o_ebase[tid] = -1;
        }
    }

    const int l_out = lo1 + lo2;
    const int l_in = li1 + li2;
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int n_low_out = gpu_num_hermite(l_out - 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int n_low_in = gpu_num_hermite(l_in - 1);
    const int nherm_L = gpu_num_hermite(L_tot);

    const GpuPairTopCsr& g_top_out =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(lo1, mo1, lo2, mo2)];
    const GpuPairTopCsr& g_top_in =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(li1, mi1, li2, mi2)];
    const std::uint8_t* tuv_tab = tables.hermite_tuv165;
    for (int p = tid; p < n_low_out; p += kEri4cHermiteThreads) {
        const int ord_p =
            static_cast<int>(tuv_tab[3 * p + 0]) +
            static_cast<int>(tuv_tab[3 * p + 1]) +
            static_cast<int>(tuv_tab[3 * p + 2]);
        s_p_odd[p] = static_cast<std::uint8_t>(ord_p & 1);
    }
    const int n_hpq = nherm_out * nherm_in;
    for (int idx = tid; idx < n_hpq; idx += kEri4cHermiteThreads) {
        const int p = idx / nherm_in;
        const int q = idx % nherm_in;
        s_h_pq[idx] = static_cast<std::uint8_t>(gpu_hermite_index(
            static_cast<int>(tuv_tab[3 * p + 0]) + static_cast<int>(tuv_tab[3 * q + 0]),
            static_cast<int>(tuv_tab[3 * p + 1]) + static_cast<int>(tuv_tab[3 * q + 1]),
            static_cast<int>(tuv_tab[3 * p + 2]) + static_cast<int>(tuv_tab[3 * q + 2])));
    }
    __syncthreads();

    if (tid == 0) {
        int mko = 0;
        for (int uo = 0; uo < o_count; ++uo) {
            if (s_o_nprim[uo] > mko) mko = s_o_nprim[uo];
        }
        s_max_ko = mko;
    }
    __syncthreads();
    const int max_ko = s_max_ko;
    if (max_ko <= 0) return;

    const int dim_o2 = gpu_axis_output_dim(lo2, mo2);
    const int dim_out = gpu_axis_output_dim(lo1, mo1) * dim_o2;
    const int dim_i2 = gpu_axis_output_dim(li2, mi2);
    const int dim_in = gpu_axis_output_dim(li1, mi1) * dim_i2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_low_out_sz = n_low_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;
    const int w_per_q = dim_in * nherm_out;
    const int stage1_jobs = w_per_q;

    const int uo_me = tid / kThreadsPerUo;
    const int sub_tid = tid % kThreadsPerUo;
    const int ty_sub = sub_tid >> 4;
    const int tx_sub = sub_tid & 15;

    const int out_max = out_base + o_count - 1;
    const int eff_num_inner =
        diag_sym ? ((out_max + 1 < num_inner) ? (out_max + 1) : num_inner) : num_inner;
    const int step_y = static_cast<int>(gridDim.y) * tile_in;

    for (int in_base = static_cast<int>(blockIdx.y) * tile_in;
         in_base < eff_num_inner;
         in_base += step_y) {
        const int in_count =
            (in_base + tile_in <= eff_num_inner) ? tile_in : (eff_num_inner - in_base);
        if (tid == 0) {
            int na = 0;
            for (int ii_idx = 0; ii_idx < in_count; ++ii_idx) {
                const int in_orig = in_base + ii_idx;
                const Eri4cPairCandD0 ic_cand = inner_cands[in_orig];
                if (inner_pairs[ic_cand.pair_idx].nprim_pairs <= 0) continue;
                std::uint8_t mask = 0u;
                for (int uo = 0; uo < o_count; ++uo) {
                    if (s_o_nprim[uo] <= 0) continue;
                    if (diag_sym && (out_base + uo < in_orig)) continue;
                    if (pass_d0_pair_screen_device(
                            scr_mode, s_oc[uo].scr_val, ic_cand.scr_val, abs_ps, scr_thresh)) {
                        mask |= static_cast<std::uint8_t>(1u << uo);
                    }
                }
                if (mask != 0u) {
                    s_active_in[na] = static_cast<std::uint8_t>(ii_idx);
                    s_pair_mask[na] = mask;
                    ++na;
                }
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        const int total_cols = n_active * dim_in;
        const int w_uo_stride = n_active * w_per_q;
        const int w_active_total = o_count * w_uo_stride;
        const int w_low_active_total = o_count * total_cols * n_low_out;

        double acc[kMaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxAcc; ++k) acc[k] = 0.0;

        for (int io = 0; io < max_ko; ++io) {
            if (tid < o_count) {
                if (io < s_o_nprim[tid]) {
                    const GpuMdPrimPair op = outer_prim_pairs[s_o_pp_off[tid] + io];
                    s_op[tid] = op;
                    s_sigma_out[tid] = op.pref * gpu_int_pow_small(op.half_inv, l_out);
                } else {
                    s_sigma_out[tid] = 0.0;
                }
            }
            if (io == 0) {
                for (int idx = tid; idx < w_active_total; idx += kEri4cHermiteThreads) {
                    s_W[idx] = 0.0;
                }
            } else {
                for (int idx = tid; idx < w_low_active_total; idx += kEri4cHermiteThreads) {
                    const int uc = idx / n_low_out;
                    const int p = idx % n_low_out;
                    s_W[uc * nherm_out + p] = 0.0;
                }
            }
            __syncthreads();

            int cur_w = 0;
            int cur_ii = 0;
            while (cur_w < n_active) {
                if (tid == 0) {
                    int bc = 0;
                    int ng = 0;
                    int cw = cur_w;
                    int cii = cur_ii;
                    while (cw < n_active && bc < kInBatchCap) {
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[cw])].pair_idx;
                        const int np_i = inner_pairs[ic_pair_idx].nprim_pairs;
                        const int b_start = bc;
                        while (cii < np_i && bc < kInBatchCap) {
                            s_batch_w[bc] = static_cast<std::uint8_t>(cw);
                            s_batch_ii[bc] = static_cast<std::uint8_t>(cii);
                            ++bc;
                            ++cii;
                        }
                        if (bc > b_start) {
                            s_grp_w[ng] = static_cast<std::uint8_t>(cw);
                            s_grp_b0[ng] = static_cast<std::uint8_t>(b_start);
                            s_grp_b1[ng] = static_cast<std::uint8_t>(bc);
                            ++ng;
                        }
                        if (cii >= np_i) {
                            ++cw;
                            cii = 0;
                        }
                    }
                    s_batch_cnt = bc;
                    s_n_grp = ng;
                }
                __syncthreads();
                const int bc = s_batch_cnt;
                const int n_grp = s_n_grp;
                if (bc <= 0) break;

                {
                    const int last_w = static_cast<int>(s_batch_w[bc - 1]);
                    const int last_ii = static_cast<int>(s_batch_ii[bc - 1]) + 1;
                    const int last_pidx =
                        inner_cands[in_base + static_cast<int>(s_active_in[last_w])].pair_idx;
                    if (last_ii >= inner_pairs[last_pidx].nprim_pairs) {
                        cur_w = last_w + 1;
                        cur_ii = 0;
                    } else {
                        cur_w = last_w;
                        cur_ii = last_ii;
                    }
                }

                const int r_jobs = TileOut * bc;
                if (tid < bc) {
                    const int w = static_cast<int>(s_batch_w[tid]);
                    const int ii = static_cast<int>(s_batch_ii[tid]);
                    const int ic_pair_idx =
                        inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                    const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                    const GpuMdPrimPair ip =
                        inner_prim_pairs[ip_entry.prim_pair_offset + ii];
                    s_b_sigma_in[tid] = ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                }
                if (r_jobs <= 4) {
                    const int warp_id = tid >> 5;
                    const int lane = tid & 31;
                    double* s_G_w = &s_R[4][0] + warp_id * 16;
                    if (warp_id < r_jobs) {
                        const int uo = warp_id % TileOut;
                        const int bi = warp_id / TileOut;
                        const int w = static_cast<int>(s_batch_w[bi]);
                        const int ii = static_cast<int>(s_batch_ii[bi]);
                        const bool pair_ok =
                            (uo < o_count) && (io < s_o_nprim[uo]) &&
                            ((s_pair_mask[w] & static_cast<std::uint8_t>(1u << uo)) != 0u);
                        if (pair_ok) {
                            const int ic_pair_idx =
                                inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                            const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                            const GpuMdPrimPair ip =
                                inner_prim_pairs[ip_entry.prim_pair_offset + ii];
                            const GpuMdPrimPair op = s_op[uo];
                            const double qp[3] = {
                                ip.center[0] - op.center[0],
                                ip.center[1] - op.center[1],
                                ip.center[2] - op.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (op.zeta * ip.zeta) * inv_s;
                            const double base_pref = kGpuTwoPi52 * rsqrt_s;
                            eval_rsh_hermite_r12_warp_device(
                                L_tot, rho, qp, base_pref, rsh, tables,
                                &s_R[warp_id][0], s_G_w);
                        } else {
                            for (int h = lane; h < nherm_L; h += 32) {
                                s_R[warp_id][h] = 0.0;
                            }
                            __syncwarp(0xffffffffu);
                        }
                    }
                } else if (tid < r_jobs) {
                    const int uo = tid % TileOut;
                    const int bi = tid / TileOut;
                    const int w = static_cast<int>(s_batch_w[bi]);
                    const int ii = static_cast<int>(s_batch_ii[bi]);
                    const bool pair_ok =
                        (uo < o_count) && (io < s_o_nprim[uo]) &&
                        ((s_pair_mask[w] & static_cast<std::uint8_t>(1u << uo)) != 0u);
                    if (pair_ok) {
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                        const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                        const GpuMdPrimPair ip =
                            inner_prim_pairs[ip_entry.prim_pair_offset + ii];
                        const GpuMdPrimPair op = s_op[uo];
                        const double qp[3] = {
                            ip.center[0] - op.center[0],
                            ip.center[1] - op.center[1],
                            ip.center[2] - op.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (op.zeta * ip.zeta) * inv_s;
                        const double base_pref = kGpuTwoPi52 * rsqrt_s;
                        if constexpr (MaxLTot <= 6) {
                            eval_rsh_hermite_r6_fast_strided_device<IsPureUnitCoulomb, 1>(
                                L_tot, rho, qp, base_pref, rsh, tables, &s_R[tid][0]);
                        } else {
                            eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, 1>(
                                L_tot, rho, qp, base_pref, rsh, tables, &s_R[tid][0]);
                        }
                    } else {
                        for (int h = 0; h < nherm_L; ++h) {
                            s_R[tid][h] = 0.0;
                        }
                    }
                }
                __syncthreads();

                const int par_jobs = n_grp * stage1_jobs;
                for (int job = tid; job < par_jobs; job += kEri4cHermiteThreads) {
                    const int g = job / stage1_jobs;
                    const int rem = job % stage1_jobs;
                    const int ai = rem / nherm_out;
                    const int p = rem % nherm_out;
                    const std::uint8_t* h_row = s_h_pq + p * nherm_in;
                    const bool is_low_p = (p < n_low_out);
                    const int w = static_cast<int>(s_grp_w[g]);
                    const int b0 = static_cast<int>(s_grp_b0[g]);
                    const int b1 = static_cast<int>(s_grp_b1[g]);
                    const int ic_pair_idx =
                        inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                    const std::int64_t i_ebase = inner_e_offsets[ic_pair_idx];
                    const int nz_beg = static_cast<int>(g_top_in.row_ptr[ai]);
                    const int nz_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);

                    double s_uo[TileOut];
                    LIBAOINT_GPU_UNROLL
                    for (int uo = 0; uo < TileOut; ++uo) s_uo[uo] = 0.0;

                    for (int bi = b0; bi < b1; ++bi) {
                        const int ii = static_cast<int>(s_batch_ii[bi]);
                        const double* g_e_in =
                            inner_e_tilde + i_ebase +
                            static_cast<std::int64_t>(ii) * e_in_sz;
                        const double sig_in = s_b_sigma_in[bi];
                        const int r_base = bi * TileOut;

                        for (int q = 0; q < n_low_in; ++q) {
                            const int h_pq = static_cast<int>(h_row[q]);
                            const double ev = gpu_ldg(g_e_in + q * dim_in + ai);
                            LIBAOINT_GPU_UNROLL
                            for (int uo = 0; uo < TileOut; ++uo) {
                                s_uo[uo] = std::fma(ev, s_R[r_base + uo][h_pq], s_uo[uo]);
                            }
                        }

                        for (int nz = nz_beg; nz < nz_end; ++nz) {
                            const int q = n_low_in + static_cast<int>(g_top_in.q_top[nz]);
                            const int h_pq = static_cast<int>(h_row[q]);
                            const double tv = sig_in * gpu_ldg(&g_top_in.val[nz]);
                            LIBAOINT_GPU_UNROLL
                            for (int uo = 0; uo < TileOut; ++uo) {
                                s_uo[uo] = std::fma(tv, s_R[r_base + uo][h_pq], s_uo[uo]);
                            }
                        }
                    }

                    const int w_col_off = w * w_per_q + rem;
                    LIBAOINT_GPU_UNROLL
                    for (int uo = 0; uo < TileOut; ++uo) {
                        if (uo < o_count) {
                            const double sc = is_low_p ? 1.0 : s_sigma_out[uo];
                            double* dst = s_W + uo * w_uo_stride + w_col_off;
                            *dst = std::fma(sc, s_uo[uo], *dst);
                        }
                    }
                }
                __syncthreads();
            }

            double* s_e_stage = &s_R[0][0];
            const int total_e_load = o_count * e_low_out_sz;
            for (int idx = tid; idx < total_e_load; idx += kEri4cHermiteThreads) {
                const int uo = idx / e_low_out_sz;
                const int rem = idx % e_low_out_sz;
                if (io < s_o_nprim[uo]) {
                    const int p = rem / dim_out;
                    const double sc = (s_p_odd[p] != 0u) ? -prescale : prescale;
                    const double* src =
                        outer_e_tilde + s_o_ebase[uo] +
                        static_cast<std::int64_t>(io) * e_out_sz + rem;
                    s_e_stage[idx] = sc * gpu_ldg(src);
                } else {
                    s_e_stage[idx] = 0.0;
                }
            }
            __syncthreads();

            if (uo_me < o_count && io < s_o_nprim[uo_me]) {
                const double* e_uo = s_e_stage + uo_me * e_low_out_sz;
                const double* w_uo = s_W + uo_me * w_uo_stride;
                for (int p = 0; p < n_low_out; ++p) {
                    const double* e_row = e_uo + p * dim_out;
                    double ev[kMaxR];
                    LIBAOINT_GPU_UNROLL
                    for (int r = 0; r < kMaxR; ++r) {
                        const int ao = ty_sub + r * kNtySub;
                        ev[r] = (ao < dim_out) ? e_row[ao] : 0.0;
                    }
                    LIBAOINT_GPU_UNROLL
                    for (int c = 0; c < MaxC; ++c) {
                        const int col = tx_sub + c * 16;
                        if (col < total_cols) {
                            const double wv = w_uo[col * nherm_out + p];
                            LIBAOINT_GPU_UNROLL
                            for (int r = 0; r < kMaxR; ++r) {
                                acc[r * MaxC + c] = std::fma(ev[r], wv, acc[r * MaxC + c]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (uo_me < o_count && s_o_nprim[uo_me] > 0) {
            const double out_top_sign = ((l_out & 1) != 0) ? -prescale : prescale;
            const double* w_uo = s_W + uo_me * w_uo_stride;
            LIBAOINT_GPU_UNROLL
            for (int r = 0; r < kMaxR; ++r) {
                const int ao = ty_sub + r * kNtySub;
                if (ao < dim_out) {
                    const int nz_end = static_cast<int>(g_top_out.row_ptr[ao + 1]);
                    for (int nz = static_cast<int>(g_top_out.row_ptr[ao]); nz < nz_end; ++nz) {
                        const int p_top = n_low_out + static_cast<int>(g_top_out.q_top[nz]);
                        const double cv = out_top_sign * gpu_ldg(&g_top_out.val[nz]);
                        LIBAOINT_GPU_UNROLL
                        for (int c = 0; c < MaxC; ++c) {
                            const int col = tx_sub + c * 16;
                            if (col < total_cols) {
                                acc[r * MaxC + c] =
                                    std::fma(cv, w_uo[col * nherm_out + p_top], acc[r * MaxC + c]);
                            }
                        }
                    }
                }
            }

            const int out_idx_me = out_base + uo_me;
            const Eri4cPairCandD0 oc_me = s_oc[uo_me];
            const std::uint8_t my_bit = static_cast<std::uint8_t>(1u << uo_me);
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < MaxC; ++c) {
                const int col = tx_sub + c * 16;
                if (col >= total_cols) break;
                const int w = col / dim_in;
                if ((s_pair_mask[w] & my_bit) == 0u) continue;
                const int ab_i = col % dim_in;
                const int a_i = ab_i / dim_i2;
                const int b_i = ab_i % dim_i2;
                const int in_orig = in_base + static_cast<int>(s_active_in[w]);
                const Eri4cPairCandD0 ic = inner_cands[in_orig];
                const bool mirror = braket_sym && (!diag_sym || (out_idx_me > in_orig));
                LIBAOINT_GPU_UNROLL
                for (int r = 0; r < kMaxR; ++r) {
                    const int ao = ty_sub + r * kNtySub;
                    if (ao >= dim_out) break;
                    const int a_o = ao / dim_o2;
                    const int b_o = ao % dim_o2;
                    const double val = acc[r * MaxC + c];
                    if (outer_is_bra) {
                        scatter_4c_cand_elem_d0_sym_device(
                            oc_me, ic, a_o, b_o, a_i, b_i, val, mirror, n2, n3, n4, d_out);
                    } else {
                        scatter_4c_cand_elem_d0_sym_device(
                            ic, oc_me, a_i, b_i, a_o, b_o, val, mirror, n2, n3, n4, d_out);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void launch_eri4c_d0_hermite_ss_tiled(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool heavy_is_bra,
    bool braket_sym)
{
    const int L_tot = bb.l_sum + kb.l_sum;
    const auto& hb = heavy_is_bra ? bb : kb;
    const auto& lb_info = heavy_is_bra ? kb : bb;
    const Eri4cPairCandD0* d_hc = heavy_is_bra ? d_bb : d_kb;
    const Eri4cPairCandD0* d_lc = heavy_is_bra ? d_kb : d_bb;
    const auto& h_cache = heavy_is_bra ? *ctx.bra_cache : *ctx.ket_cache;
    const auto& l_cache = heavy_is_bra ? *ctx.ket_cache : *ctx.bra_cache;
    const bool h_has_e = heavy_is_bra ? ctx.have_bra_e : ctx.have_ket_e;
    const std::int64_t* h_e_off = h_has_e ? h_cache.d_pair_e_offsets.data() : nullptr;
    const double* h_e_val = h_has_e ? h_cache.d_e_tilde.data() : nullptr;
    const int dim_H = hb.dim_pair;
    const int e_H_sz = gpu_num_hermite(hb.l_sum) * dim_H;

    const bool use_compact =
        (e_H_sz <= 512 && L_tot <= 6 &&
         e_H_sz + 8 * gpu_num_hermite(L_tot) <= kEri4cCompactPoolDoubles);
    auto launch_ss = [&](auto pool_tag) {
        constexpr int kPool = decltype(pool_tag)::value;
        auto launch_cfg = [&](auto ntx_tag, auto cpt_tag, auto maxr_tag) {
            constexpr int kNtx = decltype(ntx_tag)::value;
            constexpr int kCpt = decltype(cpt_tag)::value;
            constexpr int kMaxR = decltype(maxr_tag)::value;
            constexpr int kMaxM = (kEri4cHermiteThreads / kNtx) * kMaxR;
            const int tile_light = std::clamp(kMaxM, 1, 32);
            const unsigned int gx = static_cast<unsigned int>(hb.count);
            const unsigned int gy = std::min<unsigned int>(
                65535u,
                static_cast<unsigned int>(
                    (lb_info.count + tile_light - 1) / tile_light));
            eri4c_block_d0_hermite_tiled_kernel<kPool, kNtx, kCpt, kMaxR><<<
                dim3(gx, gy), kEri4cHermiteThreads, 0, ctx.stream>>>(
                d_hc, hb.count, d_lc, lb_info.count,
                tile_light, heavy_is_bra, braket_sym,
                hb.l1, hb.m1, hb.l2, hb.m2,
                ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
                h_cache.d_shell_pairs.data(),
                h_cache.d_prim_pairs.data(),
                h_e_off, h_e_val,
                l_cache.d_shell_pairs.data(),
                l_cache.d_prim_pairs.data(),
                ctx.rsh, ctx.prescale, ctx.tables,
                ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
        };
        if (dim_H <= 16) {
            launch_cfg(
                std::integral_constant<int, 8>{},
                std::integral_constant<int, 2>{},
                std::integral_constant<int, 2>{});
        } else if (dim_H <= 32) {
            launch_cfg(
                std::integral_constant<int, 16>{},
                std::integral_constant<int, 2>{},
                std::integral_constant<int, 4>{});
        } else {
            launch_cfg(
                std::integral_constant<int, 16>{},
                std::integral_constant<int, 4>{},
                std::integral_constant<int, 4>{});
        }
    };
    if (use_compact) {
        launch_ss(std::integral_constant<int, kEri4cCompactPoolDoubles>{});
    } else {
        launch_ss(std::integral_constant<int, kEri4cTiledPoolDoubles>{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_d0_hermite_multi_out(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int chosen_multi_to,
    int w_per_q)
{
    const int L_tot = ob.l_sum + ib_info.l_sum;
    const auto& o_cache = outer_is_bra ? *ctx.bra_cache : *ctx.ket_cache;
    const auto& i_cache = outer_is_bra ? *ctx.ket_cache : *ctx.bra_cache;
    const bool o_has_e = outer_is_bra ? ctx.have_bra_e : ctx.have_ket_e;
    const bool i_has_e = outer_is_bra ? ctx.have_ket_e : ctx.have_bra_e;
    const std::int64_t* o_e_off = o_has_e ? o_cache.d_pair_e_offsets.data() : nullptr;
    const double* o_e_val = o_has_e ? o_cache.d_e_tilde.data() : nullptr;
    const std::int64_t* i_e_off = i_has_e ? i_cache.d_pair_e_offsets.data() : nullptr;
    const double* i_e_val = i_has_e ? i_cache.d_e_tilde.data() : nullptr;

    const bool pure_unit_coul =
        (ctx.rsh.has_full && !ctx.rsh.has_lr && ctx.rsh.full_scale == 1.0);
    auto launch_multi = [&](auto ctag, auto lmax_tag, auto to_tag, auto mc_tag) {
        constexpr bool kPure = decltype(ctag)::value;
        constexpr int kMaxLT = decltype(lmax_tag)::value;
        constexpr int kTO = decltype(to_tag)::value;
        constexpr int kMC = decltype(mc_tag)::value;
        constexpr int kWPool = (kMaxLT <= 6) ? 2400 : 2000;
        const int tile_in = std::clamp(
            std::min(
                kWPool / std::max(1, kTO * w_per_q),
                (16 * kMC) / std::max(1, ib_info.dim_pair)),
            1, 32);
        const unsigned int gx =
            static_cast<unsigned int>((ob.count + kTO - 1) / kTO);
        const unsigned int gy = std::min<unsigned int>(
            65535u,
            static_cast<unsigned int>((ib_info.count + tile_in - 1) / tile_in));
        eri4c_block_d0_hermite_multi_out_kernel<kPure, kMaxLT, kTO, kMC><<<
            dim3(gx, gy), kEri4cHermiteThreads, 0, ctx.stream>>>(
            d_oc, ob.count, d_ic, ib_info.count, tile_in,
            outer_is_bra, braket_sym, diag_sym,
            ob.l1, ob.m1, ob.l2, ob.m2,
            ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            o_cache.d_shell_pairs.data(),
            o_cache.d_md_prim_pairs.data(),
            o_e_off, o_e_val,
            i_cache.d_shell_pairs.data(),
            i_cache.d_md_prim_pairs.data(),
            i_e_off, i_e_val,
            ctx.rsh, ctx.prescale, ctx.tables,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    };
    auto pick_multi_mc = [&](auto ctag, auto lmax_tag, auto to_tag) {
        constexpr int kTO = decltype(to_tag)::value;
        constexpr int kWPool = (decltype(lmax_tag)::value <= 6) ? 2400 : 2000;
        const int max_ti_w = std::max(1, kWPool / std::max(1, kTO * w_per_q));
        const int max_cols = max_ti_w * ib_info.dim_pair;
        if (max_cols <= 32) {
            launch_multi(ctag, lmax_tag, to_tag, std::integral_constant<int, 2>{});
        } else if constexpr (kTO > 2) {
            launch_multi(ctag, lmax_tag, to_tag, std::integral_constant<int, 4>{});
        } else if (max_cols <= 64) {
            launch_multi(ctag, lmax_tag, to_tag, std::integral_constant<int, 4>{});
        } else {
            launch_multi(ctag, lmax_tag, to_tag, std::integral_constant<int, 6>{});
        }
    };
    auto pick_multi_to_disp = [&](auto ctag, auto lmax_tag) {
        if (chosen_multi_to == 8) {
            pick_multi_mc(ctag, lmax_tag, std::integral_constant<int, 8>{});
        } else if (chosen_multi_to == 4) {
            pick_multi_mc(ctag, lmax_tag, std::integral_constant<int, 4>{});
        } else {
            pick_multi_mc(ctag, lmax_tag, std::integral_constant<int, 2>{});
        }
    };
    if (L_tot <= 6) {
        if (pure_unit_coul) {
            pick_multi_to_disp(std::true_type{}, std::integral_constant<int, 6>{});
        } else {
            pick_multi_to_disp(std::false_type{}, std::integral_constant<int, 6>{});
        }
    } else {
        pick_multi_to_disp(std::false_type{}, std::integral_constant<int, 8>{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
