// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) 2-pass separated batched-DGEMM
// pipeline kernels and host orchestrator (Regime 4C-2C-GEMM).

#include "eri4c/eri4c_block_d0_common.cuh"

#include "core/driver_common.hpp"
#include "core/linalg.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace libaoint::gpu::detail {

namespace {

// ---------------------------------------------------------------------------
// Regime 4C-2C-GEMM: 2-Pass Separated + Dual Top-Order Compressed Batched-DGEMM Pipeline
// (`5 <= L_tot <= 12`, `0 <= la..ld <= 4`, `l_out, l_in >= 1`, covering `(fs|fs)`,
//  `(dp|dp)`, `(dd|dd)`, `(fd|fd)`, `(ff|ff)`, and large/Cartesian high-AM pairs):
//   - Pass 1A (`eri4c_d0_gemm_pass1_w_kernel`): 14..16-lane static `R` (`L <= 8`) or
//     4-warp Chebyshev `R` (`9 <= L <= 12`), Dual Top-Order Separation (`s_top_in` in
//     shared memory + `s_e_tile` 1x coalesced read of `inner_e_tilde` lower orders),
//     accumulating `ii` in thread registers `w_reg[33]` (`0 B` stack!), writing parity-
//     signed `d_W_low[cur_out, n_low_out, N_cols]` and accumulating `d_W_top[cur_out, n_top_out, N_cols]`.
//   - Pass 2A (`launch_gpu_dgemm_indexed_e_tilde_batched<true>`): shape-adaptive (`16x64`,
//     `32x64`, `64x64`) + `sm_80+` FP64 Tensor Core DMMA Batched DGEMM over `K = n_low_out`
//     (`33%..50%` smaller than `nherm(l_out)`!), reading `outer_e_tilde` in-place.
//   - Pass 2B (`eri4c_d0_gemm_pass2b_top_scatter_kernel`): adds constant sparse `C_top_out`
//     ONCE per chunk and scatters to `d_out`.
// ---------------------------------------------------------------------------
template <int MaxNHermL, int RSlots, int ETileDoubles>
__global__ __launch_bounds__(128, (MaxNHermL <= 287) ? 3 : 2)
void eri4c_d0_gemm_pass1_w_kernel(
    const Eri4cPairCandD0* __restrict__ outer_chunk,
    int cur_out,
    int out_off,
    bool diag_sym,
    const Eri4cPairCandD0* __restrict__ inner_cands,
    int num_inner,
    int io,
    int l_out,
    int li1,
    GpuAxisMode mi1,
    int li2,
    GpuAxisMode mi2,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ outer_pairs,
    const GpuMdPrimPair* __restrict__ outer_prim_pairs,
    const GpuShellPairEntry* __restrict__ inner_pairs,
    const GpuMdPrimPair* __restrict__ inner_prim_pairs,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ d_W_low,
    double* __restrict__ d_W_top)
{
    constexpr int kTileIn = 8;
    constexpr int kRBufSize = RSlots * MaxNHermL;
    constexpr int kMaxJobs = 9;
    constexpr int kJobChunk = kMaxJobs * 128;

    __shared__ double s_R_buf[kRBufSize];
    __shared__ double s_e_tile[ETileDoubles];
    __shared__ GpuPairTopCsr s_top_in;
    __shared__ std::uint8_t s_tuv[165][3];
    __shared__ double s_b_sigma_in[RSlots];
    __shared__ std::int64_t s_b_ebase[RSlots];
    __shared__ std::uint8_t s_active_in[kTileIn];
    __shared__ std::uint8_t s_is_active[kTileIn];
    __shared__ std::uint8_t s_batch_w[RSlots];
    __shared__ std::uint8_t s_batch_ii[RSlots];
    __shared__ std::uint8_t s_wave_w[kTileIn];
    __shared__ std::uint8_t s_wave_b0[kTileIn];
    __shared__ std::uint8_t s_wave_b1[kTileIn];
    __shared__ std::uint8_t s_wave_first[kTileIn];
    __shared__ int s_n_active;
    __shared__ int s_batch_cnt;
    __shared__ int s_n_w_wave;

    const int out_local = static_cast<int>(blockIdx.x);
    if (out_local >= cur_out) return;

    const Eri4cPairCandD0 oc = outer_chunk[out_local];
    const GpuShellPairEntry op_entry = outer_pairs[oc.pair_idx];
    const int dim_in0 = gpu_axis_output_dim(li1, mi1) * gpu_axis_output_dim(li2, mi2);
    const std::size_t N_cols =
        static_cast<std::size_t>(num_inner) * static_cast<std::size_t>(dim_in0);
    const int n_low_out = gpu_num_hermite(l_out - 1);
    const int n_top_out = gpu_ncart(l_out);
    const int nherm_out = n_low_out + n_top_out;
    const int tid = static_cast<int>(threadIdx.x);
    const int step_y = static_cast<int>(gridDim.y) * kTileIn;
    const int out_global = out_off + out_local;
    const int eff_num_inner =
        diag_sym ? ((out_global + 1 < num_inner) ? (out_global + 1) : num_inner) : num_inner;

    if (io >= op_entry.nprim_pairs) {
        if (io == 0) {
            double* w_top_b =
                d_W_top + static_cast<std::size_t>(out_local) *
                              static_cast<std::size_t>(n_top_out) * N_cols;
            for (int in_base = static_cast<int>(blockIdx.y) * kTileIn;
                 in_base < eff_num_inner;
                 in_base += step_y) {
                const int in_cnt =
                    (in_base + kTileIn <= eff_num_inner) ? kTileIn : (eff_num_inner - in_base);
                const std::size_t col0 =
                    static_cast<std::size_t>(in_base) * static_cast<std::size_t>(dim_in0);
                const int tile_cols = in_cnt * dim_in0;
                const int total_zero = n_top_out * tile_cols;
                for (int idx = tid; idx < total_zero; idx += 128) {
                    const int pt = idx / tile_cols;
                    const int c = idx % tile_cols;
                    w_top_b[static_cast<std::size_t>(pt) * N_cols + col0 + static_cast<std::size_t>(c)] =
                        0.0;
                }
            }
        }
        return;
    }

    const int l_in = li1 + li2;
    const int L_tot = l_out + l_in;
    const int nherm_in = gpu_num_hermite(l_in);
    const int n_low_in = gpu_num_hermite(l_in - 1);
    const int max_pair_ord = (l_out > l_in) ? l_out : l_in;

    load_pair_top_csr_block_device(
        tables, li1, mi1, li2, mi2, 1.0, tid, 128, s_top_in);
    load_hermite_tuv_block_device(
        tables, gpu_num_hermite(max_pair_ord), tid, 128, s_tuv);
    __syncthreads();

    const int dim_in = dim_in0;
    const int e_in_full_sz = nherm_in * dim_in;
    const int q_blk = ETileDoubles / dim_in;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int total_jobs = nherm_out * n_ai_blk;

    double* w_low_b =
        d_W_low + static_cast<std::size_t>(out_local) *
                      static_cast<std::size_t>(n_low_out) * N_cols;
    double* w_top_b =
        d_W_top + static_cast<std::size_t>(out_local) *
                      static_cast<std::size_t>(n_top_out) * N_cols;

    const GpuMdPrimPair op = outer_prim_pairs[op_entry.prim_pair_offset + io];
    const double top_out_scale = op.pref * gpu_int_pow_small(op.half_inv, l_out);

    for (int in_base = static_cast<int>(blockIdx.y) * kTileIn;
         in_base < eff_num_inner;
         in_base += step_y) {
        const int in_count =
            (in_base + kTileIn <= eff_num_inner) ? kTileIn : (eff_num_inner - in_base);

        if (tid == 0) {
            int na = 0;
            for (int ii_idx = 0; ii_idx < in_count; ++ii_idx) {
                const Eri4cPairCandD0 ic_cand = inner_cands[in_base + ii_idx];
                const bool ok =
                    pass_d0_pair_screen_device(
                        scr_mode, oc.scr_val, ic_cand.scr_val, abs_ps, scr_thresh) &&
                    (inner_pairs[ic_cand.pair_idx].nprim_pairs > 0);
                s_is_active[ii_idx] = ok ? 1u : 0u;
                if (ok) s_active_in[na++] = static_cast<std::uint8_t>(ii_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;

        if (n_active < in_count) {
            for (int ii_idx = 0; ii_idx < in_count; ++ii_idx) {
                if (s_is_active[ii_idx] != 0u) continue;
                const std::size_t col0 =
                    static_cast<std::size_t>(in_base + ii_idx) * static_cast<std::size_t>(dim_in);
                for (int idx = tid; idx < n_low_out * dim_in; idx += 128) {
                    const int p = idx / dim_in;
                    const int ai = idx % dim_in;
                    w_low_b[static_cast<std::size_t>(p) * N_cols + col0 + static_cast<std::size_t>(ai)] =
                        0.0;
                }
                if (io == 0) {
                    for (int idx = tid; idx < n_top_out * dim_in; idx += 128) {
                        const int pt = idx / dim_in;
                        const int ai = idx % dim_in;
                        w_top_b[static_cast<std::size_t>(pt) * N_cols + col0 + static_cast<std::size_t>(ai)] =
                            0.0;
                    }
                }
            }
        }
        if (n_active == 0) {
            __syncthreads();
            continue;
        }

        int cur_w = 0;
        int cur_ii = 0;
        while (cur_w < n_active) {
            if (tid == 0) {
                int bc = 0;
                int nw = 0;
                int cw = cur_w;
                int cii = cur_ii;
                while (cw < n_active && bc < RSlots) {
                    const int ic_pair_idx =
                        inner_cands[in_base + static_cast<int>(s_active_in[cw])].pair_idx;
                    const int np_i = inner_pairs[ic_pair_idx].nprim_pairs;
                    if (bc > 0 && cii == 0 && np_i <= RSlots && (bc + np_i > RSlots)) {
                        break;
                    }
                    const int b_start = bc;
                    const int first_flag = (cii == 0) ? 1 : 0;
                    while (cii < np_i && bc < RSlots) {
                        s_batch_w[bc] = static_cast<std::uint8_t>(cw);
                        s_batch_ii[bc] = static_cast<std::uint8_t>(cii);
                        ++bc;
                        ++cii;
                    }
                    if (bc > b_start) {
                        s_wave_w[nw] = static_cast<std::uint8_t>(cw);
                        s_wave_b0[nw] = static_cast<std::uint8_t>(b_start);
                        s_wave_b1[nw] = static_cast<std::uint8_t>(bc);
                        s_wave_first[nw] = static_cast<std::uint8_t>(first_flag);
                        ++nw;
                    }
                    if (cii >= np_i) {
                        ++cw;
                        cii = 0;
                    }
                }
                s_batch_cnt = bc;
                s_n_w_wave = nw;
            }
            __syncthreads();
            const int bc = s_batch_cnt;
            const int n_w_wave = s_n_w_wave;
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

            {
                const int warp_id = tid >> 5;
                const int lane = tid & 31;
                for (int b = warp_id; b < bc; b += 4) {
                    const int w = static_cast<int>(s_batch_w[b]);
                    const int ii = static_cast<int>(s_batch_ii[b]);
                    const int ic_pair_idx =
                        inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                    const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                    const GpuMdPrimPair ip =
                        inner_prim_pairs[ip_entry.prim_pair_offset + ii];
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
                        s_R_buf + b * MaxNHermL, s_e_tile + warp_id * 16);
                    if (lane == 0) {
                        s_b_sigma_in[b] = ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                        s_b_ebase[b] =
                            inner_e_offsets[ic_pair_idx] +
                            static_cast<std::int64_t>(ii) * e_in_full_sz;
                    }
                }
            }
            __syncthreads();

            for (int u = 0; u < n_w_wave; ++u) {
                const int w = static_cast<int>(s_wave_w[u]);
                const int b0 = static_cast<int>(s_wave_b0[u]);
                const int b1 = static_cast<int>(s_wave_b1[u]);
                const bool first_for_w = (s_wave_first[u] != 0u);
                const int ii_idx = static_cast<int>(s_active_in[w]);
                const std::size_t col0 =
                    static_cast<std::size_t>(in_base + ii_idx) * static_cast<std::size_t>(dim_in);

                for (int job0 = 0; job0 < total_jobs; job0 += kJobChunk) {
                    const int chunk_end =
                        (job0 + kJobChunk <= total_jobs) ? (job0 + kJobChunk) : total_jobs;
                    double w0[kMaxJobs], w1[kMaxJobs], w2[kMaxJobs], w3[kMaxJobs];
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < kMaxJobs; ++k) {
                        w0[k] = 0.0; w1[k] = 0.0; w2[k] = 0.0; w3[k] = 0.0;
                    }

                    for (int b = b0; b < b1; ++b) {
                        const double sigma_in = s_b_sigma_in[b];
                        const double* g_e_in = inner_e_tilde + s_b_ebase[b];
                        const double* r_ptr = s_R_buf + b * MaxNHermL;

                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < kMaxJobs; ++k) {
                            const int job = job0 + tid + k * 128;
                            if (job >= chunk_end) break;
                            const int p = job / n_ai_blk;
                            const int ai0 = (job % n_ai_blk) * 4;
                            const int tp = static_cast<int>(s_tuv[p][0]);
                            const int up = static_cast<int>(s_tuv[p][1]);
                            const int vp = static_cast<int>(s_tuv[p][2]);
                            auto accum_top = [&](int ai, double& wr) {
                                double tsum = 0.0;
                                const int nz_end = static_cast<int>(s_top_in.row_ptr[ai + 1]);
                                for (int nz = static_cast<int>(s_top_in.row_ptr[ai]); nz < nz_end; ++nz) {
                                    const int q = n_low_in + static_cast<int>(s_top_in.q_top[nz]);
                                    const int h_pq = gpu_hermite_index(
                                        tp + static_cast<int>(s_tuv[q][0]),
                                        up + static_cast<int>(s_tuv[q][1]),
                                        vp + static_cast<int>(s_tuv[q][2]));
                                    tsum = std::fma(r_ptr[h_pq], s_top_in.val[nz], tsum);
                                }
                                wr = std::fma(sigma_in, tsum, wr);
                            };
                            accum_top(ai0 + 0, w0[k]);
                            if (ai0 + 1 < dim_in) accum_top(ai0 + 1, w1[k]);
                            if (ai0 + 2 < dim_in) accum_top(ai0 + 2, w2[k]);
                            if (ai0 + 3 < dim_in) accum_top(ai0 + 3, w3[k]);
                        }

                        for (int q0 = 0; q0 < n_low_in; q0 += q_blk) {
                            const int q_cnt =
                                (q0 + q_blk <= n_low_in) ? q_blk : (n_low_in - q0);
                            const int load_n = q_cnt * dim_in;
                            const double* src_q = g_e_in + q0 * dim_in;
                            for (int idx = tid; idx < load_n; idx += 128) {
                                s_e_tile[idx] = gpu_ldg(src_q + idx);
                            }
                            __syncthreads();

                            LIBAOINT_GPU_UNROLL
                            for (int k = 0; k < kMaxJobs; ++k) {
                                const int job = job0 + tid + k * 128;
                                if (job >= chunk_end) break;
                                const int p = job / n_ai_blk;
                                const int ai0 = (job % n_ai_blk) * 4;
                                const int tp = static_cast<int>(s_tuv[p][0]);
                                const int up = static_cast<int>(s_tuv[p][1]);
                                const int vp = static_cast<int>(s_tuv[p][2]);
                                const bool v1 = (ai0 + 1 < dim_in);
                                const bool v2 = (ai0 + 2 < dim_in);
                                const bool v3 = (ai0 + 3 < dim_in);
                                double s0 = w0[k], s1 = w1[k], s2 = w2[k], s3 = w3[k];
                                for (int dq = 0; dq < q_cnt; ++dq) {
                                    const int q = q0 + dq;
                                    const int h_pq = gpu_hermite_index(
                                        tp + static_cast<int>(s_tuv[q][0]),
                                        up + static_cast<int>(s_tuv[q][1]),
                                        vp + static_cast<int>(s_tuv[q][2]));
                                    const double rv = r_ptr[h_pq];
                                    const double* se = s_e_tile + dq * dim_in + ai0;
                                    s0 = std::fma(rv, se[0], s0);
                                    if (v1) s1 = std::fma(rv, se[1], s1);
                                    if (v2) s2 = std::fma(rv, se[2], s2);
                                    if (v3) s3 = std::fma(rv, se[3], s3);
                                }
                                w0[k] = s0; w1[k] = s1; w2[k] = s2; w3[k] = s3;
                            }
                            __syncthreads();
                        }
                    }

                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < kMaxJobs; ++k) {
                        const int job = job0 + tid + k * 128;
                        if (job >= chunk_end) break;
                        const int p = job / n_ai_blk;
                        const int ai0 = (job % n_ai_blk) * 4;
                        const std::size_t col = col0 + static_cast<std::size_t>(ai0);
                        const bool v1 = (ai0 + 1 < dim_in);
                        const bool v2 = (ai0 + 2 < dim_in);
                        const bool v3 = (ai0 + 3 < dim_in);
                        if (p < n_low_out) {
                            const int ord_p =
                                static_cast<int>(s_tuv[p][0]) +
                                static_cast<int>(s_tuv[p][1]) +
                                static_cast<int>(s_tuv[p][2]);
                            const double sg = ((ord_p & 1) != 0) ? -1.0 : 1.0;
                            double* row_dst = w_low_b + static_cast<std::size_t>(p) * N_cols + col;
                            if (first_for_w) {
                                row_dst[0] = sg * w0[k];
                                if (v1) row_dst[1] = sg * w1[k];
                                if (v2) row_dst[2] = sg * w2[k];
                                if (v3) row_dst[3] = sg * w3[k];
                            } else {
                                row_dst[0] = std::fma(sg, w0[k], row_dst[0]);
                                if (v1) row_dst[1] = std::fma(sg, w1[k], row_dst[1]);
                                if (v2) row_dst[2] = std::fma(sg, w2[k], row_dst[2]);
                                if (v3) row_dst[3] = std::fma(sg, w3[k], row_dst[3]);
                            }
                        } else {
                            const std::size_t pt = static_cast<std::size_t>(p - n_low_out);
                            double* row_dst = w_top_b + pt * N_cols + col;
                            if (io == 0 && first_for_w) {
                                row_dst[0] = top_out_scale * w0[k];
                                if (v1) row_dst[1] = top_out_scale * w1[k];
                                if (v2) row_dst[2] = top_out_scale * w2[k];
                                if (v3) row_dst[3] = top_out_scale * w3[k];
                            } else {
                                row_dst[0] = std::fma(top_out_scale, w0[k], row_dst[0]);
                                if (v1) row_dst[1] = std::fma(top_out_scale, w1[k], row_dst[1]);
                                if (v2) row_dst[2] = std::fma(top_out_scale, w2[k], row_dst[2]);
                                if (v3) row_dst[3] = std::fma(top_out_scale, w3[k], row_dst[3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(128, 4)
void eri4c_d0_gemm_pass2b_top_scatter_kernel(
    const Eri4cPairCandD0* __restrict__ outer_chunk,
    int cur_out,
    int out_off,
    const Eri4cPairCandD0* __restrict__ inner_cands,
    int num_inner,
    int dim_in1,
    int dim_in2,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int lo1,
    GpuAxisMode mo1,
    int lo2,
    GpuAxisMode mo2,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ outer_pairs,
    const GpuShellPairEntry* __restrict__ inner_pairs,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ d_W_top,
    const double* __restrict__ d_TileOut,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    constexpr int kTileIn = 8;

    __shared__ GpuPairTopCsr s_top_out;

    const int out_local = static_cast<int>(blockIdx.x);
    if (out_local >= cur_out) return;

    const Eri4cPairCandD0 oc = outer_chunk[out_local];
    const GpuShellPairEntry op_entry = outer_pairs[oc.pair_idx];
    if (op_entry.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int l_out = lo1 + lo2;
    const double out_top_extra = ((l_out & 1) != 0) ? -prescale : prescale;
    load_pair_top_csr_block_device(
        tables, lo1, mo1, lo2, mo2, out_top_extra, tid, 128, s_top_out);
    __syncthreads();

    const int dim_o2 = gpu_axis_output_dim(lo2, mo2);
    const int dim_out = gpu_axis_output_dim(lo1, mo1) * dim_o2;
    const int dim_in = dim_in1 * dim_in2;
    const int n_top_out = s_top_out.n_top;
    const std::size_t N_cols =
        static_cast<std::size_t>(num_inner) * static_cast<std::size_t>(dim_in);
    const double* w_top_b =
        d_W_top + static_cast<std::size_t>(out_local) *
                      static_cast<std::size_t>(n_top_out) * N_cols;
    const double* tile_b =
        d_TileOut + static_cast<std::size_t>(out_local) *
                        static_cast<std::size_t>(dim_out) * N_cols;
    const int total_elem = dim_out * dim_in;
    const int step_y = static_cast<int>(gridDim.y) * kTileIn;
    const int out_global = out_off + out_local;
    const int eff_num_inner =
        diag_sym ? ((out_global + 1 < num_inner) ? (out_global + 1) : num_inner) : num_inner;

    for (int in_base = static_cast<int>(blockIdx.y) * kTileIn;
         in_base < eff_num_inner;
         in_base += step_y) {
        const int in_end =
            (in_base + kTileIn <= eff_num_inner) ? (in_base + kTileIn) : eff_num_inner;
        for (int in_idx = in_base; in_idx < in_end; ++in_idx) {
            const Eri4cPairCandD0 ic = inner_cands[in_idx];
            if (!pass_d0_pair_screen_device(
                    scr_mode, oc.scr_val, ic.scr_val, abs_ps, scr_thresh)) {
                continue;
            }
            if (inner_pairs[ic.pair_idx].nprim_pairs <= 0) continue;

            const bool mirror = braket_sym && (!diag_sym || (out_global > in_idx));
            const std::size_t col0 =
                static_cast<std::size_t>(in_idx) * static_cast<std::size_t>(dim_in);
            for (int elem = tid; elem < total_elem; elem += 128) {
                const int ao = elem / dim_in;
                const int ai = elem % dim_in;
                const std::size_t col = col0 + static_cast<std::size_t>(ai);
                double val = tile_b[static_cast<std::size_t>(ao) * N_cols + col];
                const int nz_end = s_top_out.row_ptr[ao + 1];
                for (int nz = s_top_out.row_ptr[ao]; nz < nz_end; ++nz) {
                    const std::size_t pt = static_cast<std::size_t>(s_top_out.q_top[nz]);
                    val = std::fma(s_top_out.val[nz], w_top_b[pt * N_cols + col], val);
                }
                const int a_o = ao / dim_o2;
                const int b_o = ao % dim_o2;
                const int a_i = ai / dim_in2;
                const int b_i = ai % dim_in2;
                if (outer_is_bra) {
                    scatter_4c_cand_elem_d0_sym_device(
                        oc, ic, a_o, b_o, a_i, b_i, val, mirror, n2, n3, n4, d_out);
                } else {
                    scatter_4c_cand_elem_d0_sym_device(
                        ic, oc, a_i, b_i, a_o, b_o, val, mirror, n2, n3, n4, d_out);
                }
            }
        }
    }
}

}  // namespace

void eval_eri4c_d0_batched_gemm_2pass(
    GpuScratchArena& scratch_arena,
    cudaStream_t stream,
    const Eri4cPairCandD0* d_oc,
    int out_count,
    int out_max_nprim,
    int lo1,
    GpuAxisMode mo1,
    int lo2,
    GpuAxisMode mo2,
    int dim_out,
    const Eri4cPairCandD0* d_ic,
    int in_count,
    int li1,
    GpuAxisMode mi1,
    int li2,
    GpuAxisMode mi2,
    int dim_in,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceBasisCache& o_cache,
    const std::int64_t* o_e_off,
    const double* o_e_val,
    const DeviceBasisCache& i_cache,
    const std::int64_t* i_e_off,
    const double* i_e_val,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* d_dst)
{
    const int l_out = lo1 + lo2;
    const int l_in = li1 + li2;
    const int L_tot = l_out + l_in;
    const int n_low_out = gpu_num_hermite(l_out - 1);
    const int n_top_out = gpu_ncart(l_out);
    const int n_full_out = n_low_out + n_top_out;
    const std::size_t N_cols =
        static_cast<std::size_t>(in_count) * static_cast<std::size_t>(dim_in);
    const std::size_t per_out_doubles =
        N_cols * static_cast<std::size_t>(n_low_out + n_top_out + dim_out);
    const int chunk_cap = static_cast<int>(std::clamp<std::size_t>(
        kMaxEri4cDeviceDoubles / std::max<std::size_t>(1u, per_out_doubles),
        1u,
        static_cast<std::size_t>(out_count)));

    GpuScratchScope gemm_scope(scratch_arena, stream);
    double* d_W_low = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * static_cast<std::size_t>(n_low_out) * N_cols);
    double* d_W_top = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * static_cast<std::size_t>(n_top_out) * N_cols);
    double* d_TileOut = gemm_scope.alloc<double>(
        static_cast<std::size_t>(chunk_cap) * static_cast<std::size_t>(dim_out) * N_cols);

    const int dim_in1 = gpu_axis_output_dim(li1, mi1);
    const int dim_in2 = gpu_axis_output_dim(li2, mi2);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((in_count + 7) / 8));

    for (int out_off = 0; out_off < out_count; out_off += chunk_cap) {
        const int cur_out = std::min(chunk_cap, out_count - out_off);
        const Eri4cPairCandD0* d_oc_chunk = d_oc + out_off;
        const unsigned int gx = static_cast<unsigned int>(cur_out);

        for (int io = 0; io < out_max_nprim; ++io) {
            auto launch_p1 = [&](auto nhl_tag, auto slots_tag, auto et_tag) {
                constexpr int kMaxNHL = decltype(nhl_tag)::value;
                constexpr int kSlots = decltype(slots_tag)::value;
                constexpr int kETile = decltype(et_tag)::value;
                eri4c_d0_gemm_pass1_w_kernel<kMaxNHL, kSlots, kETile><<<
                    dim3(gx, gy), 128u, 0, stream>>>(
                    d_oc_chunk, cur_out, out_off, diag_sym, d_ic, in_count, io,
                    l_out, li1, mi1, li2, mi2,
                    scr_mode, abs_ps, scr_thresh,
                    o_cache.d_shell_pairs.data(),
                    o_cache.d_md_prim_pairs.data(),
                    i_cache.d_shell_pairs.data(),
                    i_cache.d_md_prim_pairs.data(),
                    i_e_off, i_e_val,
                    rsh, tables_view, d_W_low, d_W_top);
            };
            if (L_tot <= 6) {
                launch_p1(
                    std::integral_constant<int, 84>{},
                    std::integral_constant<int, 16>{},
                    std::integral_constant<int, 512>{});
            } else if (L_tot <= 8) {
                launch_p1(
                    std::integral_constant<int, 165>{},
                    std::integral_constant<int, 12>{},
                    std::integral_constant<int, 512>{});
            } else if (L_tot <= 10) {
                launch_p1(
                    std::integral_constant<int, 287>{},
                    std::integral_constant<int, 12>{},
                    std::integral_constant<int, 512>{});
            } else {
                launch_p1(
                    std::integral_constant<int, 455>{},
                    std::integral_constant<int, 8>{},
                    std::integral_constant<int, 512>{});
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            launch_gpu_dgemm_indexed_e_tilde_batched<true>(
                static_cast<std::size_t>(dim_out),
                N_cols,
                static_cast<std::size_t>(n_low_out),
                prescale,
                d_oc_chunk,
                sizeof(Eri4cPairCandD0),
                offsetof(Eri4cPairCandD0, pair_idx),
                o_cache.d_shell_pairs.data(),
                sizeof(GpuShellPairEntry),
                offsetof(GpuShellPairEntry, nprim_pairs),
                o_e_off,
                o_e_val,
                io,
                static_cast<std::size_t>(n_full_out * dim_out),
                d_W_low,
                N_cols,
                static_cast<std::size_t>(n_low_out) * N_cols,
                (io == 0) ? 0.0 : 1.0,
                d_TileOut,
                N_cols,
                static_cast<std::size_t>(dim_out) * N_cols,
                static_cast<std::size_t>(cur_out),
                stream);
        }

        eri4c_d0_gemm_pass2b_top_scatter_kernel<<<dim3(gx, gy), 128u, 0, stream>>>(
            d_oc_chunk, cur_out, out_off, d_ic, in_count, dim_in1, dim_in2,
            outer_is_bra, braket_sym, diag_sym,
            lo1, mo1, lo2, mo2, scr_mode, abs_ps, scr_thresh,
            o_cache.d_shell_pairs.data(),
            i_cache.d_shell_pairs.data(),
            prescale, tables_view, d_W_top, d_TileOut,
            n2, n3, n4, d_dst);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace libaoint::gpu::detail
