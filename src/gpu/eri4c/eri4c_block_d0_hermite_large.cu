// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) mid-cached and large-quartet
// AO-Hermite GPU kernels (Regimes 4C-2B-Fast and 4C-2B-Large) and launchers.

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

// Regime 4C-2B-Fast: High-Throughput Cached 2-Stage AO-Hermite Kernel
// (`3 <= L <= 9`, `both_cached == true`, `dim_out <= 64`,
//  covering `(2,2|1,0)`, `(2,2|2,0)`, `(3,2|2,0)`, `(3,2|2,1)`, `(3,2|2,2)`, `(3,2|3,1)`!).
// Static shared memory: `<= 32.6 KB <= 32,768 B` -> **3 concurrent blocks / SM (`STACK: 0 B`)**!
// Uses 32-lane (`L<=6`) / 12-lane (`L<=8`) unrolled zero-barrier `R` (or 4-warp single-pass `R`
// when `bc <= 4` or `L == 9`), precomputed `s_h_pq`, group-parallel Stage-1, and `MaxR x MaxC` Stage-2!
template <bool IsPureUnitCoulomb, int MaxLTot, int Nty, int Ntx, int MaxR, int MaxC>
__global__ __launch_bounds__(kEri4cHermiteThreads, 3)
void eri4c_block_d0_hermite_mid_cached_kernel(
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
    constexpr int kMidWPool =
        (MaxLTot <= 6) ? 1120 : ((MaxLTot == 7) ? 1320 : ((MaxLTot == 8) ? 1760 : 2800));
    constexpr int kMidScratch =
        (MaxLTot <= 6) ? 2720 : ((MaxLTot == 7) ? 2420 : ((MaxLTot == 8) ? 1980 : 948));
    constexpr int kMaxBatchR =
        (MaxLTot <= 6) ? 32 : ((MaxLTot == 7) ? 20 : ((MaxLTot == 8) ? 12 : 4));
    constexpr int kMaxHPQ = (MaxLTot <= 8) ? 1225 : 1960;
    constexpr int kMaxAcc = MaxR * MaxC;

    union MidScratchUnion {
        double raw[kMidScratch];
        struct {
            double r_slots[4][221];  // max L_tot=9: nherm(9)=220, odd stride 221 -> 884 doubles
            double g_warp[4][16];    // 64 doubles; 884 + 64 = 948 <= kMidScratch
        } warp_r;
    };
    static_assert(sizeof(MidScratchUnion) == static_cast<std::size_t>(kMidScratch) * sizeof(double),
                  "MidScratchUnion must fit within kMidScratch doubles");

    __shared__ double s_W[kMidWPool];
    __shared__ MidScratchUnion s_scratch;
    __shared__ double s_b_sigma_in[kMaxBatchR];
    __shared__ std::uint8_t s_h_pq[kMaxHPQ];
    __shared__ std::uint8_t s_p_odd[128];
    __shared__ std::uint8_t s_active_in[32];
    __shared__ std::uint8_t s_batch_w[kMaxBatchR];
    __shared__ std::uint8_t s_batch_ii[kMaxBatchR];
    __shared__ std::uint8_t s_grp_w[kMaxBatchR];
    __shared__ std::uint8_t s_grp_b0[kMaxBatchR];
    __shared__ std::uint8_t s_grp_b1[kMaxBatchR];
    __shared__ int s_n_active;
    __shared__ int s_batch_cnt;
    __shared__ int s_n_grp;

    const int outer_idx = static_cast<int>(blockIdx.x);
    if (outer_idx >= num_outer) return;
    const Eri4cPairCandD0 oc = outer_cands[outer_idx];
    const GpuShellPairEntry op_entry = outer_pairs[oc.pair_idx];
    if (op_entry.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (Ntx - 1);
    const int ty = tid / Ntx;

    const int l_out = lo1 + lo2;
    const int l_in = li1 + li2;
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int n_low_out = gpu_num_hermite(l_out - 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int n_low_in = gpu_num_hermite(l_in - 1);
    const int nherm_L = gpu_num_hermite(L_tot);
    const int r_slot_stride = nherm_L | 1;  // odd -> 0 FP64 bank conflicts!
    constexpr int r_cap = kMaxBatchR;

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

    const int dim_o2 = gpu_axis_output_dim(lo2, mo2);
    const int dim_out = gpu_axis_output_dim(lo1, mo1) * dim_o2;
    const int dim_i2 = gpu_axis_output_dim(li2, mi2);
    const int dim_in = gpu_axis_output_dim(li1, mi1) * dim_i2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;
    const int w_per_q = dim_in * nherm_out;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int stage1_jobs = n_ai_blk * nherm_out;
    const int p_blk = kMidScratch / dim_out;

    const std::int64_t o_e_base = outer_e_offsets[oc.pair_idx];
    const GpuMdPrimPair* o_pp = outer_prim_pairs + op_entry.prim_pair_offset;
    const int eff_num_inner =
        diag_sym ? ((outer_idx + 1 < num_inner) ? (outer_idx + 1) : num_inner) : num_inner;
    const int step_y = static_cast<int>(gridDim.y) * tile_in;

    for (int in_base = static_cast<int>(blockIdx.y) * tile_in;
         in_base < eff_num_inner;
         in_base += step_y) {
        const int in_count =
            (in_base + tile_in <= eff_num_inner) ? tile_in : (eff_num_inner - in_base);
        if (tid == 0) {
            int na = 0;
            for (int ii_idx = 0; ii_idx < in_count; ++ii_idx) {
                const Eri4cPairCandD0 ic_cand = inner_cands[in_base + ii_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, oc.scr_val, ic_cand.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (inner_pairs[ic_cand.pair_idx].nprim_pairs <= 0) continue;
                s_active_in[na++] = static_cast<std::uint8_t>(ii_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        const int total_cols = n_active * dim_in;
        const int w_active_total = n_active * w_per_q;
        const int w_low_active_total = total_cols * n_low_out;

        double acc[kMaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxAcc; ++k) acc[k] = 0.0;

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuMdPrimPair op = o_pp[io];
            const double sigma_out = op.pref * gpu_int_pow_small(op.half_inv, l_out);
            if (io == 0) {
                for (int idx = tid; idx < w_active_total; idx += kEri4cHermiteThreads) {
                    s_W[idx] = 0.0;
                }
            } else {
                for (int idx = tid; idx < w_low_active_total; idx += kEri4cHermiteThreads) {
                    const int col = idx / n_low_out;
                    const int p = idx % n_low_out;
                    s_W[col * nherm_out + p] = 0.0;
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
                    while (cw < n_active && bc < r_cap) {
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[cw])].pair_idx;
                        const int np_i = inner_pairs[ic_pair_idx].nprim_pairs;
                        const int b_start = bc;
                        while (cii < np_i && bc < r_cap) {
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

                // Advance local cursor deterministically on every thread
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
                if (MaxLTot >= 9 || bc <= 4) {
                    const int warp_id = tid >> 5;
                    if (warp_id < bc) {
                        const int w = static_cast<int>(s_batch_w[warp_id]);
                        const int ii = static_cast<int>(s_batch_ii[warp_id]);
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
                            s_scratch.raw + warp_id * r_slot_stride,
                            s_scratch.warp_r.g_warp[warp_id]);
                    }
                } else if (tid < bc) {
                    const int w = static_cast<int>(s_batch_w[tid]);
                    const int ii = static_cast<int>(s_batch_ii[tid]);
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
                    if constexpr (MaxLTot <= 6) {
                        eval_rsh_hermite_r6_fast_strided_device<IsPureUnitCoulomb, 1>(
                            L_tot, rho, qp, base_pref, rsh, tables,
                            s_scratch.raw + tid * r_slot_stride);
                    } else if constexpr (MaxLTot <= 8) {
                        eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, 1>(
                            L_tot, rho, qp, base_pref, rsh, tables,
                            s_scratch.raw + tid * r_slot_stride);
                    }
                }
                __syncthreads();

                if (dim_in <= 6) {
                    const int par_jobs = n_grp * w_per_q;
                    for (int job = tid; job < par_jobs; job += kEri4cHermiteThreads) {
                        const int g = job / w_per_q;
                        const int rem = job % w_per_q;
                        const int ai = rem / nherm_out;
                        const int p = rem % nherm_out;
                        const std::uint8_t* h_row = s_h_pq + p * nherm_in;
                        const double sc_p = (p < n_low_out) ? 1.0 : sigma_out;
                        const int w = static_cast<int>(s_grp_w[g]);
                        const int b0 = static_cast<int>(s_grp_b0[g]);
                        const int b1 = static_cast<int>(s_grp_b1[g]);
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                        const std::int64_t i_ebase = inner_e_offsets[ic_pair_idx];
                        const int nz_beg = static_cast<int>(g_top_in.row_ptr[ai]);
                        const int nz_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);

                        double s0 = 0.0;
                        for (int b = b0; b < b1; ++b) {
                            const int ii = static_cast<int>(s_batch_ii[b]);
                            const double* g_e_in =
                                inner_e_tilde + i_ebase +
                                static_cast<std::int64_t>(ii) * e_in_sz;
                            const double* s_R_b = s_scratch.raw + b * r_slot_stride;

                            for (int q = 0; q < n_low_in; ++q) {
                                s0 = std::fma(
                                    gpu_ldg(g_e_in + q * dim_in + ai),
                                    s_R_b[static_cast<int>(h_row[q])], s0);
                            }
                            double tsum = 0.0;
                            for (int nz = nz_beg; nz < nz_end; ++nz) {
                                const int q = n_low_in + static_cast<int>(g_top_in.q_top[nz]);
                                tsum = std::fma(
                                    s_R_b[static_cast<int>(h_row[q])],
                                    gpu_ldg(&g_top_in.val[nz]), tsum);
                            }
                            s0 = std::fma(s_b_sigma_in[b], tsum, s0);
                        }
                        double* w_dst = s_W + w * w_per_q + rem;
                        *w_dst = std::fma(sc_p, s0, *w_dst);
                    }
                } else {
                    const int par_jobs = n_grp * stage1_jobs;
                    for (int job = tid; job < par_jobs; job += kEri4cHermiteThreads) {
                        const int g = job / stage1_jobs;
                        const int rem = job % stage1_jobs;
                        const int ai0 = (rem / nherm_out) * 4;
                        const int p = rem % nherm_out;
                        const std::uint8_t* h_row = s_h_pq + p * nherm_in;
                        const bool v1 = (ai0 + 1 < dim_in);
                        const bool v2 = (ai0 + 2 < dim_in);
                        const bool v3 = (ai0 + 3 < dim_in);
                        const double sc_p = (p < n_low_out) ? 1.0 : sigma_out;
                        const int w = static_cast<int>(s_grp_w[g]);
                        const int b0 = static_cast<int>(s_grp_b0[g]);
                        const int b1 = static_cast<int>(s_grp_b1[g]);
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                        const std::int64_t i_ebase = inner_e_offsets[ic_pair_idx];

                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                        for (int b = b0; b < b1; ++b) {
                            const int ii = static_cast<int>(s_batch_ii[b]);
                            const double* g_e_in =
                                inner_e_tilde + i_ebase +
                                static_cast<std::int64_t>(ii) * e_in_sz;
                            const double* s_R_b = s_scratch.raw + b * r_slot_stride;
                            const double sig_in = s_b_sigma_in[b];

                            for (int q = 0; q < n_low_in; ++q) {
                                const double r_val = s_R_b[static_cast<int>(h_row[q])];
                                const double* ge = g_e_in + q * dim_in + ai0;
                                s0 = std::fma(gpu_ldg(ge), r_val, s0);
                                if (v1) s1 = std::fma(gpu_ldg(ge + 1), r_val, s1);
                                if (v2) s2 = std::fma(gpu_ldg(ge + 2), r_val, s2);
                                if (v3) s3 = std::fma(gpu_ldg(ge + 3), r_val, s3);
                            }

                            auto accum_top_col = [&](int ai, double& s_col) {
                                double tsum = 0.0;
                                const int nz_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);
                                for (int nz = static_cast<int>(g_top_in.row_ptr[ai]); nz < nz_end; ++nz) {
                                    const int q = n_low_in + static_cast<int>(g_top_in.q_top[nz]);
                                    tsum = std::fma(
                                        s_R_b[static_cast<int>(h_row[q])],
                                        gpu_ldg(&g_top_in.val[nz]), tsum);
                                }
                                s_col = std::fma(sig_in, tsum, s_col);
                            };
                            accum_top_col(ai0 + 0, s0);
                            if (v1) accum_top_col(ai0 + 1, s1);
                            if (v2) accum_top_col(ai0 + 2, s2);
                            if (v3) accum_top_col(ai0 + 3, s3);
                        }

                        double* w_dst = s_W + w * w_per_q;
                        w_dst[(ai0 + 0) * nherm_out + p] =
                            std::fma(sc_p, s0, w_dst[(ai0 + 0) * nherm_out + p]);
                        if (v1) {
                            w_dst[(ai0 + 1) * nherm_out + p] =
                                std::fma(sc_p, s1, w_dst[(ai0 + 1) * nherm_out + p]);
                        }
                        if (v2) {
                            w_dst[(ai0 + 2) * nherm_out + p] =
                                std::fma(sc_p, s2, w_dst[(ai0 + 2) * nherm_out + p]);
                        }
                        if (v3) {
                            w_dst[(ai0 + 3) * nherm_out + p] =
                                std::fma(sc_p, s3, w_dst[(ai0 + 3) * nherm_out + p]);
                        }
                    }
                }
                __syncthreads();
            }

            const double* g_e_out =
                outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;
            for (int p0 = 0; p0 < n_low_out; p0 += p_blk) {
                const int p_cnt = (p0 + p_blk <= n_low_out) ? p_blk : (n_low_out - p0);
                const int load_cnt = p_cnt * dim_out;
                const double* src = g_e_out + p0 * dim_out;
                for (int idx = tid; idx < load_cnt; idx += kEri4cHermiteThreads) {
                    const int p = p0 + (idx / dim_out);
                    const double sc = (s_p_odd[p] != 0u) ? -prescale : prescale;
                    s_scratch.raw[idx] = sc * gpu_ldg(src + idx);
                }
                __syncthreads();

                for (int dp = 0; dp < p_cnt; ++dp) {
                    const double* e_row = s_scratch.raw + dp * dim_out;
                    double ev[MaxR];
                    LIBAOINT_GPU_UNROLL
                    for (int r = 0; r < MaxR; ++r) {
                        const int ao = ty + r * Nty;
                        ev[r] = (ao < dim_out) ? e_row[ao] : 0.0;
                    }
                    const int p = p0 + dp;
                    LIBAOINT_GPU_UNROLL
                    for (int c = 0; c < MaxC; ++c) {
                        const int col = tx + c * Ntx;
                        if (col < total_cols) {
                            const double wv = s_W[col * nherm_out + p];
                            LIBAOINT_GPU_UNROLL
                            for (int r = 0; r < MaxR; ++r) {
                                acc[r * MaxC + c] = std::fma(ev[r], wv, acc[r * MaxC + c]);
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Apply constant sparse `g_top_out` ONCE across all `io` primitives!
        {
            const double out_top_sign = ((l_out & 1) != 0) ? -prescale : prescale;
            LIBAOINT_GPU_UNROLL
            for (int r = 0; r < MaxR; ++r) {
                const int ao = ty + r * Nty;
                if (ao < dim_out) {
                    const int nz_end = static_cast<int>(g_top_out.row_ptr[ao + 1]);
                    for (int nz = static_cast<int>(g_top_out.row_ptr[ao]); nz < nz_end; ++nz) {
                        const int p_top = n_low_out + static_cast<int>(g_top_out.q_top[nz]);
                        const double cv = out_top_sign * gpu_ldg(&g_top_out.val[nz]);
                        LIBAOINT_GPU_UNROLL
                        for (int c = 0; c < MaxC; ++c) {
                            const int col = tx + c * Ntx;
                            if (col < total_cols) {
                                acc[r * MaxC + c] =
                                    std::fma(cv, s_W[col * nherm_out + p_top], acc[r * MaxC + c]);
                            }
                        }
                    }
                }
            }
        }

        LIBAOINT_GPU_UNROLL
        for (int c = 0; c < MaxC; ++c) {
            const int col = tx + c * Ntx;
            if (col >= total_cols) break;
            const int w = col / dim_in;
            const int ab_i = col % dim_in;
            const int a_i = ab_i / dim_i2;
            const int b_i = ab_i % dim_i2;
            const int in_orig = in_base + static_cast<int>(s_active_in[w]);
            const Eri4cPairCandD0 ic = inner_cands[in_orig];
            const bool mirror = braket_sym && (!diag_sym || (outer_idx > in_orig));
            LIBAOINT_GPU_UNROLL
            for (int r = 0; r < MaxR; ++r) {
                const int ao = ty + r * Nty;
                if (ao >= dim_out) break;
                const int a_o = ao / dim_o2;
                const int b_o = ao % dim_o2;
                const double val = acc[r * MaxC + c];
                if (outer_is_bra) {
                    scatter_4c_cand_elem_d0_sym_device(
                        oc, ic, a_o, b_o, a_i, b_i, val, mirror, n2, n3, n4, d_out);
                } else {
                    scatter_4c_cand_elem_d0_sym_device(
                        ic, oc, a_i, b_i, a_o, b_o, val, mirror, n2, n3, n4, d_out);
                }
            }
        }
        __syncthreads();
    }
}


// Regime 4C-2B-Large: 2-Stage Tiled AO-Hermite Kernel (`3 <= L <= 12`, `la..ld <= 4`,
//  `w_per_q <= 4116`, `dim_out <= 64`, `dim_in <= Ntx * MaxC`, covering `(dd|dd)`,
//  `(fd|fd)`, `(ff|dd)`, `(ff|fd)`, `(ff|ff)`, plus uncached `> 256 MB` fallback).
// Uses pre-cached `d_e_tilde`, 4-warp parallel `R` (`L <= 10, n_active >= 4`) or
// 128-thread `R` + 4-col Stage-1, and `p`-tiled `MaxR x MaxC` register-blocked Stage-2!
// Static shared memory: `~48.8 KB < 49,152 B` (2 concurrent blocks/SM on Pascal sm_61).
template <int Nty, int Ntx, int MaxR, int MaxC>
__global__ __launch_bounds__(kEri4cHermiteThreads, 2)
void eri4c_block_d0_hermite_large_quartet_kernel(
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
    const GpuRysPreparedPair* __restrict__ outer_prim_pairs,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    const GpuShellPairEntry* __restrict__ inner_pairs,
    const GpuRysPreparedPair* __restrict__ inner_prim_pairs,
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
    constexpr int kLargeScratch = 1620;  // >= 455+576+588=1619; keeps static shmem <= 48,795 B!
    constexpr int kMaxAcc = MaxR * MaxC;

    union LargeScratchUnion {
        double raw[kLargeScratch];
        struct {
            double r_area[kLargeScratch - 52];
            double g_warp[4][13];
        } warp_r;
        struct {
            double r[455];
            double e_ax[3 * kSmallHermiteEAxisStride4];
            double strip[kLargeScratch - 455 - 3 * kSmallHermiteEAxisStride4];
        } uncached_s1;
        struct {
            double e_ax[3 * kSmallHermiteEAxisStride4];
            double strip[kLargeScratch - 3 * kSmallHermiteEAxisStride4];
        } uncached_s2;
    };
    static_assert(sizeof(LargeScratchUnion) == static_cast<std::size_t>(kLargeScratch) * sizeof(double),
                  "LargeScratchUnion must not exceed kLargeScratch doubles");

    __shared__ double s_W[kEri4cMaxEPairDoubles];
    __shared__ LargeScratchUnion s_scratch;
    __shared__ double s_G[13];
    __shared__ double s_b_sigma_in[12];
    __shared__ GpuSmallAxisCsr s_csr_o1;
    __shared__ GpuSmallAxisCsr s_csr_o2;
    __shared__ GpuSmallAxisCsr s_csr_i1;
    __shared__ GpuSmallAxisCsr s_csr_i2;
    __shared__ std::uint8_t s_tuv[165][3];
    __shared__ std::uint8_t s_active_in[32];
    __shared__ std::uint8_t s_batch_w[12];
    __shared__ std::uint8_t s_batch_ii[12];
    __shared__ int s_n_active;
    __shared__ int s_batch_cnt;

    const int outer_idx = static_cast<int>(blockIdx.x);
    if (outer_idx >= num_outer) return;
    const Eri4cPairCandD0 oc = outer_cands[outer_idx];
    const GpuShellPairEntry op_entry = outer_pairs[oc.pair_idx];
    if (op_entry.nprim_pairs <= 0) return;

    const std::int64_t o_e_base =
        (outer_e_offsets != nullptr && outer_e_tilde != nullptr)
            ? outer_e_offsets[oc.pair_idx]
            : -1;
    const bool have_o_cache = (o_e_base >= 0);
    const bool have_i_cache = (inner_e_offsets != nullptr && inner_e_tilde != nullptr);
    const bool use_dual_top = (have_o_cache && have_i_cache);

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & (Ntx - 1);
    const int ty = tid / Ntx;
    const auto& H12 = *tables.hermite12;

    const int l_out = lo1 + lo2;
    const int l_in = li1 + li2;
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int n_low_out = gpu_num_hermite(l_out - 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int n_low_in = gpu_num_hermite(l_in - 1);
    const int nherm_L = gpu_num_hermite(L_tot);
    const int r_slot_stride = nherm_L | 1;  // odd -> 0 FP64 bank conflicts!
    const int r_scratch_avail = (L_tot > 8) ? (kLargeScratch - 52) : kLargeScratch;
    int r_cap = r_scratch_avail / r_slot_stride;
    if (r_cap > 12) r_cap = 12;
    if (r_cap < 1) r_cap = 1;

    const GpuPairTopCsr& g_top_out =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(lo1, mo1, lo2, mo2)];
    const GpuPairTopCsr& g_top_in =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(li1, mi1, li2, mi2)];
    const int max_pair_ord = (l_out > l_in) ? l_out : l_in;
    load_hermite_tuv_block_device(
        tables, gpu_num_hermite(max_pair_ord), tid, kEri4cHermiteThreads, s_tuv);
    if (!have_o_cache || !have_i_cache) {
        if (tid == 0) {
            const auto& ftab = *tables.fused_xform;
            if (!have_o_cache) {
                init_small_axis_csr_serial_device(lo1, mo1, ftab, s_csr_o1);
                init_small_axis_csr_serial_device(lo2, mo2, ftab, s_csr_o2);
            }
            if (!have_i_cache) {
                init_small_axis_csr_serial_device(li1, mi1, ftab, s_csr_i1);
                init_small_axis_csr_serial_device(li2, mi2, ftab, s_csr_i2);
            }
        }
    }
    __syncthreads();

    const int dim_o2 = gpu_axis_output_dim(lo2, mo2);
    const int dim_out = gpu_axis_output_dim(lo1, mo1) * dim_o2;
    const int dim_i2 = gpu_axis_output_dim(li2, mi2);
    const int dim_in = gpu_axis_output_dim(li1, mi1) * dim_i2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;
    const int e_in_active_rows = use_dual_top ? n_low_in : nherm_in;
    const int e_out_active_rows = use_dual_top ? n_low_out : nherm_out;
    const int e_in_active_sz = e_in_active_rows * dim_in;
    if (e_in_active_sz > 2048 && r_cap > 2) {
        r_cap = 2;  // leave >= 710 doubles in `s_scratch` to tile-cache `g_e_in`!
    }
    const int w_per_q = dim_in * nherm_out;
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int stage1_jobs = n_ai_blk * nherm_out;
    const int p_blk = kLargeScratch / dim_out;

    constexpr int kStripPoolDoubles = 84 * 7;
    const int max_si = kStripPoolDoubles / nherm_in;
    const int max_so = kStripPoolDoubles / nherm_out;
    const int strip_cap_i = (dim_in < max_si) ? dim_in : max_si;
    const int strip_cap_o = (dim_out < max_so) ? dim_out : max_so;

    const GpuRysPreparedPair* o_pp = outer_prim_pairs + op_entry.prim_pair_offset;
    const int eff_num_inner =
        diag_sym ? ((outer_idx + 1 < num_inner) ? (outer_idx + 1) : num_inner) : num_inner;
    const int step_y = static_cast<int>(gridDim.y) * tile_in;

    for (int in_base = static_cast<int>(blockIdx.y) * tile_in;
         in_base < eff_num_inner;
         in_base += step_y) {
        const int in_count =
            (in_base + tile_in <= eff_num_inner) ? tile_in : (eff_num_inner - in_base);
        if (tid == 0) {
            int na = 0;
            for (int ii_idx = 0; ii_idx < in_count; ++ii_idx) {
                const Eri4cPairCandD0 ic_cand = inner_cands[in_base + ii_idx];
                if (!pass_d0_pair_screen_device(
                        scr_mode, oc.scr_val, ic_cand.scr_val, abs_ps, scr_thresh)) {
                    continue;
                }
                if (inner_pairs[ic_cand.pair_idx].nprim_pairs <= 0) continue;
                s_active_in[na++] = static_cast<std::uint8_t>(ii_idx);
            }
            s_n_active = na;
        }
        __syncthreads();
        const int n_active = s_n_active;
        if (n_active == 0) continue;

        const int total_cols = n_active * dim_in;
        const int w_active_total = n_active * w_per_q;
        const int w_low_active_total = total_cols * e_out_active_rows;

        double acc[kMaxAcc];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxAcc; ++k) acc[k] = 0.0;

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            const double sigma_out =
                use_dual_top ? (op.pref * gpu_int_pow_small(op.half_inv, l_out)) : 1.0;
            if (!use_dual_top || io == 0) {
                for (int idx = tid; idx < w_active_total; idx += kEri4cHermiteThreads) {
                    s_W[idx] = 0.0;
                }
            } else {
                for (int idx = tid; idx < w_low_active_total; idx += kEri4cHermiteThreads) {
                    const int col = idx / n_low_out;
                    const int p = idx % n_low_out;
                    s_W[col * nherm_out + p] = 0.0;
                }
            }
            __syncthreads();

            if (have_i_cache) {
                int cur_w = 0;
                int cur_ii = 0;
                while (cur_w < n_active) {
                    if (tid == 0) {
                        int bc = 0;
                        int cw = cur_w;
                        int cii = cur_ii;
                        while (cw < n_active && bc < r_cap) {
                            const int ic_pair_idx =
                                inner_cands[in_base + static_cast<int>(s_active_in[cw])].pair_idx;
                            const int np_i = inner_pairs[ic_pair_idx].nprim_pairs;
                            if (cii < np_i) {
                                s_batch_w[bc] = static_cast<std::uint8_t>(cw);
                                s_batch_ii[bc] = static_cast<std::uint8_t>(cii);
                                ++bc;
                                ++cii;
                            }
                            if (cii >= np_i) {
                                ++cw;
                                cii = 0;
                            }
                        }
                        s_batch_cnt = bc;
                    }
                    __syncthreads();
                    const int bc = s_batch_cnt;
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

                    if (L_tot > 8 || (bc <= 4 && L_tot >= 5)) {
                        const int warp_id = tid >> 5;
                        const int lane = tid & 31;
                        double* my_g_warp =
                            (L_tot > 8) ? s_scratch.warp_r.g_warp[warp_id] : nullptr;
                        for (int b = warp_id; b < bc; b += 4) {
                            const int w = static_cast<int>(s_batch_w[b]);
                            const int ii = static_cast<int>(s_batch_ii[b]);
                            const int ic_pair_idx =
                                inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                            const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                            const GpuRysPreparedPair ip =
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
                                s_scratch.raw + b * r_slot_stride, my_g_warp);
                            if (lane == 0) {
                                s_b_sigma_in[b] = ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                            }
                        }
                    } else if (tid < bc) {
                        const int w = static_cast<int>(s_batch_w[tid]);
                        const int ii = static_cast<int>(s_batch_ii[tid]);
                        const int ic_pair_idx =
                            inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                        const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                        const GpuRysPreparedPair ip =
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
                        eval_rsh_hermite_r8_fast_strided_device<false, 1>(
                            L_tot, rho, qp, base_pref, rsh, tables,
                            s_scratch.raw + tid * r_slot_stride);
                        s_b_sigma_in[tid] = ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                    }
                    __syncthreads();

                    if (e_in_active_sz > 2048) {
                        double* s_e_tile = s_scratch.raw + bc * r_slot_stride;
                        const int q_blk = (kLargeScratch - bc * r_slot_stride) / dim_in;
                        for (int b = 0; b < bc; ++b) {
                            const int w = static_cast<int>(s_batch_w[b]);
                            const int ii = static_cast<int>(s_batch_ii[b]);
                            const int ic_pair_idx =
                                inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                            const double* g_e_in =
                                inner_e_tilde + inner_e_offsets[ic_pair_idx] +
                                static_cast<std::int64_t>(ii) * e_in_sz;
                            const double* s_R_b = s_scratch.raw + b * r_slot_stride;
                            const double sig_in = s_b_sigma_in[b];
                            double* w_dst = s_W + w * w_per_q;

                            if (use_dual_top) {
                                for (int job = tid; job < stage1_jobs; job += kEri4cHermiteThreads) {
                                    const int ai_blk = job / nherm_out;
                                    const int p = job % nherm_out;
                                    const int ai0 = ai_blk * 4;
                                    const int tp = static_cast<int>(s_tuv[p][0]);
                                    const int up = static_cast<int>(s_tuv[p][1]);
                                    const int vp = static_cast<int>(s_tuv[p][2]);
                                    const double sc_p = (p < n_low_out) ? sig_in : (sigma_out * sig_in);
                                    for (int c = 0; c < 4; ++c) {
                                        const int ai = ai0 + c;
                                        if (ai >= dim_in) break;
                                        double tsum = 0.0;
                                        const int nz_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);
                                        for (int nz = static_cast<int>(g_top_in.row_ptr[ai]); nz < nz_end; ++nz) {
                                            const int q = n_low_in + static_cast<int>(g_top_in.q_top[nz]);
                                            const int h_pq = gpu_hermite_index(
                                                tp + static_cast<int>(s_tuv[q][0]),
                                                up + static_cast<int>(s_tuv[q][1]),
                                                vp + static_cast<int>(s_tuv[q][2]));
                                            tsum = std::fma(s_R_b[h_pq], gpu_ldg(&g_top_in.val[nz]), tsum);
                                        }
                                        w_dst[ai * nherm_out + p] =
                                            std::fma(sc_p, tsum, w_dst[ai * nherm_out + p]);
                                    }
                                }
                            }

                            for (int q0 = 0; q0 < e_in_active_rows; q0 += q_blk) {
                                const int q_cnt =
                                    (q0 + q_blk <= e_in_active_rows) ? q_blk : (e_in_active_rows - q0);
                                const int load_n = q_cnt * dim_in;
                                const double* src_q = g_e_in + q0 * dim_in;
                                for (int idx = tid; idx < load_n; idx += kEri4cHermiteThreads) {
                                    s_e_tile[idx] = gpu_ldg(src_q + idx);
                                }
                                __syncthreads();

                                for (int job = tid; job < stage1_jobs; job += kEri4cHermiteThreads) {
                                    const int ai_blk = job / nherm_out;
                                    const int p = job % nherm_out;
                                    const int ai0 = ai_blk * 4;
                                    const int tp = static_cast<int>(s_tuv[p][0]);
                                    const int up = static_cast<int>(s_tuv[p][1]);
                                    const int vp = static_cast<int>(s_tuv[p][2]);
                                    const bool v1 = (ai0 + 1 < dim_in);
                                    const bool v2 = (ai0 + 2 < dim_in);
                                    const bool v3 = (ai0 + 3 < dim_in);
                                    const double sc_p = (p < e_out_active_rows) ? 1.0 : sigma_out;
                                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                                    for (int dq = 0; dq < q_cnt; ++dq) {
                                        const int q = q0 + dq;
                                        const int h_pq = gpu_hermite_index(
                                            tp + static_cast<int>(s_tuv[q][0]),
                                            up + static_cast<int>(s_tuv[q][1]),
                                            vp + static_cast<int>(s_tuv[q][2]));
                                        const double r_val = s_R_b[h_pq];
                                        const double* se = s_e_tile + dq * dim_in + ai0;
                                        s0 = std::fma(se[0], r_val, s0);
                                        if (v1) s1 = std::fma(se[1], r_val, s1);
                                        if (v2) s2 = std::fma(se[2], r_val, s2);
                                        if (v3) s3 = std::fma(se[3], r_val, s3);
                                    }
                                    w_dst[(ai0 + 0) * nherm_out + p] =
                                        std::fma(sc_p, s0, w_dst[(ai0 + 0) * nherm_out + p]);
                                    if (v1) {
                                        w_dst[(ai0 + 1) * nherm_out + p] =
                                            std::fma(sc_p, s1, w_dst[(ai0 + 1) * nherm_out + p]);
                                    }
                                    if (v2) {
                                        w_dst[(ai0 + 2) * nherm_out + p] =
                                            std::fma(sc_p, s2, w_dst[(ai0 + 2) * nherm_out + p]);
                                    }
                                    if (v3) {
                                        w_dst[(ai0 + 3) * nherm_out + p] =
                                            std::fma(sc_p, s3, w_dst[(ai0 + 3) * nherm_out + p]);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    } else {
                        for (int job = tid; job < stage1_jobs; job += kEri4cHermiteThreads) {
                            const int ai_blk = job / nherm_out;
                            const int p = job % nherm_out;
                            const int ai0 = ai_blk * 4;
                            const int tp = static_cast<int>(s_tuv[p][0]);
                            const int up = static_cast<int>(s_tuv[p][1]);
                            const int vp = static_cast<int>(s_tuv[p][2]);
                            const bool v1 = (ai0 + 1 < dim_in);
                            const bool v2 = (ai0 + 2 < dim_in);
                            const bool v3 = (ai0 + 3 < dim_in);
                            const double sc_p = (p < e_out_active_rows) ? 1.0 : sigma_out;

                            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                            for (int b = 0; b < bc; ++b) {
                                const int w = static_cast<int>(s_batch_w[b]);
                                const int ii = static_cast<int>(s_batch_ii[b]);
                                const int ic_pair_idx =
                                    inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                                const double* g_e_in =
                                    inner_e_tilde + inner_e_offsets[ic_pair_idx] +
                                    static_cast<std::int64_t>(ii) * e_in_sz;
                                const double* s_R_b = s_scratch.raw + b * r_slot_stride;

                                for (int q = 0; q < e_in_active_rows; ++q) {
                                    const int h_pq = gpu_hermite_index(
                                        tp + static_cast<int>(s_tuv[q][0]),
                                        up + static_cast<int>(s_tuv[q][1]),
                                        vp + static_cast<int>(s_tuv[q][2]));
                                    const double r_val = s_R_b[h_pq];
                                    const double* ge = g_e_in + q * dim_in + ai0;
                                    s0 = std::fma(gpu_ldg(ge), r_val, s0);
                                    if (v1) s1 = std::fma(gpu_ldg(ge + 1), r_val, s1);
                                    if (v2) s2 = std::fma(gpu_ldg(ge + 2), r_val, s2);
                                    if (v3) s3 = std::fma(gpu_ldg(ge + 3), r_val, s3);
                                }

                                if (use_dual_top) {
                                    const double sig_in = s_b_sigma_in[b];
                                    auto accum_top_col = [&](int ai, double& s_col) {
                                        double tsum = 0.0;
                                        const int nz_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);
                                        for (int nz = static_cast<int>(g_top_in.row_ptr[ai]); nz < nz_end; ++nz) {
                                            const int q = n_low_in + static_cast<int>(g_top_in.q_top[nz]);
                                            const int h_pq = gpu_hermite_index(
                                                tp + static_cast<int>(s_tuv[q][0]),
                                                up + static_cast<int>(s_tuv[q][1]),
                                                vp + static_cast<int>(s_tuv[q][2]));
                                            tsum = std::fma(s_R_b[h_pq], gpu_ldg(&g_top_in.val[nz]), tsum);
                                        }
                                        s_col = std::fma(sig_in, tsum, s_col);
                                    };
                                    accum_top_col(ai0 + 0, s0);
                                    if (v1) accum_top_col(ai0 + 1, s1);
                                    if (v2) accum_top_col(ai0 + 2, s2);
                                    if (v3) accum_top_col(ai0 + 3, s3);
                                }

                                if (b + 1 == bc || static_cast<int>(s_batch_w[b + 1]) != w) {
                                    double* w_dst = s_W + w * w_per_q;
                                    w_dst[(ai0 + 0) * nherm_out + p] =
                                        std::fma(sc_p, s0, w_dst[(ai0 + 0) * nherm_out + p]);
                                    if (v1) {
                                        w_dst[(ai0 + 1) * nherm_out + p] =
                                            std::fma(sc_p, s1, w_dst[(ai0 + 1) * nherm_out + p]);
                                    }
                                    if (v2) {
                                        w_dst[(ai0 + 2) * nherm_out + p] =
                                            std::fma(sc_p, s2, w_dst[(ai0 + 2) * nherm_out + p]);
                                    }
                                    if (v3) {
                                        w_dst[(ai0 + 3) * nherm_out + p] =
                                            std::fma(sc_p, s3, w_dst[(ai0 + 3) * nherm_out + p]);
                                    }
                                    s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            } else {
                // Uncached `> 256 MB` VRAM cap fallback Stage-1
                double* s_R = s_scratch.uncached_s1.r;
                double* s_e_ax = s_scratch.uncached_s1.e_ax;
                double* s_strip = s_scratch.uncached_s1.strip;

                for (int w = 0; w < n_active; ++w) {
                    const int ic_pair_idx =
                        inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                    const GpuShellPairEntry ip_entry = inner_pairs[ic_pair_idx];
                    const GpuRysPreparedPair* i_pp =
                        inner_prim_pairs + ip_entry.prim_pair_offset;
                    double* w_dst = s_W + w * w_per_q;

                    for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                        const GpuRysPreparedPair ip = i_pp[ii];
                        const double pq[3] = {
                            op.center[0] - ip.center[0],
                            op.center[1] - ip.center[1],
                            op.center[2] - ip.center[2],
                        };
                        if (tid < 3) {
                            build_gen_hermite_e_axis_device(
                                li1, li2, ip.half_inv, ip.minus_first[tid], ip.minus_second[tid],
                                s_e_ax + tid * kSmallHermiteEAxisStride4);
                        }
                        if (tid == 0) {
                            const double ex41 = 1.0 / (op.zeta + ip.zeta);
                            const double rho = op.zeta * ip.zeta * ex41;
                            const double base_pref = kGpuTwoPi52 * std::sqrt(ex41);
                            eval_rsh_r000_compact12_device(
                                L_tot, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G);
                        }
                        __syncthreads();

                        eval_tetrahedral_hermite_r_inplace_block_device(L_tot, H12, s_G, pq, s_R);

                        for (int ai0 = 0; ai0 < dim_in; ai0 += strip_cap_i) {
                            const int cnt_i =
                                (ai0 + strip_cap_i <= dim_in) ? strip_cap_i : (dim_in - ai0);
                            build_pair_ao_hermite_strip7_from_eax_block_device(
                                s_csr_i1, s_csr_i2, ip.pref, /*ket_sign=*/true,
                                s_tuv, nherm_in, ai0, cnt_i,
                                s_e_ax, kSmallHermiteEAxisStride4, s_strip);

                            const int sub_w = cnt_i * nherm_out;
                            for (int idx = tid; idx < sub_w; idx += kEri4cHermiteThreads) {
                                const int dai = idx / nherm_out;
                                const int p = idx % nherm_out;
                                const int tp = static_cast<int>(s_tuv[p][0]);
                                const int up = static_cast<int>(s_tuv[p][1]);
                                const int vp = static_cast<int>(s_tuv[p][2]);
                                double sum = 0.0;
                                for (int q = 0; q < nherm_in; ++q) {
                                    const int h_pq = gpu_hermite_index(
                                        tp + static_cast<int>(s_tuv[q][0]),
                                        up + static_cast<int>(s_tuv[q][1]),
                                        vp + static_cast<int>(s_tuv[q][2]));
                                    sum = std::fma(s_strip[q * cnt_i + dai], s_R[h_pq], sum);
                                }
                                w_dst[(ai0 + dai) * nherm_out + p] += sum;
                            }
                            __syncthreads();
                        }
                    }
                }
            }

            if (have_o_cache) {
                const double* g_e_out =
                    outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;
                for (int p0 = 0; p0 < e_out_active_rows; p0 += p_blk) {
                    const int p_cnt =
                        (p0 + p_blk <= e_out_active_rows) ? p_blk : (e_out_active_rows - p0);
                    const int load_cnt = p_cnt * dim_out;
                    const double* src = g_e_out + p0 * dim_out;
                    for (int idx = tid; idx < load_cnt; idx += kEri4cHermiteThreads) {
                        const int p = p0 + (idx / dim_out);
                        const int ord_p =
                            static_cast<int>(s_tuv[p][0]) +
                            static_cast<int>(s_tuv[p][1]) +
                            static_cast<int>(s_tuv[p][2]);
                        const double sc =
                            (have_i_cache && ((ord_p & 1) != 0)) ? -prescale : prescale;
                        s_scratch.raw[idx] = sc * gpu_ldg(src + idx);
                    }
                    __syncthreads();

                    for (int dp = 0; dp < p_cnt; ++dp) {
                        const double* e_row = s_scratch.raw + dp * dim_out;
                        double ev[MaxR];
                        LIBAOINT_GPU_UNROLL
                        for (int r = 0; r < MaxR; ++r) {
                            const int ao = ty + r * Nty;
                            ev[r] = (ao < dim_out) ? e_row[ao] : 0.0;
                        }
                        const int p = p0 + dp;
                        LIBAOINT_GPU_UNROLL
                        for (int c = 0; c < MaxC; ++c) {
                            const int col = tx + c * Ntx;
                            if (col < total_cols) {
                                const double wv = s_W[col * nherm_out + p];
                                LIBAOINT_GPU_UNROLL
                                for (int r = 0; r < MaxR; ++r) {
                                    acc[r * MaxC + c] = std::fma(ev[r], wv, acc[r * MaxC + c]);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
                double* s_e_ax = s_scratch.uncached_s2.e_ax;
                double* s_strip = s_scratch.uncached_s2.strip;
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        lo1, lo2, op.half_inv, op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kSmallHermiteEAxisStride4);
                }
                __syncthreads();

                for (int ao0 = 0; ao0 < dim_out; ao0 += strip_cap_o) {
                    const int cnt_o =
                        (ao0 + strip_cap_o <= dim_out) ? strip_cap_o : (dim_out - ao0);
                    build_pair_ao_hermite_strip7_from_eax_block_device(
                        s_csr_o1, s_csr_o2, prescale * op.pref, /*ket_sign=*/have_i_cache,
                        s_tuv, nherm_out, ao0, cnt_o,
                        s_e_ax, kSmallHermiteEAxisStride4, s_strip);

                    for (int p = 0; p < nherm_out; ++p) {
                        const double* e_row = s_strip + p * cnt_o;
                        double ev[MaxR];
                        bool any_r = false;
                        LIBAOINT_GPU_UNROLL
                        for (int r = 0; r < MaxR; ++r) {
                            const int ao = ty + r * Nty;
                            if (ao >= ao0 && ao < ao0 + cnt_o) {
                                ev[r] = e_row[ao - ao0];
                                any_r = true;
                            } else {
                                ev[r] = 0.0;
                            }
                        }
                        if (any_r) {
                            LIBAOINT_GPU_UNROLL
                            for (int c = 0; c < MaxC; ++c) {
                                const int col = tx + c * Ntx;
                                if (col < total_cols) {
                                    const double wv = s_W[col * nherm_out + p];
                                    LIBAOINT_GPU_UNROLL
                                    for (int r = 0; r < MaxR; ++r) {
                                        acc[r * MaxC + c] =
                                            std::fma(ev[r], wv, acc[r * MaxC + c]);
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (use_dual_top) {
            const double out_top_sign = ((l_out & 1) != 0) ? -prescale : prescale;
            LIBAOINT_GPU_UNROLL
            for (int r = 0; r < MaxR; ++r) {
                const int ao = ty + r * Nty;
                if (ao < dim_out) {
                    const int nz_end = static_cast<int>(g_top_out.row_ptr[ao + 1]);
                    for (int nz = static_cast<int>(g_top_out.row_ptr[ao]); nz < nz_end; ++nz) {
                        const int p_top = n_low_out + static_cast<int>(g_top_out.q_top[nz]);
                        const double cv = out_top_sign * gpu_ldg(&g_top_out.val[nz]);
                        LIBAOINT_GPU_UNROLL
                        for (int c = 0; c < MaxC; ++c) {
                            const int col = tx + c * Ntx;
                            if (col < total_cols) {
                                acc[r * MaxC + c] =
                                    std::fma(cv, s_W[col * nherm_out + p_top], acc[r * MaxC + c]);
                            }
                        }
                    }
                }
            }
        }

        LIBAOINT_GPU_UNROLL
        for (int c = 0; c < MaxC; ++c) {
            const int col = tx + c * Ntx;
            if (col >= total_cols) break;
            const int w = col / dim_in;
            const int ab_i = col % dim_in;
            const int a_i = ab_i / dim_i2;
            const int b_i = ab_i % dim_i2;
            const int in_orig = in_base + static_cast<int>(s_active_in[w]);
            const Eri4cPairCandD0 ic = inner_cands[in_orig];
            const bool mirror = braket_sym && (!diag_sym || (outer_idx > in_orig));
            LIBAOINT_GPU_UNROLL
            for (int r = 0; r < MaxR; ++r) {
                const int ao = ty + r * Nty;
                if (ao >= dim_out) break;
                const int a_o = ao / dim_o2;
                const int b_o = ao % dim_o2;
                const double val = acc[r * MaxC + c];
                if (outer_is_bra) {
                    scatter_4c_cand_elem_d0_sym_device(
                        oc, ic, a_o, b_o, a_i, b_i, val, mirror, n2, n3, n4, d_out);
                } else {
                    scatter_4c_cand_elem_d0_sym_device(
                        ic, oc, a_i, b_i, a_o, b_o, val, mirror, n2, n3, n4, d_out);
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void launch_eri4c_d0_hermite_mid_cached(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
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
    auto launch_mid = [&](auto ctag, auto lmax_tag, auto nty_tag, auto ntx_tag, auto mr_tag, auto mc_tag) {
        constexpr bool kPure = decltype(ctag)::value;
        constexpr int kMaxLT = decltype(lmax_tag)::value;
        constexpr int kNty = decltype(nty_tag)::value;
        constexpr int kNtx = decltype(ntx_tag)::value;
        constexpr int kMR = decltype(mr_tag)::value;
        constexpr int kMC = decltype(mc_tag)::value;
        constexpr int kWCap =
            (kMaxLT <= 6) ? 1120
                          : ((kMaxLT == 7) ? 1320
                                           : ((kMaxLT == 8) ? 1760 : 2800));
        const int tile_in = std::clamp(
            std::min(
                kWCap / std::max(1, w_per_q),
                (kNtx * kMC) / std::max(1, ib_info.dim_pair)),
            1, 32);
        const unsigned int gx = static_cast<unsigned int>(ob.count);
        const unsigned int gy = std::min<unsigned int>(
            65535u,
            static_cast<unsigned int>((ib_info.count + tile_in - 1) / tile_in));
        eri4c_block_d0_hermite_mid_cached_kernel<
            kPure, kMaxLT, kNty, kNtx, kMR, kMC><<<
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
    auto pick_mid_shape = [&](auto ctag, auto lmax_tag) {
        constexpr int kML = decltype(lmax_tag)::value;
        if (ob.dim_pair <= 16) {
            launch_mid(
                ctag, lmax_tag,
                std::integral_constant<int, 4>{},
                std::integral_constant<int, 32>{},
                std::integral_constant<int, 4>{},
                std::integral_constant<int, 3>{});
        } else if (ob.dim_pair <= 32) {
            launch_mid(
                ctag, lmax_tag,
                std::integral_constant<int, 8>{},
                std::integral_constant<int, 16>{},
                std::integral_constant<int, 4>{},
                std::integral_constant<int, 4>{});
        } else {
            constexpr int kMC8 = (kML >= 9) ? 7 : 5;
            launch_mid(
                ctag, lmax_tag,
                std::integral_constant<int, 16>{},
                std::integral_constant<int, 8>{},
                std::integral_constant<int, 4>{},
                std::integral_constant<int, kMC8>{});
        }
    };
    if (L_tot <= 6) {
        if (pure_unit_coul) {
            pick_mid_shape(std::true_type{}, std::integral_constant<int, 6>{});
        } else {
            pick_mid_shape(std::false_type{}, std::integral_constant<int, 6>{});
        }
    } else if (L_tot == 7) {
        pick_mid_shape(std::false_type{}, std::integral_constant<int, 7>{});
    } else if (L_tot == 8) {
        pick_mid_shape(std::false_type{}, std::integral_constant<int, 8>{});
    } else {
        pick_mid_shape(std::false_type{}, std::integral_constant<int, 9>{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_d0_hermite_large_quartet(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& ob,
    const PairBucketInfo4c& ib_info,
    const Eri4cPairCandD0* d_oc,
    const Eri4cPairCandD0* d_ic,
    bool outer_is_bra,
    bool braket_sym,
    bool diag_sym,
    int w_per_q)
{
    const auto& o_cache = outer_is_bra ? *ctx.bra_cache : *ctx.ket_cache;
    const auto& i_cache = outer_is_bra ? *ctx.ket_cache : *ctx.bra_cache;
    const bool o_has_e = outer_is_bra ? ctx.have_bra_e : ctx.have_ket_e;
    const bool i_has_e = outer_is_bra ? ctx.have_ket_e : ctx.have_bra_e;
    const std::int64_t* o_e_off = o_has_e ? o_cache.d_pair_e_offsets.data() : nullptr;
    const double* o_e_val = o_has_e ? o_cache.d_e_tilde.data() : nullptr;
    const std::int64_t* i_e_off = i_has_e ? i_cache.d_pair_e_offsets.data() : nullptr;
    const double* i_e_val = i_has_e ? i_cache.d_e_tilde.data() : nullptr;

    auto launch_large = [&](auto nty_tag, auto ntx_tag, auto mr_tag, auto mc_tag) {
        constexpr int kNty = decltype(nty_tag)::value;
        constexpr int kNtx = decltype(ntx_tag)::value;
        constexpr int kMR = decltype(mr_tag)::value;
        constexpr int kMC = decltype(mc_tag)::value;
        const int tile_in = std::clamp(
            std::min(
                kEri4cMaxEPairDoubles / std::max(1, w_per_q),
                (kNtx * kMC) / std::max(1, ib_info.dim_pair)),
            1, 32);
        const unsigned int gx = static_cast<unsigned int>(ob.count);
        const unsigned int gy = std::min<unsigned int>(
            65535u,
            static_cast<unsigned int>((ib_info.count + tile_in - 1) / tile_in));
        eri4c_block_d0_hermite_large_quartet_kernel<kNty, kNtx, kMR, kMC><<<
            dim3(gx, gy), kEri4cHermiteThreads, 0, ctx.stream>>>(
            d_oc, ob.count, d_ic, ib_info.count, tile_in,
            outer_is_bra, braket_sym, diag_sym,
            ob.l1, ob.m1, ob.l2, ob.m2,
            ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            o_cache.d_shell_pairs.data(),
            o_cache.d_prim_pairs.data(),
            o_e_off, o_e_val,
            i_cache.d_shell_pairs.data(),
            i_cache.d_prim_pairs.data(),
            i_e_off, i_e_val,
            ctx.rsh, ctx.prescale, ctx.tables,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    };
    if (ob.dim_pair <= 16) {
        launch_large(
            std::integral_constant<int, 4>{},
            std::integral_constant<int, 32>{},
            std::integral_constant<int, 4>{},
            std::integral_constant<int, 6>{});
    } else if (ob.dim_pair <= 32) {
        launch_large(
            std::integral_constant<int, 8>{},
            std::integral_constant<int, 16>{},
            std::integral_constant<int, 4>{},
            std::integral_constant<int, 7>{});
    } else if (ob.dim_pair <= 48) {
        launch_large(
            std::integral_constant<int, 16>{},
            std::integral_constant<int, 8>{},
            std::integral_constant<int, 3>{},
            std::integral_constant<int, 9>{});
    } else {
        launch_large(
            std::integral_constant<int, 16>{},
            std::integral_constant<int, 8>{},
            std::integral_constant<int, 4>{},
            std::integral_constant<int, 7>{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
