// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) low-L / streaming MD & Rys kernels
// (`ssss`, `low_l_md`, `hermite_ss_stream`, `low_l_2d`) and host launchers.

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

template <bool IsPureUnitCoulomb>
__global__ __launch_bounds__(128, 6) void eri4c_block_d0_ssss_2d_kernel(
    const Eri4cPairCandD0* __restrict__ bra_cands,
    int num_bra,
    const Eri4cPairCandD0* __restrict__ ket_cands,
    int num_ket,
    bool braket_sym,
    bool diag_sym,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuMdPrimPair* __restrict__ bra_prim_pairs,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuMdPrimPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    const double* __restrict__ boys_grid_cheb,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    const int ket_tile_min = static_cast<int>(blockIdx.x * blockDim.x);
    const int ket_idx = ket_tile_min + static_cast<int>(threadIdx.x);
    if (ket_idx >= num_ket) return;

    const Eri4cPairCandD0 kc = ket_cands[ket_idx];
    const GpuShellPairEntry kp_entry = ket_pairs[kc.pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuMdPrimPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int bra_base = static_cast<int>(blockIdx.y * blockDim.y);
         bra_base < num_bra;
         bra_base += step_y) {
        if (diag_sym && (bra_base + static_cast<int>(blockDim.y) - 1 < ket_tile_min)) {
            continue;
        }
        const int bra_idx = bra_base + static_cast<int>(threadIdx.y);
        if (bra_idx >= num_bra) continue;
        if (diag_sym && bra_idx < ket_idx) continue;

        const Eri4cPairCandD0 bc = bra_cands[bra_idx];
        if (!pass_d0_pair_screen_device(scr_mode, bc.scr_val, kc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuShellPairEntry bp_entry = bra_pairs[bc.pair_idx];
        if (bp_entry.nprim_pairs <= 0) continue;
        const GpuMdPrimPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;

        double sum = 0.0;
        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuMdPrimPair bp = bra_pp[ib];
            const double bp_pref = kGpuTwoPi52 * bp.pref;
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuMdPrimPair kp = ket_pp[ik];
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

        const bool mirror = braket_sym && (!diag_sym || (bra_idx > ket_idx));
        scatter_4c_cand_elem_d0_sym_device(
            bc, kc, 0, 0, 0, 0, prescale * sum, mirror, n2, n3, n4, d_out);
    }
}

// ---------------------------------------------------------------------------
// Regime 4C-1-MD: 3-Warp/Quartet-Tile Dual Top-Order Separated Low-L 2-Stage MD 2D Kernel
// (`1 <= L_in <= L_out <= 3, L_out + L_in <= 4`: `(1,1), (2,1), (3,1), (2,2)`,
//  consuming cached `d_e_tilde` for both bra and ket with `0 B` local stack spills!).
//   - `blockDim = 96` (`32` quartets x `3` `ai`-splitting sub-warps, `4` blocks/SM = `384` threads/SM!)
//   - `0 B` shared `W` (`w_low` and `w_top_acc` live in compile-time-indexed registers!)
//   - `2` parallel `R` slots (`64` parallel static-Chebyshev `R` evaluations/block when `K > 1`!)
// ---------------------------------------------------------------------------
template <int L_out, int L_in, int MaxDimOut, int MaxDimIn, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(96, (MaxDimOut * MaxDimIn <= 54) ? 4 : 3)
void eri4c_block_d0_low_l_md_2d_kernel(
    const Eri4cPairCandD0* __restrict__ outer_cands,
    int num_outer,
    const Eri4cPairCandD0* __restrict__ inner_cands,
    int num_inner,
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
    constexpr int kLtot = L_out + L_in;
    constexpr int kNHOut = gpu_num_hermite(L_out);
    constexpr int kNLowOut = gpu_num_hermite(L_out - 1);
    constexpr int kNTopOut = gpu_ncart(L_out);
    constexpr int kNHIn = gpu_num_hermite(L_in);
    constexpr int kNLowIn = gpu_num_hermite(L_in - 1);
    constexpr int kNHTot = gpu_num_hermite(kLtot);
    constexpr int kMaxELowOut = kNLowOut * MaxDimOut;
    constexpr int kMaxELowIn = kNLowIn * MaxDimIn;
    constexpr int kAiPerSub = (MaxDimIn + 2) / 3;
    static_assert(2 * kNHTot >= 3 * kAiPerSub * kNTopOut, "s_R_sh stages w_top_acc");

    __shared__ double s_R_sh[2][kNHTot][33];
    __shared__ double s_E_out_low[8][kMaxELowOut];
    __shared__ double s_E_in_low[2][4][kMaxELowIn];
    __shared__ GpuMdPrimPair s_op[8];
    __shared__ GpuMdPrimPair s_ip[2][4];
    __shared__ int s_o_nprim[8];
    __shared__ int s_o_pp_off[8];
    __shared__ std::int64_t s_o_ebase[8];
    __shared__ double s_o_scr[8];
    __shared__ int s_i_nprim[4];
    __shared__ int s_i_pp_off[4];
    __shared__ std::int64_t s_i_ebase[4];
    __shared__ double s_i_scr[4];
    __shared__ double s_p_sign[kNLowOut];
    __shared__ std::uint8_t s_h_pq[kNHOut][kNHIn];
    __shared__ int s_max_ko;

    const int tid = static_cast<int>(threadIdx.x);  // 0..95
    const int sub = tid >> 5;                       // 0..2 (ai sub-warp)
    const int q_id = tid & 31;                      // 0..31 (quartet id)
    const int out_i = q_id >> 2;                    // 0..7
    const int in_i = q_id & 3;                      // 0..3

    const GpuPairTopCsr& g_top_out =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(lo1, mo1, lo2, mo2)];
    const GpuPairTopCsr& g_top_in =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(li1, mi1, li2, mi2)];
    const std::uint8_t* tuv_tab = tables.hermite_tuv165;

    for (int idx = tid; idx < kNHOut * kNHIn; idx += 96) {
        const int p = idx / kNHIn;
        const int q = idx % kNHIn;
        const int tp = static_cast<int>(tuv_tab[3 * p + 0]);
        const int up = static_cast<int>(tuv_tab[3 * p + 1]);
        const int vp = static_cast<int>(tuv_tab[3 * p + 2]);
        if (q == 0 && p < kNLowOut) {
            s_p_sign[p] = (((tp + up + vp) & 1) != 0) ? -prescale : prescale;
        }
        const int tq = static_cast<int>(tuv_tab[3 * q + 0]);
        const int uq = static_cast<int>(tuv_tab[3 * q + 1]);
        const int vq = static_cast<int>(tuv_tab[3 * q + 2]);
        s_h_pq[p][q] = static_cast<std::uint8_t>(
            gpu_hermite_index(tp + tq, up + uq, vp + vq));
    }

    const int out_idx = static_cast<int>(blockIdx.x) * 8 + out_i;
    const bool valid_out = (out_idx < num_outer);
    Eri4cPairCandD0 oc{};
    if (valid_out) oc = outer_cands[out_idx];

    if (tid < 8) {
        const int oi = static_cast<int>(blockIdx.x) * 8 + tid;
        if (oi < num_outer) {
            const Eri4cPairCandD0 c = outer_cands[oi];
            const GpuShellPairEntry pe = outer_pairs[c.pair_idx];
            s_o_nprim[tid] = pe.nprim_pairs;
            s_o_pp_off[tid] = pe.prim_pair_offset;
            s_o_ebase[tid] = outer_e_offsets[c.pair_idx];
            s_o_scr[tid] = c.scr_val;
        } else {
            s_o_nprim[tid] = 0;
            s_o_pp_off[tid] = 0;
            s_o_ebase[tid] = -1;
            s_o_scr[tid] = 0.0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mko = 0;
        for (int o = 0; o < 8; ++o) {
            if (s_o_nprim[o] > mko) mko = s_o_nprim[o];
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
    const int e_out_full_sz = kNHOut * dim_out;
    const int e_out_low_sz = kNLowOut * dim_out;
    const int e_in_full_sz = kNHIn * dim_in;
    const int e_in_low_sz = kNLowIn * dim_in;
    const double out_top_sign = ((L_out & 1) != 0) ? -prescale : prescale;
    const int o_lane = sub * 4 + in_i;  // 0..11 per out_i
    const int step_y = static_cast<int>(gridDim.y) * 4;
    const int out_tile_end = static_cast<int>(blockIdx.x) * 8 + 8;
    const int eff_num_inner =
        diag_sym ? ((out_tile_end < num_inner) ? out_tile_end : num_inner) : num_inner;

    for (int in_base = static_cast<int>(blockIdx.y) * 4;
         in_base < eff_num_inner;
         in_base += step_y) {
        if (tid < 4) {
            const int ii_cand = in_base + tid;
            if (ii_cand < eff_num_inner) {
                const Eri4cPairCandD0 c = inner_cands[ii_cand];
                const GpuShellPairEntry pe = inner_pairs[c.pair_idx];
                s_i_nprim[tid] = pe.nprim_pairs;
                s_i_pp_off[tid] = pe.prim_pair_offset;
                s_i_ebase[tid] = inner_e_offsets[c.pair_idx];
                s_i_scr[tid] = c.scr_val;
            } else {
                s_i_nprim[tid] = 0;
                s_i_pp_off[tid] = 0;
                s_i_ebase[tid] = -1;
                s_i_scr[tid] = 0.0;
            }
        }
        __syncthreads();

        const int in_idx = in_base + in_i;
        const bool valid_in = (in_idx < eff_num_inner);
        const bool active_q =
            valid_out && valid_in &&
            (!diag_sym || (out_idx >= in_idx)) &&
            (s_o_nprim[out_i] > 0) && (s_i_nprim[in_i] > 0) &&
            pass_d0_pair_screen_device(
                scr_mode, s_o_scr[out_i], s_i_scr[in_i], abs_ps, scr_thresh);

        int max_ki = 0;
        for (int k = 0; k < 4; ++k) {
            if (s_i_nprim[k] > max_ki) max_ki = s_i_nprim[k];
        }
        if (max_ki <= 0) {
            __syncthreads();
            continue;
        }

        double acc[MaxDimOut][kAiPerSub];
        double w_top_acc[kAiPerSub][kNTopOut];
        LIBAOINT_GPU_UNROLL
        for (int ao = 0; ao < MaxDimOut; ++ao) {
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kAiPerSub; ++c) acc[ao][c] = 0.0;
        }
        LIBAOINT_GPU_UNROLL
        for (int c = 0; c < kAiPerSub; ++c) {
            LIBAOINT_GPU_UNROLL
            for (int pt = 0; pt < kNTopOut; ++pt) w_top_acc[c][pt] = 0.0;
        }

        for (int io = 0; io < max_ko; ++io) {
            if (io < s_o_nprim[out_i]) {
                if (o_lane == 0) {
                    s_op[out_i] = outer_prim_pairs[s_o_pp_off[out_i] + io];
                }
                const double* g_eo =
                    outer_e_tilde + s_o_ebase[out_i] +
                    static_cast<std::int64_t>(io) * e_out_full_sz;
                for (int idx = o_lane; idx < e_out_low_sz; idx += 12) {
                    const int p = idx / dim_out;
                    s_E_out_low[out_i][idx] = s_p_sign[p] * gpu_ldg(g_eo + idx);
                }
            }
            __syncthreads();

            const bool q_has_io = active_q && (io < s_o_nprim[out_i]);
            const GpuMdPrimPair op = s_op[out_i];
            const double sigma_out = op.pref * gpu_int_pow_small(op.half_inv, L_out);
            const int ki_n = s_i_nprim[in_i];

            double w_low[kAiPerSub][kNLowOut];
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kAiPerSub; ++c) {
                LIBAOINT_GPU_UNROLL
                for (int p = 0; p < kNLowOut; ++p) w_low[c][p] = 0.0;
            }

            for (int ii_base = 0; ii_base < max_ki; ii_base += 2) {
                if (sub < 2) {
                    const int ii = ii_base + sub;
                    if (ii < ki_n) {
                        if (out_i == 0) {
                            s_ip[sub][in_i] = inner_prim_pairs[s_i_pp_off[in_i] + ii];
                        }
                        const double* g_ei =
                            inner_e_tilde + s_i_ebase[in_i] +
                            static_cast<std::int64_t>(ii) * e_in_full_sz;
                        for (int idx = out_i; idx < e_in_low_sz; idx += 8) {
                            s_E_in_low[sub][in_i][idx] = gpu_ldg(g_ei + idx);
                        }
                    }
                }
                __syncthreads();

                if (sub < 2) {
                    const int ii = ii_base + sub;
                    if (q_has_io && ii < ki_n) {
                        const GpuMdPrimPair ip = s_ip[sub][in_i];
                        const double qp[3] = {
                            ip.center[0] - op.center[0],
                            ip.center[1] - op.center[1],
                            ip.center[2] - op.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (op.zeta * ip.zeta) * inv_s;
                        const double base_pref = kGpuTwoPi52 * rsqrt_s;
                        eval_rsh_hermite_r_static_strided_device<kLtot, IsPureUnitCoulomb, 33>(
                            rho, qp, base_pref, rsh, tables.boys_grid_cheb, &s_R_sh[sub][0][q_id]);
                    }
                }
                __syncthreads();

                if (q_has_io) {
                    LIBAOINT_GPU_UNROLL
                    for (int slot = 0; slot < 2; ++slot) {
                        const int ii = ii_base + slot;
                        if (ii < ki_n) {
                            const GpuMdPrimPair ip = s_ip[slot][in_i];
                            const double sigma_in =
                                ip.pref * gpu_int_pow_small(ip.half_inv, L_in);
                            LIBAOINT_GPU_UNROLL
                            for (int c = 0; c < kAiPerSub; ++c) {
                                const int ai = sub + c * 3;
                                if (ai < dim_in) {
                                    const int p_in_beg = static_cast<int>(g_top_in.row_ptr[ai]);
                                    const int p_in_end = static_cast<int>(g_top_in.row_ptr[ai + 1]);

                                    LIBAOINT_GPU_UNROLL
                                    for (int p = 0; p < kNLowOut; ++p) {
                                        double wv = 0.0;
                                        LIBAOINT_GPU_UNROLL
                                        for (int q = 0; q < kNLowIn; ++q) {
                                            wv = std::fma(
                                                s_R_sh[slot][s_h_pq[p][q]][q_id],
                                                s_E_in_low[slot][in_i][q * dim_in + ai],
                                                wv);
                                        }
                                        double wv_top_q = 0.0;
                                        for (int nz = p_in_beg; nz < p_in_end; ++nz) {
                                            const int q =
                                                kNLowIn + static_cast<int>(g_top_in.q_top[nz]);
                                            wv_top_q = std::fma(
                                                s_R_sh[slot][s_h_pq[p][q]][q_id],
                                                gpu_ldg(&g_top_in.val[nz]),
                                                wv_top_q);
                                        }
                                        w_low[c][p] += std::fma(sigma_in, wv_top_q, wv);
                                    }

                                    LIBAOINT_GPU_UNROLL
                                    for (int pt = 0; pt < kNTopOut; ++pt) {
                                        const int p = kNLowOut + pt;
                                        double wv = 0.0;
                                        LIBAOINT_GPU_UNROLL
                                        for (int q = 0; q < kNLowIn; ++q) {
                                            wv = std::fma(
                                                s_R_sh[slot][s_h_pq[p][q]][q_id],
                                                s_E_in_low[slot][in_i][q * dim_in + ai],
                                                wv);
                                        }
                                        double wv_top_q = 0.0;
                                        for (int nz = p_in_beg; nz < p_in_end; ++nz) {
                                            const int q =
                                                kNLowIn + static_cast<int>(g_top_in.q_top[nz]);
                                            wv_top_q = std::fma(
                                                s_R_sh[slot][s_h_pq[p][q]][q_id],
                                                gpu_ldg(&g_top_in.val[nz]),
                                                wv_top_q);
                                        }
                                        wv = std::fma(sigma_in, wv_top_q, wv);
                                        w_top_acc[c][pt] =
                                            std::fma(sigma_out, wv, w_top_acc[c][pt]);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            if (q_has_io) {
                LIBAOINT_GPU_UNROLL
                for (int ao = 0; ao < MaxDimOut; ++ao) {
                    if (ao < dim_out) {
                        LIBAOINT_GPU_UNROLL
                        for (int p = 0; p < kNLowOut; ++p) {
                            const double eo = s_E_out_low[out_i][p * dim_out + ao];
                            LIBAOINT_GPU_UNROLL
                            for (int c = 0; c < kAiPerSub; ++c) {
                                acc[ao][c] = std::fma(eo, w_low[c][p], acc[ao][c]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_q) {
            double* s_wt_stage = &s_R_sh[0][0][0];
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kAiPerSub; ++c) {
                LIBAOINT_GPU_UNROLL
                for (int pt = 0; pt < kNTopOut; ++pt) {
                    const int row = (sub * kAiPerSub + c) * kNTopOut + pt;
                    s_wt_stage[row * 33 + q_id] = w_top_acc[c][pt];
                }
            }

            const Eri4cPairCandD0 ic = inner_cands[in_idx];
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kAiPerSub; ++c) {
                const int ai = sub + c * 3;
                if (ai < dim_in) {
                    const int a_i = ai / dim_i2;
                    const int b_i = ai % dim_i2;
                    const int base_row = (sub * kAiPerSub + c) * kNTopOut;
                    LIBAOINT_GPU_UNROLL
                    for (int ao = 0; ao < MaxDimOut; ++ao) {
                        if (ao < dim_out) {
                            double val = acc[ao][c];
                            const int p_out_beg = static_cast<int>(g_top_out.row_ptr[ao]);
                            const int p_out_end = static_cast<int>(g_top_out.row_ptr[ao + 1]);
                            for (int nz = p_out_beg; nz < p_out_end; ++nz) {
                                const int pt = static_cast<int>(g_top_out.q_top[nz]);
                                val = std::fma(
                                    out_top_sign * gpu_ldg(&g_top_out.val[nz]),
                                    s_wt_stage[(base_row + pt) * 33 + q_id],
                                    val);
                            }
                            const int a_o = ao / dim_o2;
                            const int b_o = ao % dim_o2;
                            const bool mirror =
                                braket_sym && (!diag_sym || (out_idx > in_idx));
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
        }
        __syncthreads();
    }
}


// ---------------------------------------------------------------------------
// Regime 4C-2A-Stream: Streaming-`E_H` High-Occupancy Asymmetric `(H | s s)` MD Kernel
// (`1 <= L_H <= 8, dim_H <= 64`, consuming cached `heavy_e_tilde` via `gpu_ldg`):
//   - Eliminates `s_E_H[4116]` (32.9 KB) from shared memory!
//   - `s_R_work[kNHerm][33]` <= 22.2 KB for `L_H <= 6` (`(ff|ss)`) -> **4 blocks/SM**!
//   - Up to 32 threads evaluate static-unrolled `R` simultaneously with 0 barriers!
// ---------------------------------------------------------------------------
template <int L_H, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(128, (L_H <= 4) ? 4 : ((L_H <= 6) ? 3 : 2))
void eri4c_block_d0_hermite_ss_stream_kernel(
    const Eri4cPairCandD0* __restrict__ heavy_cands,
    int num_heavy,
    const Eri4cPairCandD0* __restrict__ light_cands,
    int num_light,
    bool heavy_is_bra,
    bool braket_sym,
    int lh1,
    GpuAxisMode mh1,
    int lh2,
    GpuAxisMode mh2,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellPairEntry* __restrict__ heavy_pairs,
    const GpuMdPrimPair* __restrict__ heavy_prim_pairs,
    const std::int64_t* __restrict__ heavy_e_offsets,
    const double* __restrict__ heavy_e_tilde,
    const GpuShellPairEntry* __restrict__ light_pairs,
    const GpuMdPrimPair* __restrict__ light_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    constexpr int kNHerm = gpu_num_hermite(L_H);
    constexpr int kNLow = gpu_num_hermite(L_H - 1);
    constexpr int kNTop = gpu_ncart(L_H);
    constexpr int kTileLight = (L_H >= 7) ? 16 : 32;
    constexpr int kRStride = kTileLight + 1;
    constexpr int kNtx = 16;
    constexpr int kNty = 8;
    constexpr int kMaxRows = kTileLight / kNty;
    constexpr int kCols = 4;  // 16 * 4 = 64 >= dim_h

    __shared__ double s_R_work[kNHerm][kRStride];
    __shared__ double s_R_top[kNTop][kRStride];
    __shared__ GpuMedPairTopCsr s_top_H;
    __shared__ std::uint8_t s_active_list[32];
    __shared__ int s_n_active;

    const int heavy_idx = static_cast<int>(blockIdx.x);
    if (heavy_idx >= num_heavy) return;

    const Eri4cPairCandD0 hc = heavy_cands[heavy_idx];
    const GpuShellPairEntry hp_entry = heavy_pairs[hc.pair_idx];
    if (hp_entry.nprim_pairs <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    load_pair_top_csr_block_device(
        tables, lh1, mh1, lh2, mh2, 1.0, tid, 128, s_top_H);
    __syncthreads();

    const std::int64_t pair_e_base = heavy_e_offsets[hc.pair_idx];
    const GpuMdPrimPair* h_pp = heavy_prim_pairs + hp_entry.prim_pair_offset;
    const int dim_h2 = gpu_axis_output_dim(lh2, mh2);
    const int dim_h = gpu_axis_output_dim(lh1, mh1) * dim_h2;
    const int e_H_sz = kNHerm * dim_h;
    const int step_y = static_cast<int>(gridDim.y) * kTileLight;

    for (int l_tile_base = static_cast<int>(blockIdx.y) * kTileLight;
         l_tile_base < num_light;
         l_tile_base += step_y) {
        const int l_count =
            (l_tile_base + kTileLight <= num_light) ? kTileLight : (num_light - l_tile_base);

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

        for (int ih = 0; ih < hp_entry.nprim_pairs; ++ih) {
            const GpuMdPrimPair hp = h_pp[ih];
            const double top_scale = hp.pref * gpu_int_pow_small(hp.half_inv, L_H);
            const double* g_e_H =
                heavy_e_tilde + pair_e_base + static_cast<std::int64_t>(ih) * e_H_sz;

            int act_off = 0;
            while (act_off < n_active) {
                const int rem = n_active - act_off;
                int max_kl = 1;
                for (int w = 0; w < rem; ++w) {
                    const int np_l =
                        light_pairs[light_cands[l_tile_base + static_cast<int>(s_active_list[act_off + w])].pair_idx]
                            .nprim_pairs;
                    if (np_l > max_kl) max_kl = np_l;
                }

                int n_wave = 1;
                int col_stride = 1;
                if (max_kl == 1) {
                    n_wave = rem;
                    if (tid < n_wave) {
                        const int ll_idx = static_cast<int>(s_active_list[act_off + tid]);
                        const GpuShellPairEntry lp_entry =
                            light_pairs[light_cands[l_tile_base + ll_idx].pair_idx];
                        const GpuMdPrimPair lp_prim = light_prim_pairs[lp_entry.prim_pair_offset];
                        const double pq[3] = {
                            hp.center[0] - lp_prim.center[0],
                            hp.center[1] - lp_prim.center[1],
                            hp.center[2] - lp_prim.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(hp.zeta + lp_prim.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (hp.zeta * lp_prim.zeta) * inv_s;
                        const double base_pref = (kGpuTwoPi52 * lp_prim.pref) * rsqrt_s;
                        eval_rsh_hermite_r_static_strided_device<L_H, IsPureUnitCoulomb, kRStride>(
                            rho, pq, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][tid]);
                    }
                    __syncthreads();
                } else if (max_kl <= (kTileLight / 2)) {
                    const int workers = max_kl;
                    n_wave = kTileLight / workers;
                    if (rem < n_wave) n_wave = rem;
                    col_stride = workers;
                    const int total_slots = n_wave * workers;
                    if (tid < total_slots) {
                        const int w = tid / workers;
                        const int il = tid % workers;
                        const int ll_idx = static_cast<int>(s_active_list[act_off + w]);
                        const GpuShellPairEntry lp_entry =
                            light_pairs[light_cands[l_tile_base + ll_idx].pair_idx];
                        if (il < lp_entry.nprim_pairs) {
                            const GpuMdPrimPair lp_prim =
                                light_prim_pairs[lp_entry.prim_pair_offset + il];
                            const double pq[3] = {
                                hp.center[0] - lp_prim.center[0],
                                hp.center[1] - lp_prim.center[1],
                                hp.center[2] - lp_prim.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(hp.zeta + lp_prim.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (hp.zeta * lp_prim.zeta) * inv_s;
                            const double base_pref = (kGpuTwoPi52 * lp_prim.pref) * rsqrt_s;
                            eval_rsh_hermite_r_static_strided_device<L_H, IsPureUnitCoulomb, kRStride>(
                                rho, pq, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][tid]);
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
                    n_wave = (kTileLight == 32 && rem >= 2) ? 2 : 1;
                    constexpr int kWorkers = 15;
                    for (int idx = tid; idx < n_wave * kNHerm; idx += 128) {
                        s_R_work[idx % kNHerm][idx / kNHerm] = 0.0;
                    }
                    __syncthreads();
                    for (int il_base = 0; il_base < max_kl; il_base += kWorkers) {
                        const int total_slots = n_wave * kWorkers;
                        if (tid < total_slots) {
                            const int w = tid / kWorkers;
                            const int il = il_base + (tid % kWorkers);
                            const int col = n_wave + tid;
                            const int ll_idx = static_cast<int>(s_active_list[act_off + w]);
                            const GpuShellPairEntry lp_entry =
                                light_pairs[light_cands[l_tile_base + ll_idx].pair_idx];
                            if (il < lp_entry.nprim_pairs) {
                                const GpuMdPrimPair lp_prim =
                                    light_prim_pairs[lp_entry.prim_pair_offset + il];
                                const double pq[3] = {
                                    hp.center[0] - lp_prim.center[0],
                                    hp.center[1] - lp_prim.center[1],
                                    hp.center[2] - lp_prim.center[2],
                                };
                                const double rsqrt_s = gpu_rsqrt(hp.zeta + lp_prim.zeta);
                                const double inv_s = rsqrt_s * rsqrt_s;
                                const double rho = (hp.zeta * lp_prim.zeta) * inv_s;
                                const double base_pref = (kGpuTwoPi52 * lp_prim.pref) * rsqrt_s;
                                eval_rsh_hermite_r_static_strided_device<L_H, IsPureUnitCoulomb, kRStride>(
                                    rho, pq, base_pref, rsh, tables.boys_grid_cheb, &s_R_work[0][col]);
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
                    const double* e_row = g_e_H + q * dim_h;
                    double ev[kCols];
                    LIBAOINT_GPU_UNROLL
                    for (int c = 0; c < kCols; ++c) {
                        const int col_c = tx + c * kNtx;
                        ev[c] = (col_c < dim_h) ? gpu_ldg(e_row + col_c) : 0.0;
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

        // Apply constant sparse top-order `C_top` ONCE after all `ih` primitives!
        LIBAOINT_GPU_UNROLL
        for (int c = 0; c < kCols; ++c) {
            const int ab_h = tx + c * kNtx;
            if (ab_h < dim_h) {
                const int p_beg = s_top_H.row_ptr[ab_h];
                const int p_end = s_top_H.row_ptr[ab_h + 1];
                for (int p = p_beg; p < p_end; ++p) {
                    const int qt = static_cast<int>(s_top_H.q_top[p]);
                    const double cv = s_top_H.val[p];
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

        LIBAOINT_GPU_UNROLL
        for (int r = 0; r < kMaxRows; ++r) {
            const int act_i = ty + r * kNty;
            if (act_i >= n_active) break;
            const int ll_idx = static_cast<int>(s_active_list[act_i]);
            const Eri4cPairCandD0 lc_cand = light_cands[l_tile_base + ll_idx];
            LIBAOINT_GPU_UNROLL
            for (int c = 0; c < kCols; ++c) {
                const int ab_h = tx + c * kNtx;
                if (ab_h >= dim_h) break;
                const int a_h = ab_h / dim_h2;
                const int b_h = ab_h % dim_h2;
                const double val = prescale * acc[r][c];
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


// Regime 4C-1: Low-L 2D register kernel (`1 <= L_tot <= 4`):
//   - `<9, 4, 2>` for `L_tot <= 2` (`(pp|ss)`, `(ps|ps)`, compact stack -> high occupancy!)
//   - `<81, 16, 3>` for `3 <= L_tot <= 4` (`(pp|pp)`, `(dd|ss)`, `(ds|ds)`)
template <int MaxNCart4, int MaxProdL1, int MaxRoots>
__global__ __launch_bounds__(128) void eri4c_block_d0_low_l_2d_kernel(
    const Eri4cPairCandD0* __restrict__ bra_cands,
    int num_bra,
    const Eri4cPairCandD0* __restrict__ ket_cands,
    int num_ket,
    bool braket_sym,
    bool diag_sym,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    const int ket_tile_min = static_cast<int>(blockIdx.x * blockDim.x);
    const int ket_idx = ket_tile_min + static_cast<int>(threadIdx.x);
    if (ket_idx >= num_ket) return;

    const Eri4cPairCandD0 kc = ket_cands[ket_idx];
    const GpuShellPairEntry kp_entry = ket_pairs[kc.pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuShellData sk = ket_shells[kp_entry.i];
    const GpuShellData sl = ket_shells[kp_entry.j];
    const int lc = sk.l;
    const int ld = sl.l;
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int bra_base = static_cast<int>(blockIdx.y * blockDim.y);
         bra_base < num_bra;
         bra_base += step_y) {
        if (diag_sym && (bra_base + static_cast<int>(blockDim.y) - 1 < ket_tile_min)) {
            continue;
        }
        const int bra_idx = bra_base + static_cast<int>(threadIdx.y);
        if (bra_idx >= num_bra) continue;
        if (diag_sym && bra_idx < ket_idx) continue;

        const Eri4cPairCandD0 bc = bra_cands[bra_idx];
        if (!pass_d0_pair_screen_device(scr_mode, bc.scr_val, kc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuShellPairEntry bp_entry = bra_pairs[bc.pair_idx];
        if (bp_entry.nprim_pairs <= 0) continue;
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const int la = si.l;
        const int lb = sj.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int ncart4 = na * nb * nc * nd;
        const int nroots = (la + lb + lc + ld) / 2 + 1;

        double cart_buf[MaxNCart4];
        double xform_buf[MaxNCart4];
        double vrr_buf[3 * MaxProdL1];
        double t2_arr[2 * MaxRoots];
        double prefW_arr[2 * MaxRoots];
        for (int idx = 0; idx < ncart4; ++idx) cart_buf[idx] = 0.0;

        const int s_b = la + 1;
        const int s_c = (lb + 1) * s_b;
        const int s_d = (lc + 1) * s_c;
        const int prod_l1 = (ld + 1) * s_d;
        double* Ix = vrr_buf;
        double* Iy = vrr_buf + prod_l1;
        double* Iz = vrr_buf + 2 * prod_l1;

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref =
                    kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                const int total_roots = fill_rys_rsh_roots_device(
                    nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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

                for (int r = 0; r < total_roots; ++r) {
                    const double tr = t2_arr[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    build_rys_vrr_1d_device(
                        la, lb, lc, ld, 1.0,
                        std::fma(cx[0], tr, kp.minus_first[0]),
                        std::fma(cx[0], tr, kp.minus_second[0]),
                        std::fma(-cpx[0], tr, bp.minus_first[0]),
                        std::fma(-cpx[0], tr, bp.minus_second[0]),
                        b10, b00, bp01, Ix);
                    build_rys_vrr_1d_device(
                        la, lb, lc, ld, prefW_arr[r],
                        std::fma(cx[1], tr, kp.minus_first[1]),
                        std::fma(cx[1], tr, kp.minus_second[1]),
                        std::fma(-cpx[1], tr, bp.minus_first[1]),
                        std::fma(-cpx[1], tr, bp.minus_second[1]),
                        b10, b00, bp01, Iy);
                    build_rys_vrr_1d_device(
                        la, lb, lc, ld, 1.0,
                        std::fma(cx[2], tr, kp.minus_first[2]),
                        std::fma(cx[2], tr, kp.minus_second[2]),
                        std::fma(-cpx[2], tr, bp.minus_first[2]),
                        std::fma(-cpx[2], tr, bp.minus_second[2]),
                        b10, b00, bp01, Iz);

                    int out_idx = 0;
                    for (int ia = 0; ia < na; ++ia) {
                        const GpuCcaComp ca = gpu_cca_component(la, ia);
                        for (int ib_c = 0; ib_c < nb; ++ib_c) {
                            const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                            const int bx = cb.lx * s_b + ca.lx;
                            const int by = cb.ly * s_b + ca.ly;
                            const int bz = cb.lz * s_b + ca.lz;
                            for (int ic = 0; ic < nc; ++ic) {
                                const GpuCcaComp cc = gpu_cca_component(lc, ic);
                                for (int id = 0; id < nd; ++id, ++out_idx) {
                                    const GpuCcaComp cd = gpu_cca_component(ld, id);
                                    const double vx = Ix[cd.lx * s_d + cc.lx * s_c + bx];
                                    const double vy = Iy[cd.ly * s_d + cc.ly * s_c + by];
                                    const double vz = Iz[cd.lz * s_d + cc.lz * s_c + bz];
                                    cart_buf[out_idx] = std::fma(vx * vy, vz, cart_buf[out_idx]);
                                }
                            }
                        }
                    }
                }
            }
        }

        const double* eri_out = transform_4c_4axis_scaled_serial_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, cart_buf, xform_buf);

        const bool mirror = braket_sym && (!diag_sym || (bra_idx > ket_idx));
        int elem_idx = 0;
        for (int a = 0; a < si.dim_out; ++a) {
            for (int b = 0; b < sj.dim_out; ++b) {
                for (int c = 0; c < sk.dim_out; ++c) {
                    for (int d = 0; d < sl.dim_out; ++d, ++elem_idx) {
                        scatter_4c_cand_elem_d0_sym_device(
                            bc, kc, a, b, c, d, eri_out[elem_idx], mirror, n2, n3, n4, d_out);
                    }
                }
            }
        }
    }
}

}  // namespace

void launch_eri4c_d0_ssss(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym)
{
    const dim3 block(16u, 8u);
    const unsigned int gx = static_cast<unsigned int>((kb.count + 15) / 16);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((bb.count + 7) / 8));
    const bool pure_unit_coul =
        (ctx.rsh.has_full && !ctx.rsh.has_lr && ctx.rsh.full_scale == 1.0);
    if (pure_unit_coul) {
        eri4c_block_d0_ssss_2d_kernel<true><<<dim3(gx, gy), block, 0, ctx.stream>>>(
            d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            ctx.bra_cache->d_shell_pairs.data(),
            ctx.bra_cache->d_md_prim_pairs.data(),
            ctx.ket_cache->d_shell_pairs.data(),
            ctx.ket_cache->d_md_prim_pairs.data(),
            ctx.rsh, ctx.prescale, ctx.tables.boys_grid_cheb,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    } else {
        eri4c_block_d0_ssss_2d_kernel<false><<<dim3(gx, gy), block, 0, ctx.stream>>>(
            d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            ctx.bra_cache->d_shell_pairs.data(),
            ctx.bra_cache->d_md_prim_pairs.data(),
            ctx.ket_cache->d_shell_pairs.data(),
            ctx.ket_cache->d_md_prim_pairs.data(),
            ctx.rsh, ctx.prescale, ctx.tables.boys_grid_cheb,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_d0_ss_stream(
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
    const int tile_light = (L_tot >= 7) ? 16 : 32;
    const unsigned int gx = static_cast<unsigned int>(hb.count);
    const unsigned int gy = std::min<unsigned int>(
        65535u,
        static_cast<unsigned int>((lb_info.count + tile_light - 1) / tile_light));
    const bool pure_unit_coul =
        (ctx.rsh.has_full && !ctx.rsh.has_lr && ctx.rsh.full_scale == 1.0);
    auto launch_lh = [&](auto lh_tag, auto ctag) {
        constexpr int kLH = decltype(lh_tag)::value;
        constexpr bool kPure = decltype(ctag)::value;
        eri4c_block_d0_hermite_ss_stream_kernel<kLH, kPure><<<
            dim3(gx, gy), 128u, 0, ctx.stream>>>(
            d_hc, hb.count, d_lc, lb_info.count,
            heavy_is_bra, braket_sym,
            hb.l1, hb.m1, hb.l2, hb.m2,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            h_cache.d_shell_pairs.data(),
            h_cache.d_md_prim_pairs.data(),
            h_cache.d_pair_e_offsets.data(),
            h_cache.d_e_tilde.data(),
            l_cache.d_shell_pairs.data(),
            l_cache.d_md_prim_pairs.data(),
            ctx.rsh, ctx.prescale, ctx.tables,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    };
    auto launch_lh_coul = [&](auto lh_tag) {
        if (pure_unit_coul) {
            launch_lh(lh_tag, std::true_type{});
        } else {
            launch_lh(lh_tag, std::false_type{});
        }
    };
    switch (L_tot) {
    case 1: launch_lh_coul(std::integral_constant<int, 1>{}); break;
    case 2: launch_lh_coul(std::integral_constant<int, 2>{}); break;
    case 3: launch_lh_coul(std::integral_constant<int, 3>{}); break;
    case 4: launch_lh_coul(std::integral_constant<int, 4>{}); break;
    case 5: launch_lh(std::integral_constant<int, 5>{}, std::false_type{}); break;
    case 6: launch_lh(std::integral_constant<int, 6>{}, std::false_type{}); break;
    case 7: launch_lh(std::integral_constant<int, 7>{}, std::false_type{}); break;
    default: launch_lh(std::integral_constant<int, 8>{}, std::false_type{}); break;
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_d0_low_l_md(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym)
{
    const bool outer_is_bra =
        (bb.l_sum > kb.l_sum) ||
        (bb.l_sum == kb.l_sum && bb.avg_nprim <= kb.avg_nprim);
    const auto& ob = outer_is_bra ? bb : kb;
    const auto& ib_info = outer_is_bra ? kb : bb;
    const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
    const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
    const auto& o_cache = outer_is_bra ? *ctx.bra_cache : *ctx.ket_cache;
    const auto& i_cache = outer_is_bra ? *ctx.ket_cache : *ctx.bra_cache;
    const unsigned int gx = static_cast<unsigned int>((ob.count + 7) / 8);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((ib_info.count + 3) / 4));
    const bool pure_unit_coul =
        (ctx.rsh.has_full && !ctx.rsh.has_lr && ctx.rsh.full_scale == 1.0);
    auto launch_low_md = [&](auto ctag) {
        constexpr bool kPure = decltype(ctag)::value;
        auto launch_pair = [&](auto lo_tag, auto li_tag, auto do_tag, auto di_tag) {
            constexpr int kLo = decltype(lo_tag)::value;
            constexpr int kLi = decltype(li_tag)::value;
            constexpr int kMaxDo = decltype(do_tag)::value;
            constexpr int kMaxDi = decltype(di_tag)::value;
            eri4c_block_d0_low_l_md_2d_kernel<
                kLo, kLi, kMaxDo, kMaxDi, kPure><<<
                dim3(gx, gy), 96u, 0, ctx.stream>>>(
                d_oc, ob.count, d_ic, ib_info.count,
                outer_is_bra, braket_sym, diag_sym,
                ob.l1, ob.m1, ob.l2, ob.m2,
                ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
                ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
                o_cache.d_shell_pairs.data(),
                o_cache.d_md_prim_pairs.data(),
                o_cache.d_pair_e_offsets.data(),
                o_cache.d_e_tilde.data(),
                i_cache.d_shell_pairs.data(),
                i_cache.d_md_prim_pairs.data(),
                i_cache.d_pair_e_offsets.data(),
                i_cache.d_e_tilde.data(),
                ctx.rsh, ctx.prescale, ctx.tables,
                ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
        };
        if (ob.l_sum == 1 && ib_info.l_sum == 1) {
            launch_pair(
                std::integral_constant<int, 1>{},
                std::integral_constant<int, 1>{},
                std::integral_constant<int, 3>{},
                std::integral_constant<int, 3>{});
        } else if (ob.l_sum == 2 && ib_info.l_sum == 1) {
            if (ob.dim_pair <= 6) {
                launch_pair(
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 1>{},
                    std::integral_constant<int, 6>{},
                    std::integral_constant<int, 3>{});
            } else {
                launch_pair(
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 1>{},
                    std::integral_constant<int, 9>{},
                    std::integral_constant<int, 3>{});
            }
        } else if (ob.l_sum == 3 && ib_info.l_sum == 1) {
            if (ob.dim_pair <= 10) {
                launch_pair(
                    std::integral_constant<int, 3>{},
                    std::integral_constant<int, 1>{},
                    std::integral_constant<int, 10>{},
                    std::integral_constant<int, 3>{});
            } else {
                launch_pair(
                    std::integral_constant<int, 3>{},
                    std::integral_constant<int, 1>{},
                    std::integral_constant<int, 18>{},
                    std::integral_constant<int, 3>{});
            }
        } else {
            if (ob.dim_pair <= 6 && ib_info.dim_pair <= 6) {
                launch_pair(
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 6>{},
                    std::integral_constant<int, 6>{});
            } else {
                launch_pair(
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 2>{},
                    std::integral_constant<int, 9>{},
                    std::integral_constant<int, 9>{});
            }
        }
    };
    if (pure_unit_coul) {
        launch_low_md(std::true_type{});
    } else {
        launch_low_md(std::false_type{});
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_d0_low_l_rys(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym)
{
    const int L_tot = bb.l_sum + kb.l_sum;
    const dim3 block(16u, 8u);
    const unsigned int gx = static_cast<unsigned int>((kb.count + 15) / 16);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((bb.count + 7) / 8));
    if (L_tot <= 2) {
        eri4c_block_d0_low_l_2d_kernel<9, 4, 2><<<
            dim3(gx, gy), block, 0, ctx.stream>>>(
            d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            ctx.bra_cache->d_shells.data(),
            ctx.bra_cache->d_shell_pairs.data(),
            ctx.bra_cache->d_prim_pairs.data(),
            ctx.ket_cache->d_shells.data(),
            ctx.ket_cache->d_shell_pairs.data(),
            ctx.ket_cache->d_prim_pairs.data(),
            ctx.rsh, ctx.prescale, ctx.tables,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    } else {
        eri4c_block_d0_low_l_2d_kernel<81, 16, 3><<<
            dim3(gx, gy), block, 0, ctx.stream>>>(
            d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
            ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
            ctx.bra_cache->d_shells.data(),
            ctx.bra_cache->d_shell_pairs.data(),
            ctx.bra_cache->d_prim_pairs.data(),
            ctx.ket_cache->d_shells.data(),
            ctx.ket_cache->d_shell_pairs.data(),
            ctx.ket_cache->d_prim_pairs.data(),
            ctx.rsh, ctx.prescale, ctx.tables,
            ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
