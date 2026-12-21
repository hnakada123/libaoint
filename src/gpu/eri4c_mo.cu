// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "ao_transform.cuh"
#include "driver_common.hpp"
#include "eri4c_mo_kernels.cuh"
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
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kEri4cTier2Threads = 256;
inline constexpr int kEri4cD0SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr int kEri4cD1SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr int kEri4cD2SharedVrrMaxAxis = 1715;  // 7^3 * 5 = 1715 (all l <= 4)

inline constexpr std::size_t kMaxEri4cDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB
inline constexpr std::size_t kMaxMoStageDoubles = 8u * 1024u * 1024u;       // 64 MB

// ---------------------------------------------------------------------------
// `compute4c_block` `d0` device-screened 2D & Tiled AO-Hermite Kernels
// Eliminates O(N_bra^2 * N_ket^2) host `Eri4cBlockTask` construction & 4*SM caps!
// ---------------------------------------------------------------------------

// Regime 4C-0: Dedicated `(ss | ss)` 2D kernel (`0 B` shared, `0 B` stack, full occupancy)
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

// Regime 4C-2A: 2D Heavy-Pair x `(s, s)`-Tile McMurchie-Davidson AO-Hermite Kernel
// (`l_L == 0`, `3 <= l_H <= 8`, `lh1, lh2 <= 4`, `e_H_sz <= 4116`, `dim_H <= 64`,
//  covering `(fs|ss)`, `(dp|ss)`, `(dd|ss)`, `(fd|ss)`, `(ff|ss)`, `(gg|ss)`).
// Consumes pre-cached `d_e_tilde`, pre-sums `R` across all `K_L` `(s, s)` primitives using
// 4-warp cooperative `eval_rsh_hermite_r12_warp_device`, and contracts with a register-blocked
// `MaxRows x ColsPerThread` micro-kernel (`Compact` ~18 KB -> 4 blocks/SM; `Full` ~45 KB -> 2 blocks/SM).
inline constexpr int kEri4cHermiteThreads = 128;
inline constexpr int kEri4cCompactPoolDoubles = 1800;
inline constexpr int kEri4cTiledPoolDoubles = 5184;
inline constexpr int kEri4cMaxEPairDoubles = 4116;  // 84 * 49 ((f,f) pure)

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

    __shared__ double s_W[kMidWPool];
    __shared__ double s_scratch[kMidScratch];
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
                            s_scratch + warp_id * r_slot_stride,
                            s_scratch + 4 * r_slot_stride + warp_id * 16);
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
                            s_scratch + tid * r_slot_stride);
                    } else if constexpr (MaxLTot <= 8) {
                        eval_rsh_hermite_r8_fast_strided_device<IsPureUnitCoulomb, 1>(
                            L_tot, rho, qp, base_pref, rsh, tables,
                            s_scratch + tid * r_slot_stride);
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
                            const double* s_R_b = s_scratch + b * r_slot_stride;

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
                            const double* s_R_b = s_scratch + b * r_slot_stride;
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
                    s_scratch[idx] = sc * gpu_ldg(src + idx);
                }
                __syncthreads();

                for (int dp = 0; dp < p_cnt; ++dp) {
                    const double* e_row = s_scratch + dp * dim_out;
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

    __shared__ double s_W[kEri4cMaxEPairDoubles];
    __shared__ double s_scratch[kLargeScratch];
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
                            (L_tot > 8) ? (s_scratch + (kLargeScratch - 52) + warp_id * 13)
                                        : nullptr;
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
                                s_scratch + b * r_slot_stride, my_g_warp);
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
                            s_scratch + tid * r_slot_stride);
                        s_b_sigma_in[tid] = ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                    }
                    __syncthreads();

                    if (e_in_active_sz > 2048) {
                        double* s_e_tile = s_scratch + bc * r_slot_stride;
                        const int q_blk = (kLargeScratch - bc * r_slot_stride) / dim_in;
                        for (int b = 0; b < bc; ++b) {
                            const int w = static_cast<int>(s_batch_w[b]);
                            const int ii = static_cast<int>(s_batch_ii[b]);
                            const int ic_pair_idx =
                                inner_cands[in_base + static_cast<int>(s_active_in[w])].pair_idx;
                            const double* g_e_in =
                                inner_e_tilde + inner_e_offsets[ic_pair_idx] +
                                static_cast<std::int64_t>(ii) * e_in_sz;
                            const double* s_R_b = s_scratch + b * r_slot_stride;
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
                                const double* s_R_b = s_scratch + b * r_slot_stride;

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
                double* s_R = s_scratch;
                double* s_e_ax = s_scratch + 455;
                double* s_strip = s_e_ax + 3 * kSmallHermiteEAxisStride4;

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

                        eval_tetrahedral_hermite_r12_inplace_block_device(L_tot, H12, s_G, pq, s_R);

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
                        s_scratch[idx] = sc * gpu_ldg(src + idx);
                    }
                    __syncthreads();

                    for (int dp = 0; dp < p_cnt; ++dp) {
                        const double* e_row = s_scratch + dp * dim_out;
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
                double* s_e_ax = s_scratch;
                double* s_strip = s_scratch + 3 * kSmallHermiteEAxisStride4;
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

// Regime 4C-3: GPU PH-CYL Direct Rys 2D high-L kernel (`l > 4` or `L > 12` or Cart `(ff|ff)`):
//   - Pople-Hehre rotated frame (`PA_x,y = PB_x,y = QC_y = QD_y = 0`) shrinks 1D VRR `Ix` by ~4x
//     and `Iy` by ~14x so even `(ii|ii)` (`3,207 <= 4,095` doubles) fits 100% in shared `s_vrr`!
//   - Bra cylindrical representatives (`784 -> 343` on `(i,i)`) + coplanar `y`-parity halving
//     (`614,656 -> 134,456` on coplanar `(ii|ii)`) + fused 4-axis PH back-rotation!
// Static shared memory: `~45.1 KB < 48 KB`.
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d0_high_l_2d_kernel(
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
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * kEri4cD0SharedVrrMaxAxis];
    __shared__ double s_rot[3][3];
    __shared__ std::uint16_t s_bra_x[784];
    __shared__ std::uint16_t s_bra_y[784];
    __shared__ std::uint16_t s_bra_z[784];
    __shared__ std::uint16_t s_ket_x[784];
    __shared__ std::uint16_t s_ket_y[784];
    __shared__ std::uint16_t s_ket_z[784];
    __shared__ std::uint16_t s_rep_of_ab[784];
    __shared__ std::uint16_t s_ket_perm[784];
    __shared__ std::uint16_t s_rab_even_off[50];
    __shared__ std::uint16_t s_rab_odd_off[50];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;
    __shared__ int s_nRepAB;
    __shared__ int s_nRepAB_even;
    __shared__ int s_nCD_even;
    __shared__ bool s_is_coplanar;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    const std::size_t total_pairs =
        static_cast<std::size_t>(num_bra) * static_cast<std::size_t>(num_ket);
    const int tid = static_cast<int>(threadIdx.x);

    for (std::size_t flat_idx = static_cast<std::size_t>(blockIdx.x);
         flat_idx < total_pairs;
         flat_idx += static_cast<std::size_t>(gridDim.x)) {
        const int bra_idx = static_cast<int>(flat_idx / static_cast<std::size_t>(num_ket));
        const int ket_idx = static_cast<int>(flat_idx % static_cast<std::size_t>(num_ket));
        if (diag_sym && bra_idx < ket_idx) continue;
        const Eri4cPairCandD0 bc = bra_cands[bra_idx];
        const Eri4cPairCandD0 kc = ket_cands[ket_idx];
        if (!pass_d0_pair_screen_device(scr_mode, bc.scr_val, kc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }

        const GpuShellPairEntry bp_entry = bra_pairs[bc.pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[kc.pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

        const int la = si.l;
        const int lb = sj.l;
        const int lc = sk.l;
        const int ld = sl.l;
        const int mmax = la + lb;
        const int nmax = lc + ld;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int nd = gpu_ncart(ld);
        const int nAB = na * nb;
        const int nCD = nc * nd;
        const int ncart4 = nAB * nCD;
        const int nroots = (mmax + nmax) / 2 + 1;

        const int s_b = la + 1;
        const int s_c = (lb + 1) * s_b;
        const int s_d = (lc + 1) * s_c;
        const int prod_l1 = (ld + 1) * s_d;

        const int s_k_x = mmax + 1;
        const int s_l_x = (lc + 1) * s_k_x;
        const int len_x = (ld + 1) * s_l_x;
        const int len_y = (nmax + 1) * (mmax + 1);
        const int total_vrr = len_x + len_y + prod_l1;

        double* vrr_base = (total_vrr <= 3 * kEri4cD0SharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2401u);
        double* Ix = vrr_base;
        double* Iy = vrr_base + len_x;
        double* Iz = vrr_base + len_x + len_y;

        if (tid == 0) {
            bool cop = false;
            compute_ph_rotation_device(
                si.center, sj.center, sk.center, sl.center, s_rot, cop);
            s_is_coplanar = cop;

            int epos = 0;
            for (int za = 0; za <= la; ++za) {
                for (int zb = 0; zb <= lb; ++zb) {
                    const int rem = mmax - za - zb;
                    s_rab_even_off[za * (lb + 1) + zb] = static_cast<std::uint16_t>(epos);
                    epos += (rem >> 1) + 1;
                }
            }
            s_nRepAB_even = epos;
            int opos = epos;
            for (int za = 0; za <= la; ++za) {
                for (int zb = 0; zb <= lb; ++zb) {
                    const int rem = mmax - za - zb;
                    s_rab_odd_off[za * (lb + 1) + zb] = static_cast<std::uint16_t>(opos);
                    opos += (rem + 1) >> 1;
                }
            }
            s_nRepAB = opos;

            int ke = 0;
            int ko = nCD;
            for (int cd = 0; cd < nCD; ++cd) {
                const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
                const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
                const int ny = static_cast<int>(cc.ly) + static_cast<int>(cdv.ly);
                const int rcd = ((ny & 1) == 0) ? (ke++) : (--ko);
                s_ket_perm[cd] = static_cast<std::uint16_t>(rcd);
                s_ket_x[rcd] = static_cast<std::uint16_t>(cdv.lx * s_l_x + cc.lx * s_k_x);
                s_ket_y[rcd] = static_cast<std::uint16_t>(ny * (mmax + 1));
                s_ket_z[rcd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
            }
            s_nCD_even = ke;
        }
        __syncthreads();

        const int nRepAB = s_nRepAB;
        const int nRepAB_even = s_nRepAB_even;
        const int nCD_even = s_nCD_even;
        const bool is_coplanar = s_is_coplanar;
        const int nRep4 = nRepAB * nCD;

        for (int ab = tid; ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            const int mx = static_cast<int>(ca.lx) + static_cast<int>(cb.lx);
            const int my = static_cast<int>(ca.ly) + static_cast<int>(cb.ly);
            const int zab = static_cast<int>(ca.lz) * (lb + 1) + static_cast<int>(cb.lz);
            const int rab =
                static_cast<int>(((my & 1) == 0) ? s_rab_even_off[zab] : s_rab_odd_off[zab]) +
                (mx >> 1);
            s_rep_of_ab[ab] = static_cast<std::uint16_t>(rab);
            s_bra_x[rab] = static_cast<std::uint16_t>(mx);
            s_bra_y[rab] = static_cast<std::uint16_t>(my);
            s_bra_z[rab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
        }
        for (int idx = tid; idx < nRep4; idx += kEri4cTier2Threads) {
            cart_buf[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;
        const int n_ee = nRepAB_even * nCD_even;
        const int nCD_odd = nCD - nCD_even;
        const int n_oo = (nRepAB - nRepAB_even) * nCD_odd;
        const int n_cop_tot = n_ee + n_oo;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            const double bp_m1_z =
                s_rot[2][0] * bp.minus_first[0] +
                s_rot[2][1] * bp.minus_first[1] +
                s_rot[2][2] * bp.minus_first[2];
            const double bp_m2_z =
                s_rot[2][0] * bp.minus_second[0] +
                s_rot[2][1] * bp.minus_second[1] +
                s_rot[2][2] * bp.minus_second[2];

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double dg0 = bp.center[0] - kp.center[0];
                const double dg1 = bp.center[1] - kp.center[1];
                const double dg2 = bp.center[2] - kp.center[2];
                const double pqx = s_rot[0][0] * dg0 + s_rot[0][1] * dg1 + s_rot[0][2] * dg2;
                const double pqy = is_coplanar
                    ? 0.0
                    : (s_rot[1][0] * dg0 + s_rot[1][1] * dg1 + s_rot[1][2] * dg2);
                const double pqz = s_rot[2][0] * dg0 + s_rot[2][1] * dg1 + s_rot[2][2] * dg2;

                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (bp.zeta * kp.zeta) * ex41;
                const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
                const double T = rho * (dg0 * dg0 + dg1 * dg1 + dg2 * dg2);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                const double kp_m1_x =
                    s_rot[0][0] * kp.minus_first[0] +
                    s_rot[0][1] * kp.minus_first[1] +
                    s_rot[0][2] * kp.minus_first[2];
                const double kp_m2_x =
                    s_rot[0][0] * kp.minus_second[0] +
                    s_rot[0][1] * kp.minus_second[1] +
                    s_rot[0][2] * kp.minus_second[2];
                const double kp_m1_z =
                    s_rot[2][0] * kp.minus_first[0] +
                    s_rot[2][1] * kp.minus_first[1] +
                    s_rot[2][2] * kp.minus_first[2];
                const double kp_m2_z =
                    s_rot[2][0] * kp.minus_second[0] +
                    s_rot[2][1] * kp.minus_second[1] +
                    s_rot[2][2] * kp.minus_second[2];

                for (int r = 0; r < total_roots; ++r) {
                    if (tid < 3) {
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        if (tid == 0) {
                            build_rys_vrr_1d_ph_device(
                                mmax, 0, lc, ld, 1.0,
                                std::fma(cx[0], tr, kp_m1_x),
                                std::fma(cx[0], tr, kp_m2_x),
                                -cpx[0] * tr, 0.0,
                                b10, b00, bp01, Ix);
                        } else if (tid == 1) {
                            build_rys_vrr_1d_ph_device(
                                mmax, 0, nmax, 0, s_prefW[r],
                                cx[1] * tr, 0.0,
                                -cpx[1] * tr, 0.0,
                                b10, b00, bp01, Iy);
                        } else {
                            build_rys_vrr_1d_ph_device(
                                la, lb, lc, ld, 1.0,
                                std::fma(cx[2], tr, kp_m1_z),
                                std::fma(cx[2], tr, kp_m2_z),
                                std::fma(-cpx[2], tr, bp_m1_z),
                                std::fma(-cpx[2], tr, bp_m2_z),
                                b10, b00, bp01, Iz);
                        }
                    }
                    __syncthreads();

                    if (is_coplanar) {
                        for (int idx = tid; idx < n_cop_tot; idx += kEri4cTier2Threads) {
                            int rab = 0;
                            int rcd = 0;
                            if (idx < n_ee) {
                                rab = idx / nCD_even;
                                rcd = idx % nCD_even;
                            } else {
                                const int rem_idx = idx - n_ee;
                                rab = nRepAB_even + (rem_idx / nCD_odd);
                                rcd = nCD_even + (rem_idx % nCD_odd);
                            }
                            const double vx =
                                Ix[static_cast<int>(s_ket_x[rcd]) + static_cast<int>(s_bra_x[rab])];
                            const double vy =
                                Iy[static_cast<int>(s_ket_y[rcd]) + static_cast<int>(s_bra_y[rab])];
                            const double vz =
                                Iz[static_cast<int>(s_ket_z[rcd]) + static_cast<int>(s_bra_z[rab])];
                            const int dst_i = rab * nCD + rcd;
                            cart_buf[dst_i] = std::fma(vx * vy, vz, cart_buf[dst_i]);
                        }
                    } else {
                        for (int idx = tid; idx < nRep4; idx += kEri4cTier2Threads) {
                            const int rab = idx / nCD;
                            const int rcd = idx % nCD;
                            const double vx =
                                Ix[static_cast<int>(s_ket_x[rcd]) + static_cast<int>(s_bra_x[rab])];
                            const double vy =
                                Iy[static_cast<int>(s_ket_y[rcd]) + static_cast<int>(s_bra_y[rab])];
                            const double vz =
                                Iz[static_cast<int>(s_ket_z[rcd]) + static_cast<int>(s_bra_z[rab])];
                            cart_buf[idx] = std::fma(vx * vy, vz, cart_buf[idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        // Expand cylindrical representatives `cart_buf[nRepAB x nCD]` -> `xform_buf[nAB x nCD]`
        for (int idx = tid; idx < ncart4; idx += kEri4cTier2Threads) {
            const int ab = idx / nCD;
            const int cd = idx % nCD;
            xform_buf[idx] = cart_buf[
                static_cast<int>(s_rep_of_ab[ab]) * nCD +
                static_cast<int>(s_ket_perm[cd])];
        }
        __syncthreads();

        // Fused 4-axis PH back-rotation + normalization + Cart->Pure projection
        const double* eri_out = block_ph_transform_4axis_scaled_device(
            s_rot, la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, s_vrr, xform_buf, cart_buf);

        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        const bool mirror = braket_sym && (!diag_sym || (bra_idx > ket_idx));
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_cand_elem_d0_sym_device(
                bc, kc, a, b, c, d, eri_out[idx], mirror, n2, n3, n4, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// `compute4c_block` `d1` & `d2` Tier-1 kernels (`0 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ void eri4c_block_d1_tier1_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t chunk_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `la + lb + lc + ld <= 2`: `ncart4 <= 9`, `prod_ext <= 24`
    double cart_buf[9 * 9];
    double xform_buf[9];
    double vrr_buf[3 * 24];
    evaluate_4c_block_d1_serial_device(
        tasks[tid],
        bra_shells, bra_pairs, bra_prim_pairs,
        ket_shells, ket_pairs, ket_prim_pairs,
        rsh, prescale, tables, n2, n3, n4, chunk_vol,
        cart_buf, xform_buf, vrr_buf, d_out);
}

__global__ void eri4c_block_d2_tier1_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t chunk_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `la + lb + lc + ld <= 1`: `ncart4 <= 3`, `prod_ext <= 54`
    double cart_buf[45 * 3];
    double xform_buf[3];
    double vrr_buf[3 * 54];
    evaluate_4c_block_d2_serial_device(
        tasks[tid],
        bra_shells, bra_pairs, bra_prim_pairs,
        ket_shells, ket_pairs, ket_prim_pairs,
        rsh, prescale, tables, n2, n3, n4, chunk_vol,
        cart_buf, xform_buf, vrr_buf, d_out);
}

// Static shared memory (`l <= 5`, `ncart(5) == 21`, `nAB, nCD <= 441`):
//   `3 * 1365 * 8 + 6 * 441 * 2 + 6 * 441 * 1 + 420 = 41,118 B` (`40.15 KB < 48 KB`).
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d1_tier2_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t chunk_vol,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * kEri4cD1SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[441];
    __shared__ std::uint16_t s_bra_y[441];
    __shared__ std::uint16_t s_bra_z[441];
    __shared__ std::uint16_t s_ket_x[441];
    __shared__ std::uint16_t s_ket_y[441];
    __shared__ std::uint16_t s_ket_z[441];
    __shared__ std::uint8_t s_bra_pwx[441];
    __shared__ std::uint8_t s_bra_pwy[441];
    __shared__ std::uint8_t s_bra_pwz[441];
    __shared__ std::uint8_t s_ket_pwx[441];
    __shared__ std::uint8_t s_ket_pwy[441];
    __shared__ std::uint8_t s_ket_pwz[441];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 9u * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

        const int la = si.l;
        const int lb = sj.l;
        const int lc = sk.l;
        const int ld = sl.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int nd = gpu_ncart(ld);
        const int nAB = na * nb;
        const int nCD = nc * nd;
        const int ncart4 = nAB * nCD;
        const int nroots = (la + lb + lc + ld + 1) / 2 + 1;

        const int ea = la + 1;
        const int eb = lb + 1;
        const int ec = lc + 1;
        const int ed = ld;
        const int s_b = ea + 1;
        const int s_c = (eb + 1) * s_b;
        const int s_d = (ec + 1) * s_c;
        const int prod_ext = (ed + 1) * s_d;
        const int step[3] = {1, s_b, s_c};

        // Max `prod_ext` for `l <= 5`: `7 * 7 * 7 * 6 == 2058`.
        double* vrr_base = (prod_ext <= kEri4cD1SharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
        double* Ix = vrr_base;
        double* Iy = vrr_base + prod_ext;
        double* Iz = vrr_base + 2 * prod_ext;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
            s_bra_pwx[ab] = static_cast<std::uint8_t>((cb.lx << 4) | ca.lx);
            s_bra_pwy[ab] = static_cast<std::uint8_t>((cb.ly << 4) | ca.ly);
            s_bra_pwz[ab] = static_cast<std::uint8_t>((cb.lz << 4) | ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
            s_ket_pwx[cd] = static_cast<std::uint8_t>(cc.lx);
            s_ket_pwy[cd] = static_cast<std::uint8_t>(cc.ly);
            s_ket_pwz[cd] = static_cast<std::uint8_t>(cc.lz);
        }
        for (int u = 0; u < 9; ++u) {
            double* blk = cart_buf + static_cast<std::size_t>(u) * block_cart_stride;
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
                blk[idx] = 0.0;
            }
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0u) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_prefW[r] : 1.0;
                        double* axis_dst = (ax == 0) ? Ix : ((ax == 1) ? Iy : Iz);
                        build_rys_vrr_1d_device(
                            ea, eb, ec, ed, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart4;
                         idx += kEri4cTier2Threads) {
                        const int ab = idx / nCD;
                        const int cd = idx % nCD;
                        const int ex_idx =
                            static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab]);
                        const int ey_idx =
                            static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab]);
                        const int ez_idx =
                            static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab]);

                        const std::uint8_t bx = s_bra_pwx[ab];
                        const std::uint8_t by = s_bra_pwy[ab];
                        const std::uint8_t bz = s_bra_pwz[ab];
                        const int pw_x[3] = {
                            static_cast<int>(bx & 0x0Fu),
                            static_cast<int>(bx >> 4),
                            static_cast<int>(s_ket_pwx[cd]),
                        };
                        const int pw_y[3] = {
                            static_cast<int>(by & 0x0Fu),
                            static_cast<int>(by >> 4),
                            static_cast<int>(s_ket_pwy[cd]),
                        };
                        const int pw_z[3] = {
                            static_cast<int>(bz & 0x0Fu),
                            static_cast<int>(bz >> 4),
                            static_cast<int>(s_ket_pwz[cd]),
                        };

                        const double ix0 = Ix[ex_idx];
                        const double iy0 = Iy[ey_idx];
                        const double iz0 = Iz[ez_idx];
                        double dx[3], dy[3], dz[3];
                        eval_4c_1d_kept3_d1_device(Ix, ex_idx, step, pw_x, two_a, dx);
                        eval_4c_1d_kept3_d1_device(Iy, ey_idx, step, pw_y, two_a, dy);
                        eval_4c_1d_kept3_d1_device(Iz, ez_idx, step, pw_z, two_a, dz);

                        const double yz = iy0 * iz0;
                        const double xz = ix0 * iz0;
                        const double xy = ix0 * iy0;
                        for (int pos = 0; pos < 3; ++pos) {
                            cart_buf[static_cast<std::size_t>(3 * pos + 0) * block_cart_stride + idx] +=
                                dx[pos] * yz;
                            cart_buf[static_cast<std::size_t>(3 * pos + 1) * block_cart_stride + idx] +=
                                dy[pos] * xz;
                            cart_buf[static_cast<std::size_t>(3 * pos + 2) * block_cart_stride + idx] +=
                                dz[pos] * xy;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
        const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
        const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
        const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        for (int u = 0; u < 9; ++u) {
            double* blk = cart_buf + static_cast<std::size_t>(u) * block_cart_stride;
            const double* res = block_transform_4axis_scaled_device(
                la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
            if (res != blk) {
                for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
                    blk[idx] = res[idx];
                }
                __syncthreads();
            }
        }

        const int stride_i = static_cast<int>(block_cart_stride);
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_elem_d1_device(
                task, a, b, c, d, idx, stride_i, cart_buf,
                n2, n3, n4, chunk_vol, d_out);
        }
        __syncthreads();
    }
}

// Static shared memory (`l <= 4`, `ncart(4) == 15`, `nAB, nCD <= 225`, `prod_ext <= 1715`):
//   `3 * 1715 * 8 + 6 * 225 * 2 + 6 * 225 * 1 + 420 = 45,630 B` (`44.56 KB < 48 KB`).
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d2_tier2_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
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
    std::size_t chunk_vol,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * kEri4cD2SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[225];
    __shared__ std::uint16_t s_bra_y[225];
    __shared__ std::uint16_t s_bra_z[225];
    __shared__ std::uint16_t s_ket_x[225];
    __shared__ std::uint16_t s_ket_y[225];
    __shared__ std::uint16_t s_ket_z[225];
    __shared__ std::uint8_t s_bra_pwx[225];
    __shared__ std::uint8_t s_bra_pwy[225];
    __shared__ std::uint8_t s_bra_pwz[225];
    __shared__ std::uint8_t s_ket_pwx[225];
    __shared__ std::uint8_t s_ket_pwy[225];
    __shared__ std::uint8_t s_ket_pwz[225];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 45u * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

        const int la = si.l;
        const int lb = sj.l;
        const int lc = sk.l;
        const int ld = sl.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int nd = gpu_ncart(ld);
        const int nAB = na * nb;
        const int nCD = nc * nd;
        const int ncart4 = nAB * nCD;
        const int nroots = (la + lb + lc + ld + 2) / 2 + 1;

        const int ea = la + 2;
        const int eb = lb + 2;
        const int ec = lc + 2;
        const int ed = ld;
        const int s_b = ea + 1;
        const int s_c = (eb + 1) * s_b;
        const int s_d = (ec + 1) * s_c;
        const int prod_ext = (ed + 1) * s_d;
        const int step[3] = {1, s_b, s_c};

        double* Ix = s_vrr;
        double* Iy = s_vrr + prod_ext;
        double* Iz = s_vrr + 2 * prod_ext;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
            s_bra_pwx[ab] = static_cast<std::uint8_t>((cb.lx << 4) | ca.lx);
            s_bra_pwy[ab] = static_cast<std::uint8_t>((cb.ly << 4) | ca.ly);
            s_bra_pwz[ab] = static_cast<std::uint8_t>((cb.lz << 4) | ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
            s_ket_pwx[cd] = static_cast<std::uint8_t>(cc.lx);
            s_ket_pwy[cd] = static_cast<std::uint8_t>(cc.ly);
            s_ket_pwz[cd] = static_cast<std::uint8_t>(cc.lz);
        }
        for (int k_tri = 0; k_tri < 45; ++k_tri) {
            double* blk = cart_buf + static_cast<std::size_t>(k_tri) * block_cart_stride;
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
                blk[idx] = 0.0;
            }
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0u) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_prefW[r] : 1.0;
                        double* axis_dst = (ax == 0) ? Ix : ((ax == 1) ? Iy : Iz);
                        build_rys_vrr_1d_device(
                            ea, eb, ec, ed, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart4;
                         idx += kEri4cTier2Threads) {
                        const int ab = idx / nCD;
                        const int cd = idx % nCD;
                        const int ex_idx =
                            static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab]);
                        const int ey_idx =
                            static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab]);
                        const int ez_idx =
                            static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab]);

                        const std::uint8_t bx = s_bra_pwx[ab];
                        const std::uint8_t by = s_bra_pwy[ab];
                        const std::uint8_t bz = s_bra_pwz[ab];
                        const int pw_x[3] = {
                            static_cast<int>(bx & 0x0Fu),
                            static_cast<int>(bx >> 4),
                            static_cast<int>(s_ket_pwx[cd]),
                        };
                        const int pw_y[3] = {
                            static_cast<int>(by & 0x0Fu),
                            static_cast<int>(by >> 4),
                            static_cast<int>(s_ket_pwy[cd]),
                        };
                        const int pw_z[3] = {
                            static_cast<int>(bz & 0x0Fu),
                            static_cast<int>(bz >> 4),
                            static_cast<int>(s_ket_pwz[cd]),
                        };

                        const double ix0 = Ix[ex_idx];
                        const double iy0 = Iy[ey_idx];
                        const double iz0 = Iz[ez_idx];
                        double d1x[3], d1y[3], d1z[3];
                        double d2x[3][3], d2y[3][3], d2z[3][3];
                        eval_4c_1d_kept3_d1_d2_device(Ix, ex_idx, step, pw_x, two_a, d1x, d2x);
                        eval_4c_1d_kept3_d1_d2_device(Iy, ey_idx, step, pw_y, two_a, d1y, d2y);
                        eval_4c_1d_kept3_d1_d2_device(Iz, ez_idx, step, pw_z, two_a, d1z, d2z);

                        const double yz = iy0 * iz0;
                        const double xz = ix0 * iz0;
                        const double xy = ix0 * iy0;

                        int k_tri = 0;
                        for (int u = 0; u < 9; ++u) {
                            const int c1 = u / 3;
                            const int ax1 = u % 3;
                            for (int v = u; v < 9; ++v, ++k_tri) {
                                const int c2 = v / 3;
                                const int ax2 = v % 3;
                                double val = 0.0;
                                if (ax1 == ax2) {
                                    if (ax1 == 0) {
                                        val = d2x[c1][c2] * yz;
                                    } else if (ax1 == 1) {
                                        val = d2y[c1][c2] * xz;
                                    } else {
                                        val = d2z[c1][c2] * xy;
                                    }
                                } else if (ax1 == 0 && ax2 == 1) {
                                    val = (d1x[c1] * d1y[c2]) * iz0;
                                } else if (ax1 == 1 && ax2 == 0) {
                                    val = (d1y[c1] * d1x[c2]) * iz0;
                                } else if (ax1 == 0 && ax2 == 2) {
                                    val = (d1x[c1] * d1z[c2]) * iy0;
                                } else if (ax1 == 2 && ax2 == 0) {
                                    val = (d1z[c1] * d1x[c2]) * iy0;
                                } else if (ax1 == 1 && ax2 == 2) {
                                    val = (d1y[c1] * d1z[c2]) * ix0;
                                } else {
                                    val = (d1z[c1] * d1y[c2]) * ix0;
                                }
                                cart_buf[static_cast<std::size_t>(k_tri) * block_cart_stride + idx] +=
                                    val;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
        const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
        const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
        const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        for (int k_tri = 0; k_tri < 45; ++k_tri) {
            double* blk = cart_buf + static_cast<std::size_t>(k_tri) * block_cart_stride;
            const double* res = block_transform_4axis_scaled_device(
                la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
            if (res != blk) {
                for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
                    blk[idx] = res[idx];
                }
                __syncthreads();
            }
        }

        const int stride_i = static_cast<int>(block_cart_stride);
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_elem_d2_device(
                task, a, b, c, d, idx, stride_i, cart_buf,
                n2, n3, n4, chunk_vol, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4-stage `O(N^5)` AO -> MO pipeline CUDA kernels
// ---------------------------------------------------------------------------

// Stage 1a: Tier-1 quarter-1 kernel (`la + lb + lc + ld <= 4`, `0 KB` shared)
__global__ void eri4c_quarter1_tier1_kernel(
    const Eri4cQuarter1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ T_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart_buf[81];
    double xform_buf[81];
    double vrr_buf[3 * 16];
    contract_4c_quarter1_serial_device(
        tasks[tid], shells, shell_pairs, prim_pairs,
        rsh, prescale, tables, C4_sub, s_len, nbf,
        cart_buf, xform_buf, vrr_buf, T_out);
}

// Stage 1b: Tier-2 quarter-1 kernel (`la + lb + lc + ld > 4`, `41.59 KB < 48 KB` shared)
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_quarter1_tier2_kernel(
    const Eri4cQuarter1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ T_out)
{
    __shared__ double s_vrr[3 * kEri4cD0SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[784];
    __shared__ std::uint16_t s_bra_y[784];
    __shared__ std::uint16_t s_bra_z[784];
    __shared__ std::uint16_t s_ket_x[784];
    __shared__ std::uint16_t s_ket_y[784];
    __shared__ std::uint16_t s_ket_z[784];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cQuarter1Task task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];
        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int la = si.l;
        const int lb = sj.l;
        const int lc = sk.l;
        const int ld = sl.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int nd = gpu_ncart(ld);
        const int nAB = na * nb;
        const int nCD = nc * nd;
        const int ncart4 = nAB * nCD;
        const int nroots = (la + lb + lc + ld) / 2 + 1;

        const int s_b = la + 1;
        const int s_c = (lb + 1) * s_b;
        const int s_d = (lc + 1) * s_c;
        const int prod_l1 = (ld + 1) * s_d;

        double* vrr_base = (prod_l1 <= kEri4cD0SharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2401u);
        double* Ix = vrr_base;
        double* Iy = vrr_base + prod_l1;
        double* Iz = vrr_base + 2 * prod_l1;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
        }
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
            cart_buf[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0u) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_prefW[r] : 1.0;
                        double* axis_dst = (ax == 0) ? Ix : ((ax == 1) ? Iy : Iz);
                        build_rys_vrr_1d_device(
                            la, lb, lc, ld, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart4;
                         idx += kEri4cTier2Threads) {
                        const int ab = idx / nCD;
                        const int cd = idx % nCD;
                        const double vx = Ix[static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab])];
                        const double vy = Iy[static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab])];
                        const double vz = Iz[static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab])];
                        cart_buf[idx] = std::fma(vx * vy, vz, cart_buf[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        const double* eri_out = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, cart_buf, xform_buf);

        const int ni = si.dim_out;
        const int nj = sj.dim_out;
        const int nk = sk.dim_out;
        const int nl = sl.dim_out;
        const int n_ab = ni * nj;
        const int n_cd = nk * nl;
        const int off_k = sk.bf_offset;
        const int off_l = sl.bf_offset;
        const int s_len_i = static_cast<int>(s_len);

        const int tot_c = n_ab * s_len_i * nk;
        for (int idx = static_cast<int>(threadIdx.x); idx < tot_c; idx += kEri4cTier2Threads) {
            const int c = idx % nk;
            const int tmp = idx / nk;
            const int s_rel = tmp % s_len_i;
            const int ab_loc = tmp / s_len_i;
            const double* eri_abc = eri_out + ab_loc * n_cd + c * nl;
            double acc = 0.0;
            for (int d = 0; d < nl; ++d) {
                acc = std::fma(
                    eri_abc[d],
                    gpu_ldg(C4_sub + static_cast<std::size_t>(off_l + d) * s_len +
                            static_cast<std::size_t>(s_rel)),
                    acc);
            }
            if (acc != 0.0) {
                const std::size_t row =
                    static_cast<std::size_t>(task.ab_base + ab_loc) * s_len +
                    static_cast<std::size_t>(s_rel);
                gpu_atomic_add_f64(T_out + row * nbf + off_k + c, acc);
            }
        }

        if (kp_entry.i != kp_entry.j) {
            const int tot_d = n_ab * s_len_i * nl;
            for (int idx = static_cast<int>(threadIdx.x); idx < tot_d; idx += kEri4cTier2Threads) {
                const int d = idx % nl;
                const int tmp = idx / nl;
                const int s_rel = tmp % s_len_i;
                const int ab_loc = tmp / s_len_i;
                const double* eri_ab = eri_out + ab_loc * n_cd;
                double acc2 = 0.0;
                for (int c = 0; c < nk; ++c) {
                    acc2 = std::fma(
                        eri_ab[c * nl + d],
                        gpu_ldg(C4_sub + static_cast<std::size_t>(off_k + c) * s_len +
                                static_cast<std::size_t>(s_rel)),
                        acc2);
                }
                if (acc2 != 0.0) {
                    const std::size_t row =
                        static_cast<std::size_t>(task.ab_base + ab_loc) * s_len +
                        static_cast<std::size_t>(s_rel);
                    gpu_atomic_add_f64(T_out + row * nbf + off_l + d, acc2);
                }
            }
        }
        __syncthreads();
    }
}


// Half-transform unpack kernel: scatters `H_tilde[(ab * s_len + s) * r_len + r]`
// into `d_half_dst[((sub_mu * nbf + nu) * dst_nmo1 + (r_off + r)) * dst_nmo2 + (s_off + s)]`.
__global__ void eri4c_half_unpack_kernel(
    const Eri4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ H_tilde,
    std::size_t nbf,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo1,
    std::size_t dst_nmo2,
    std::size_t r_off,
    std::size_t s_off,
    double* __restrict__ d_half_dst)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t dst_k_rs = dst_nmo1 * dst_nmo2;
    for (int b_idx = static_cast<int>(blockIdx.x);
         b_idx < n_metas;
         b_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBraBatchMeta meta = metas[b_idx];
        const int n_ab = meta.dim_i * meta.dim_j;
        const std::size_t total = static_cast<std::size_t>(n_ab) * k_rs;

        for (std::size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const std::size_t rs = idx % k_rs;
            const int ab_loc = static_cast<int>(idx / k_rs);
            const std::size_t r = rs / s_len;
            const std::size_t s = rs % s_len;
            const std::size_t dst_rs = (r_off + r) * dst_nmo2 + (s_off + s);
            const int a = ab_loc / meta.dim_j;
            const int b = ab_loc % meta.dim_j;

            const double val = H_tilde[
                (static_cast<std::size_t>(meta.ab_base + ab_loc) * s_len + s) * r_len + r];

            if (meta.sub_off_i >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_i + a);
                const auto col = static_cast<std::size_t>(meta.off_j + b);
                d_half_dst[(row * nbf + col) * dst_k_rs + dst_rs] = val;
            }
            if (meta.sh_i != meta.sh_j && meta.sub_off_j >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_j + b);
                const auto col = static_cast<std::size_t>(meta.off_i + a);
                d_half_dst[(row * nbf + col) * dst_k_rs + dst_rs] = val;
            }
        }
    }
}

// Stage 3 kernel: `blockIdx.x` indexes `meta` in `[0, n_metas)`, threads stride
// over `(p * k_rs + rs)` and contract along `dim_i` / `dim_j` into `V_out`.
__global__ void eri4c_stage3_bra_accum_kernel(
    const Eri4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ H_tilde,
    const double* __restrict__ C1_sub,
    std::size_t p_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ V_out)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t n_prs = p_len * k_rs;

    for (int b_idx = static_cast<int>(blockIdx.x);
         b_idx < n_metas;
         b_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBraBatchMeta meta = metas[b_idx];

        const std::size_t tot1 = n_prs * static_cast<std::size_t>(meta.dim_j);
        for (std::size_t idx = threadIdx.x; idx < tot1; idx += blockDim.x) {
            const int b_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_j));
            const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_j);
            const std::size_t p = prs / k_rs;
            const std::size_t rs = prs % k_rs;
            const std::size_t r = rs / s_len;
            const std::size_t s = rs % s_len;
            const std::size_t sr = s * r_len + r;

            double acc = 0.0;
            for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                const auto ab = static_cast<std::size_t>(
                    meta.ab_base + a_ao * meta.dim_j + b_ao);
                const double h_val = H_tilde[ab * k_rs + sr];
                const double c_val = gpu_ldg(
                    C1_sub + static_cast<std::size_t>(meta.off_i + a_ao) * p_len + p);
                acc = std::fma(c_val, h_val, acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(V_out + prs * nbf + meta.off_j + b_ao, acc);
            }
        }

        if (meta.sh_i != meta.sh_j) {
            const std::size_t tot2 = n_prs * static_cast<std::size_t>(meta.dim_i);
            for (std::size_t idx = threadIdx.x; idx < tot2; idx += blockDim.x) {
                const int a_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_i));
                const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_i);
                const std::size_t p = prs / k_rs;
                const std::size_t rs = prs % k_rs;
                const std::size_t r = rs / s_len;
                const std::size_t s = rs % s_len;
                const std::size_t sr = s * r_len + r;

                double acc2 = 0.0;
                for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                    const auto ab = static_cast<std::size_t>(
                        meta.ab_base + a_ao * meta.dim_j + b_ao);
                    const double h_val = H_tilde[ab * k_rs + sr];
                    const double c_val = gpu_ldg(
                        C1_sub + static_cast<std::size_t>(meta.off_j + b_ao) * p_len + p);
                    acc2 = std::fma(c_val, h_val, acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(V_out + prs * nbf + meta.off_i + a_ao, acc2);
                }
            }
        }
    }
}

// Coalesced post-symmetrization kernels for 4-center ERI blocks:
//   1. `eri4c_symmetrize_ket_planes_kernel`: transposes strictly lower triangle
//      (`i3 > i4`) into strictly upper triangle (`i3 < i4`) across `[n_ket x n_ket]`
//      planes using bank-conflict-free `32x32` shared memory (`s_tile[32][33]`).
//   2. `eri4c_symmetrize_bra_slabs_kernel`: copies contiguous `slab_elems = n3 * n4`
//      slabs from `(i1, i2, :, :)` (`i1 > i2`) to `(i2, i1, :, :)`.
__global__ __launch_bounds__(256)
void eri4c_symmetrize_ket_planes_kernel(
    double* __restrict__ d_out,
    int n_bra1,
    int n_bra2,
    int n_ket,
    int n_ket_tiles,
    bool bra_lower_tri_only)
{
    __shared__ double s_tile[32][33];
    const int tri = static_cast<int>(blockIdx.x);
    int tile_row =
        static_cast<int>((std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
    while ((tile_row + 1) * (tile_row + 2) / 2 <= tri) ++tile_row;
    while (tile_row * (tile_row + 1) / 2 > tri) --tile_row;
    const int tile_col = tri - tile_row * (tile_row + 1) / 2;
    if (tile_row >= n_ket_tiles || tile_col > tile_row) return;

    const int row0 = tile_row * 32;
    const int col0 = tile_col * 32;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const std::size_t n_ket_sz = static_cast<std::size_t>(n_ket);
    const std::size_t plane_stride = n_ket_sz * n_ket_sz;
    const int n_planes = bra_lower_tri_only
        ? (n_bra1 * (n_bra1 + 1) / 2)
        : (n_bra1 * n_bra2);

    for (int p = static_cast<int>(blockIdx.y);
         p < n_planes;
         p += static_cast<int>(gridDim.y)) {
        std::size_t plane_idx = static_cast<std::size_t>(p);
        if (bra_lower_tri_only) {
            int i1 =
                static_cast<int>((std::sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
            while ((i1 + 1) * (i1 + 2) / 2 <= p) ++i1;
            while (i1 * (i1 + 1) / 2 > p) --i1;
            const int i2 = p - i1 * (i1 + 1) / 2;
            plane_idx =
                static_cast<std::size_t>(i1) * static_cast<std::size_t>(n_bra2) +
                static_cast<std::size_t>(i2);
        }
        double* plane = d_out + plane_idx * plane_stride;
        const int c = col0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int r = row0 + ty + j;
            if (r < n_ket && c < n_ket) {
                s_tile[ty + j][tx] =
                    plane[static_cast<std::size_t>(r) * n_ket_sz +
                          static_cast<std::size_t>(c)];
            }
        }
        __syncthreads();

        const int out_c = row0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int out_r = col0 + ty + j;
            if (out_r < n_ket && out_c < n_ket && out_r < out_c) {
                plane[static_cast<std::size_t>(out_r) * n_ket_sz +
                      static_cast<std::size_t>(out_c)] = s_tile[tx][ty + j];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void eri4c_symmetrize_bra_slabs_kernel(
    double* __restrict__ d_out,
    int n_bra,
    std::size_t slab_elems)
{
    const int n_strict = (n_bra * (n_bra - 1)) / 2;
    const std::size_t elem0 =
        static_cast<std::size_t>(blockIdx.x) * 256u +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t elem_step =
        static_cast<std::size_t>(gridDim.x) * 256u;
    const std::size_t n_bra_sz = static_cast<std::size_t>(n_bra);

    for (int tri = static_cast<int>(blockIdx.y);
         tri < n_strict;
         tri += static_cast<int>(gridDim.y)) {
        int r0 =
            static_cast<int>((std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
        while ((r0 + 1) * (r0 + 2) / 2 <= tri) ++r0;
        while (r0 * (r0 + 1) / 2 > tri) --r0;
        const int i2 = tri - r0 * (r0 + 1) / 2;
        const int i1 = r0 + 1;
        const double* src =
            d_out + (static_cast<std::size_t>(i1) * n_bra_sz +
                     static_cast<std::size_t>(i2)) *
                        slab_elems;
        double* dst =
            d_out + (static_cast<std::size_t>(i2) * n_bra_sz +
                     static_cast<std::size_t>(i1)) *
                        slab_elems;
        for (std::size_t k = elem0; k < slab_elems; k += elem_step) {
            dst[k] = src[k];
        }
    }
}

// Stage 4 permute kernel: `W[(p * k_rs + rs) * q_len + q]` ->
// `d_out[(((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s)]`.
__global__ void eri4c_stage4_permute_kernel(
    const double* __restrict__ W_in,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* __restrict__ d_out)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t total = p_len * q_len * k_rs;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const std::size_t rs = idx % k_rs;
    const std::size_t pq = idx / k_rs;
    const std::size_t q = pq % q_len;
    const std::size_t p = pq / q_len;
    const std::size_t r = rs / s_len;
    const std::size_t s = rs % s_len;
    const std::size_t dst_idx =
        (((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s);
    d_out[dst_idx] = W_in[(p * k_rs + rs) * q_len + q];
}

}  // namespace

void rys_or_general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller =
        out_is_device ? "libaoint::gpu::compute4c_block_device" : "libaoint::gpu::compute4c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(std::string(caller) + ": deriv_order must be 0, 1, or 2");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t n1 = bra_basis.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = bra_basis.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ket_basis.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n4 = ket_basis.shell_range_nbf(s4_begin, s4_end);
    const std::size_t nsets = ev.nshellsets();

    const std::size_t n34 = checked_mul_size(n3, n4, caller);
    const std::size_t n234 = checked_mul_size(n2, n34, caller);
    const std::size_t vol = checked_mul_size(n1, n234, caller);
    const std::size_t total_elems = checked_mul_size(nsets, vol, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        general_compute4c_block_gpu(
            ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
            out_or_d_out, out_is_device, ws, cutoff);
        return;
    }

    auto zero_output = [&]() {
        if (out_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
    };

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        zero_output();
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const bool same_ctx =
        bra_basis.same_shells(ket_basis) &&
        (bra_basis.shell2atom() == ket_basis.shell2atom());
    const SchwarzBounds* sb = ev.schwarz_bounds();

    auto& bra_cache = ws_impl.basis_cache;
    bra_cache.prepare(
        bra_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        same_ctx ? sb : nullptr,
        /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, deriv);

    auto& ket_cache = same_ctx ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_ctx) {
        ket_cache.prepare(
            ket_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            nullptr,
            /*want_auto_schwarz=*/false,
            rsh_full, rsh_erf, rsh_omega,
            stream, deriv);
    }

    const auto& b_shells = bra_basis.shells();
    const auto& k_shells = ket_basis.shells();
    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf1_base = b_sh2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = b_sh2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = k_sh2bf[static_cast<std::size_t>(s3_begin)];
    const std::size_t bf4_base = k_sh2bf[static_cast<std::size_t>(s4_begin)];

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    if (deriv == 0) {
        // Fast O(N_bra^2 + N_ket^2) bucketed candidate setup + 2D device-screened
        // tiled AO-Hermite / low-L kernels (eliminates O(N_bra^2 * N_ket^2) host loop!).
        const bool has_sb_d0 = (eff_cutoff > 0.0 && sb != nullptr);
        const GpuD0ScreenMode scr_mode =
            has_sb_d0 ? GpuD0ScreenMode::schwarz
                      : (use_ln_scr ? GpuD0ScreenMode::ln_est : GpuD0ScreenMode::none);
        const double scr_thresh =
            has_sb_d0 ? eff_cutoff : (use_ln_scr ? ln_cut : 0.0);

        auto shell_axis_mode = [](const Shell& sh, const DeviceBasisCache& cache) noexcept {
            const int l = sh.contr[0].l;
            if (l <= 0) return GpuAxisMode::xl_cartesian;
            if (sh.contr[0].pure) {
                return cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                                 : GpuAxisMode::pure_standard;
            }
            return (cache.cached_cart_norm == CartesianShellNormalization::uniform)
                       ? GpuAxisMode::uniform_cartesian
                       : GpuAxisMode::xl_cartesian;
        };

        struct PairBucketInfo4c {
            int l1 = 0;
            GpuAxisMode m1 = GpuAxisMode::xl_cartesian;
            int l2 = 0;
            GpuAxisMode m2 = GpuAxisMode::xl_cartesian;
            int l_sum = 0;
            int dim_pair = 1;
            int ncart_pair = 1;
            int prod_l1 = 1;
            int offset = 0;
            int count = 0;
            int max_nprim = 0;
            double max_scr = 0.0;
            double avg_nprim = 1.0;
        };

        auto eri_nprim_tier = [](int np) noexcept -> int {
            if (np <= 1) return 0;
            if (np <= 2) return 1;
            if (np <= 4) return 2;
            if (np <= 8) return 3;
            if (np <= 16) return 4;
            if (np <= 32) return 5;
            return 6;
        };

        const bool will_single_pass =
            out_is_device || (total_elems <= kMaxEri4cDeviceDoubles);
        const bool post_sym_bra =
            will_single_pass && (nsets == 1u) &&
            (s1_begin == s2_begin) && (s1_end == s2_end) &&
            (n1 == n2) && (n1 >= 24u) &&
            (total_elems >= (1u << 20));
        const bool post_sym_ket =
            post_sym_bra &&
            (s3_begin == s4_begin) && (s3_end == s4_end) &&
            (n3 == n4) && (n3 >= 24u);

        auto build_pair_buckets_4c = [&](int r1_beg,
                                         int r1_end,
                                         int r2_beg,
                                         int r2_end,
                                         std::size_t bf_r1_base,
                                         std::size_t bf_r2_base,
                                         bool suppress_rev_ori,
                                         const std::vector<Shell>& shells_vec,
                                         const std::vector<std::size_t>& sh2bf_vec,
                                         const DeviceBasisCache& pcache,
                                         std::vector<PairBucketInfo4c>& out_bkts,
                                         std::vector<Eri4cPairCandD0>& out_cands) {
            out_bkts.clear();
            out_cands.clear();
            std::array<int, 784> counts{};
            counts.fill(0);
            std::vector<int> non_empty_ids;
            non_empty_ids.reserve(32);

            struct TaggedCand {
                int b_id = 0;
                Eri4cPairCandD0 cand{};
            };
            std::vector<TaggedCand> tagged;
            const int p_min = std::min(r1_beg, r2_beg);
            const int p_max = std::max(r1_end, r2_end);
            const auto* host_pairs = pcache.host_shell_pairs.data();
            tagged.reserve(
                static_cast<std::size_t>(p_max - p_min) *
                static_cast<std::size_t>(p_max - p_min + 1) / 2u);

            for (int p = p_min; p < p_max; ++p) {
                for (int q = p_min; q <= p; ++q) {
                    const bool fwd =
                        (p >= r1_beg && p < r1_end) && (q >= r2_beg && q < r2_end);
                    const bool rev = (p != q) &&
                        (q >= r1_beg && q < r1_end) && (p >= r2_beg && p < r2_end);
                    if (!fwd && !rev) continue;

                    const std::size_t tri =
                        static_cast<std::size_t>(p) * static_cast<std::size_t>(p + 1) / 2u +
                        static_cast<std::size_t>(q);
                    const int p_idx = pcache.host_tri_to_pair_idx[tri];
                    if (p_idx < 0) continue;

                    double sv = 0.0;
                    if (has_sb_d0) {
                        sv = sb->schwarz_norm(p, q);
                        if (!(sv * abs_ps > 0.0)) continue;
                    } else if (use_ln_scr) {
                        sv = estimate_pair_ln_scr(
                            shells_vec[static_cast<std::size_t>(p)],
                            shells_vec[static_cast<std::size_t>(q)],
                            scr_method);
                        if (sv < ln_cut) continue;
                    }

                    Eri4cPairCandD0 c{};
                    c.pair_idx = p_idx;
                    c.scr_val = sv;
                    if (fwd) {
                        c.r_first[c.n_ori] = static_cast<int>(
                            sh2bf_vec[static_cast<std::size_t>(p)] - bf_r1_base);
                        c.r_second[c.n_ori] = static_cast<int>(
                            sh2bf_vec[static_cast<std::size_t>(q)] - bf_r2_base);
                        c.swap_flag[c.n_ori] = 0u;
                        ++c.n_ori;
                    }
                    if (rev && !suppress_rev_ori) {
                        c.r_first[c.n_ori] = static_cast<int>(
                            sh2bf_vec[static_cast<std::size_t>(q)] - bf_r1_base);
                        c.r_second[c.n_ori] = static_cast<int>(
                            sh2bf_vec[static_cast<std::size_t>(p)] - bf_r2_base);
                        c.swap_flag[c.n_ori] = 1u;
                        ++c.n_ori;
                    }

                    const Shell& sh1 = shells_vec[static_cast<std::size_t>(p)];
                    const Shell& sh2 = shells_vec[static_cast<std::size_t>(q)];
                    const int l1 = sh1.contr[0].l;
                    const int l2 = sh2.contr[0].l;
                    const GpuAxisMode m1 = shell_axis_mode(sh1, pcache);
                    const GpuAxisMode m2 = shell_axis_mode(sh2, pcache);
                    const int b_id = (l1 * 4 + static_cast<int>(m1)) * 28 +
                                     (l2 * 4 + static_cast<int>(m2));
                    if (counts[static_cast<std::size_t>(b_id)]++ == 0) {
                        non_empty_ids.push_back(b_id);
                    }
                    tagged.push_back(TaggedCand{b_id, c});
                }
            }

            if (non_empty_ids.empty()) return;
            std::sort(non_empty_ids.begin(), non_empty_ids.end());

            std::array<int, 784> offsets{};
            int total_cands = 0;
            for (const int b_id : non_empty_ids) {
                offsets[static_cast<std::size_t>(b_id)] = total_cands;
                total_cands += counts[static_cast<std::size_t>(b_id)];
            }
            std::array<int, 784> write_pos = offsets;
            std::vector<Eri4cPairCandD0> grouped(static_cast<std::size_t>(total_cands));
            for (const auto& tc : tagged) {
                grouped[static_cast<std::size_t>(write_pos[static_cast<std::size_t>(tc.b_id)]++)] =
                    tc.cand;
            }

            out_bkts.reserve(non_empty_ids.size() * 2u);
            out_cands.reserve(static_cast<std::size_t>(total_cands));

            for (const int b_id : non_empty_ids) {
                const std::size_t g_beg =
                    static_cast<std::size_t>(offsets[static_cast<std::size_t>(b_id)]);
                const std::size_t g_cnt =
                    static_cast<std::size_t>(counts[static_cast<std::size_t>(b_id)]);
                auto sub_beg_it = grouped.begin() + static_cast<std::ptrdiff_t>(g_beg);
                auto sub_end_it = sub_beg_it + static_cast<std::ptrdiff_t>(g_cnt);
                if (g_cnt > 1u) {
                    if (scr_mode != GpuD0ScreenMode::none) {
                        std::stable_sort(
                            sub_beg_it, sub_end_it,
                            [&](const Eri4cPairCandD0& a, const Eri4cPairCandD0& b) noexcept {
                                const int ta = eri_nprim_tier(host_pairs[a.pair_idx].nprim_pairs);
                                const int tb = eri_nprim_tier(host_pairs[b.pair_idx].nprim_pairs);
                                if (ta != tb) return ta < tb;
                                return a.scr_val > b.scr_val;
                            });
                    } else {
                        std::stable_sort(
                            sub_beg_it, sub_end_it,
                            [&](const Eri4cPairCandD0& a, const Eri4cPairCandD0& b) noexcept {
                                return host_pairs[a.pair_idx].nprim_pairs <
                                       host_pairs[b.pair_idx].nprim_pairs;
                            });
                    }
                }

                const int key1 = b_id / 28;
                const int key2 = b_id % 28;
                const int l1 = key1 / 4;
                const auto m1 = static_cast<GpuAxisMode>(key1 % 4);
                const int l2 = key2 / 4;
                const auto m2 = static_cast<GpuAxisMode>(key2 % 4);
                const int dim_p = gpu_axis_output_dim(l1, m1) * gpu_axis_output_dim(l2, m2);
                const int ncart_p = gpu_ncart(l1) * gpu_ncart(l2);
                const int prod_p = (l1 + 1) * (l2 + 1);

                auto emit_slice = [&](std::size_t s0, std::size_t s1) {
                    if (s0 >= s1) return;
                    PairBucketInfo4c info{};
                    info.l1 = l1;
                    info.m1 = m1;
                    info.l2 = l2;
                    info.m2 = m2;
                    info.l_sum = l1 + l2;
                    info.dim_pair = dim_p;
                    info.ncart_pair = ncart_p;
                    info.prod_l1 = prod_p;
                    info.offset = static_cast<int>(out_cands.size());
                    info.count = static_cast<int>(s1 - s0);
                    int max_np = 0;
                    double max_sv = 0.0;
                    std::size_t sum_np = 0u;
                    for (std::size_t idx = s0; idx < s1; ++idx) {
                        const auto& item = grouped[g_beg + idx];
                        const int np = host_pairs[item.pair_idx].nprim_pairs;
                        if (np > max_np) max_np = np;
                        if (item.scr_val > max_sv) max_sv = item.scr_val;
                        sum_np += static_cast<std::size_t>(np);
                    }
                    info.max_nprim = max_np;
                    info.max_scr = max_sv;
                    info.avg_nprim =
                        static_cast<double>(sum_np) / static_cast<double>(s1 - s0);
                    out_cands.insert(
                        out_cands.end(),
                        grouped.begin() + static_cast<std::ptrdiff_t>(g_beg + s0),
                        grouped.begin() + static_cast<std::ptrdiff_t>(g_beg + s1));
                    out_bkts.push_back(info);
                };

                if (g_cnt >= 16u) {
                    const int max_tail_np =
                        host_pairs[grouped[g_beg + g_cnt - 1u].pair_idx].nprim_pairs;
                    if (l1 + l2 >= 1 && max_tail_np > 2) {
                        std::size_t cut2 = 0;
                        while (cut2 < g_cnt &&
                               host_pairs[grouped[g_beg + cut2].pair_idx].nprim_pairs <= 2) {
                            ++cut2;
                        }
                        if (cut2 >= 8u && (g_cnt - cut2) >= 4u) {
                            emit_slice(0u, cut2);
                            emit_slice(cut2, g_cnt);
                        } else {
                            emit_slice(0u, g_cnt);
                        }
                    } else if (max_tail_np >= 12) {
                        std::size_t cut4 = 0;
                        while (cut4 < g_cnt &&
                               host_pairs[grouped[g_beg + cut4].pair_idx].nprim_pairs <= 4) {
                            ++cut4;
                        }
                        if (cut4 >= 12u && (g_cnt - cut4) >= 4u) {
                            emit_slice(0u, cut4);
                            emit_slice(cut4, g_cnt);
                        } else {
                            emit_slice(0u, g_cnt);
                        }
                    } else {
                        emit_slice(0u, g_cnt);
                    }
                } else {
                    emit_slice(0u, g_cnt);
                }
            }
        };

        std::vector<PairBucketInfo4c> active_ket_bkts;
        std::vector<Eri4cPairCandD0> flat_ket_cands;
        build_pair_buckets_4c(
            s3_begin, s3_end, s4_begin, s4_end,
            bf3_base, bf4_base, post_sym_ket, k_shells, k_sh2bf, ket_cache,
            active_ket_bkts, flat_ket_cands);

        if (active_ket_bkts.empty()) {
            zero_output();
            return;
        }

        const unsigned int max_high_l_blocks = static_cast<unsigned int>(
            std::max(1, 16 * ws_impl.multi_processor_count));
        const GpuMathTablesView tables_view = *ws_impl.tables;

        int cur_s1 = s1_begin;
        while (cur_s1 < s1_end) {
            int next_s1 = cur_s1;
            std::size_t chunk_n1 = 0;
            if (out_is_device) {
                next_s1 = s1_end;
                chunk_n1 = n1;
            } else {
                while (next_s1 < s1_end) {
                    const std::size_t sh_sz = bra_basis.shell_size(next_s1);
                    const std::size_t cand_n1 = chunk_n1 + sh_sz;
                    const std::size_t cand_total = cand_n1 * n234 * nsets;
                    if (next_s1 > cur_s1 && cand_total > kMaxEri4cDeviceDoubles) {
                        break;
                    }
                    chunk_n1 = cand_n1;
                    ++next_s1;
                }
            }

            const bool single_pass = (cur_s1 == s1_begin && next_s1 == s1_end);
            const std::size_t bf1_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_s1)];
            const std::size_t chunk_vol = chunk_n1 * n234;
            const std::size_t chunk_total = nsets * chunk_vol;

            double* d_chunk_dst = nullptr;
            if (out_is_device && single_pass) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(out_or_d_out, 0, chunk_total * sizeof(double), stream));
                d_chunk_dst = out_or_d_out;
            } else {
                ws_impl.d_df_out.zero(chunk_total, stream);
                d_chunk_dst = ws_impl.d_df_out.data();
            }

            const bool use_braket_sym =
                same_ctx && single_pass &&
                (s1_begin == s3_begin) && (s1_end == s3_end) &&
                (s2_begin == s4_begin) && (s2_end == s4_end);

            std::vector<PairBucketInfo4c> local_bra_bkts;
            std::vector<Eri4cPairCandD0> local_bra_cands;
            if (!use_braket_sym) {
                build_pair_buckets_4c(
                    cur_s1, next_s1, s2_begin, s2_end,
                    bf1_chunk_base, bf2_base, post_sym_bra && single_pass,
                    b_shells, b_sh2bf, bra_cache,
                    local_bra_bkts, local_bra_cands);
            }
            const auto& active_bra_bkts =
                use_braket_sym ? active_ket_bkts : local_bra_bkts;
            const auto& flat_bra_cands =
                use_braket_sym ? flat_ket_cands : local_bra_cands;

            if (!active_bra_bkts.empty()) {
                GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
                Eri4cPairCandD0* d_ket_cands =
                    chunk_scope.alloc<Eri4cPairCandD0>(flat_ket_cands.size());
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    d_ket_cands, flat_ket_cands.data(),
                    flat_ket_cands.size() * sizeof(Eri4cPairCandD0),
                    cudaMemcpyHostToDevice, stream));
                Eri4cPairCandD0* d_bra_cands = d_ket_cands;
                if (!use_braket_sym) {
                    d_bra_cands =
                        chunk_scope.alloc<Eri4cPairCandD0>(flat_bra_cands.size());
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        d_bra_cands, flat_bra_cands.data(),
                        flat_bra_cands.size() * sizeof(Eri4cPairCandD0),
                        cudaMemcpyHostToDevice, stream));
                }

                auto max_in_for_out = [](int dim_o) noexcept -> int {
                    if (dim_o <= 16) return 192;
                    if (dim_o <= 32) return 112;
                    if (dim_o <= 48) return 72;
                    if (dim_o <= 64) return 56;
                    return 0;
                };

                bool need_bra_e_cache = false;
                bool need_ket_e_cache = false;
                for (std::size_t bi = 0; bi < active_bra_bkts.size(); ++bi) {
                    const auto& bb = active_bra_bkts[bi];
                    const std::size_t ki_end =
                        use_braket_sym ? (bi + 1u) : active_ket_bkts.size();
                    for (std::size_t ki = 0; ki < ki_end; ++ki) {
                        const auto& kb = active_ket_bkts[ki];
                        if (!pass_d0_pair_screen_device(
                                scr_mode, bb.max_scr, kb.max_scr, abs_ps, scr_thresh)) {
                            continue;
                        }
                        const int L_tot = bb.l_sum + kb.l_sum;
                        if (L_tot >= 1 && L_tot <= 12 &&
                            bb.l1 <= 4 && bb.l2 <= 4 && kb.l1 <= 4 && kb.l2 <= 4) {
                            if (bb.l_sum > 0) need_bra_e_cache = true;
                            if (kb.l_sum > 0) need_ket_e_cache = true;
                        }
                    }
                }
                const bool have_bra_e =
                    need_bra_e_cache && bra_cache.ensure_e_tilde_cache(tables_view, stream);
                const bool have_ket_e =
                    same_ctx
                        ? (need_ket_e_cache &&
                           (have_bra_e || bra_cache.ensure_e_tilde_cache(tables_view, stream)))
                        : (need_ket_e_cache && ket_cache.ensure_e_tilde_cache(tables_view, stream));

                for (std::size_t bi = 0; bi < active_bra_bkts.size(); ++bi) {
                    const auto& bb = active_bra_bkts[bi];
                    const std::size_t ki_end =
                        use_braket_sym ? (bi + 1u) : active_ket_bkts.size();
                    for (std::size_t ki = 0; ki < ki_end; ++ki) {
                        const auto& kb = active_ket_bkts[ki];
                        if (!pass_d0_pair_screen_device(
                                scr_mode, bb.max_scr, kb.max_scr, abs_ps, scr_thresh)) {
                            continue;
                        }
                        const bool braket_sym = use_braket_sym;
                        const bool diag_sym = use_braket_sym && (bi == ki);

                        const Eri4cPairCandD0* d_bb = d_bra_cands + bb.offset;
                        const Eri4cPairCandD0* d_kb = d_ket_cands + kb.offset;
                        const int L_tot = bb.l_sum + kb.l_sum;
                        const bool all_l_le_4 =
                            (bb.l1 <= 4 && bb.l2 <= 4 && kb.l1 <= 4 && kb.l2 <= 4);
                        const int e_bra_sz = gpu_num_hermite(bb.l_sum) * bb.dim_pair;
                        const int e_ket_sz = gpu_num_hermite(kb.l_sum) * kb.dim_pair;
                        const bool has_ss_side = (bb.l_sum == 0 || kb.l_sum == 0);
                        const bool heavy_is_bra = (kb.l_sum == 0);
                        const int e_H_sz = heavy_is_bra ? e_bra_sz : e_ket_sz;
                        const int dim_H = heavy_is_bra ? bb.dim_pair : kb.dim_pair;

                        const int w_per_q_bra_out =
                            kb.dim_pair * gpu_num_hermite(bb.l_sum);
                        const int w_per_q_ket_out =
                            bb.dim_pair * gpu_num_hermite(kb.l_sum);
                        const bool can_bra_out =
                            (w_per_q_bra_out <= kEri4cMaxEPairDoubles &&
                             bb.dim_pair <= 64 &&
                             kb.dim_pair <= max_in_for_out(bb.dim_pair));
                        const bool can_ket_out =
                            (w_per_q_ket_out <= kEri4cMaxEPairDoubles &&
                             kb.dim_pair <= 64 &&
                             bb.dim_pair <= max_in_for_out(kb.dim_pair));

                        if (L_tot == 0) {
                            const dim3 block(16u, 8u);
                            const unsigned int gx =
                                static_cast<unsigned int>((kb.count + 15) / 16);
                            const unsigned int gy = std::min<unsigned int>(
                                65535u, static_cast<unsigned int>((bb.count + 7) / 8));
                            const bool pure_unit_coul =
                                (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
                            if (pure_unit_coul) {
                                eri4c_block_d0_ssss_2d_kernel<true><<<dim3(gx, gy), block, 0, stream>>>(
                                    d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
                                    scr_mode, abs_ps, scr_thresh,
                                    bra_cache.d_shell_pairs.data(),
                                    bra_cache.d_md_prim_pairs.data(),
                                    ket_cache.d_shell_pairs.data(),
                                    ket_cache.d_md_prim_pairs.data(),
                                    rsh, prescale, tables_view.boys_grid_cheb, n2, n3, n4, d_chunk_dst);
                            } else {
                                eri4c_block_d0_ssss_2d_kernel<false><<<dim3(gx, gy), block, 0, stream>>>(
                                    d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
                                    scr_mode, abs_ps, scr_thresh,
                                    bra_cache.d_shell_pairs.data(),
                                    bra_cache.d_md_prim_pairs.data(),
                                    ket_cache.d_shell_pairs.data(),
                                    ket_cache.d_md_prim_pairs.data(),
                                    rsh, prescale, tables_view.boys_grid_cheb, n2, n3, n4, d_chunk_dst);
                            }
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else if (all_l_le_4 && has_ss_side && L_tot >= 1 && L_tot <= 8 &&
                                   dim_H <= 64 && (heavy_is_bra ? have_bra_e : have_ket_e)) {
                            const auto& hb = heavy_is_bra ? bb : kb;
                            const auto& lb_info = heavy_is_bra ? kb : bb;
                            const Eri4cPairCandD0* d_hc = heavy_is_bra ? d_bb : d_kb;
                            const Eri4cPairCandD0* d_lc = heavy_is_bra ? d_kb : d_bb;
                            const auto& h_cache = heavy_is_bra ? bra_cache : ket_cache;
                            const auto& l_cache = heavy_is_bra ? ket_cache : bra_cache;
                            const int tile_light = (L_tot >= 7) ? 16 : 32;
                            const unsigned int gx = static_cast<unsigned int>(hb.count);
                            const unsigned int gy = std::min<unsigned int>(
                                65535u,
                                static_cast<unsigned int>(
                                    (lb_info.count + tile_light - 1) / tile_light));
                            const bool pure_unit_coul =
                                (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
                            auto launch_ss_stream = [&](auto ctag) {
                                constexpr bool kPure = decltype(ctag)::value;
                                auto launch_lh = [&](auto lh_tag) {
                                    constexpr int kLH = decltype(lh_tag)::value;
                                    eri4c_block_d0_hermite_ss_stream_kernel<kLH, kPure><<<
                                        dim3(gx, gy), 128u, 0, stream>>>(
                                        d_hc, hb.count, d_lc, lb_info.count,
                                        heavy_is_bra, braket_sym,
                                        hb.l1, hb.m1, hb.l2, hb.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        h_cache.d_shell_pairs.data(),
                                        h_cache.d_md_prim_pairs.data(),
                                        h_cache.d_pair_e_offsets.data(),
                                        h_cache.d_e_tilde.data(),
                                        l_cache.d_shell_pairs.data(),
                                        l_cache.d_md_prim_pairs.data(),
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
                                };
                                switch (L_tot) {
                                case 1: launch_lh(std::integral_constant<int, 1>{}); break;
                                case 2: launch_lh(std::integral_constant<int, 2>{}); break;
                                case 3: launch_lh(std::integral_constant<int, 3>{}); break;
                                case 4: launch_lh(std::integral_constant<int, 4>{}); break;
                                case 5: launch_lh(std::integral_constant<int, 5>{}); break;
                                case 6: launch_lh(std::integral_constant<int, 6>{}); break;
                                case 7: launch_lh(std::integral_constant<int, 7>{}); break;
                                default: launch_lh(std::integral_constant<int, 8>{}); break;
                                }
                            };
                            if (pure_unit_coul) {
                                launch_ss_stream(std::true_type{});
                            } else {
                                launch_ss_stream(std::false_type{});
                            }
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else if (all_l_le_4 && !has_ss_side && L_tot >= 2 && L_tot <= 4 &&
                                   have_bra_e && have_ket_e &&
                                   !(L_tot == 4 && bb.dim_pair * kb.dim_pair >= 36 &&
                                     bb.max_nprim <= 2 && kb.max_nprim <= 2 &&
                                     (can_bra_out || can_ket_out))) {
                            const bool outer_is_bra =
                                (bb.l_sum > kb.l_sum) ||
                                (bb.l_sum == kb.l_sum && bb.avg_nprim <= kb.avg_nprim);
                            const auto& ob = outer_is_bra ? bb : kb;
                            const auto& ib_info = outer_is_bra ? kb : bb;
                            const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
                            const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
                            const auto& o_cache = outer_is_bra ? bra_cache : ket_cache;
                            const auto& i_cache = outer_is_bra ? ket_cache : bra_cache;
                            const unsigned int gx =
                                static_cast<unsigned int>((ob.count + 7) / 8);
                            const unsigned int gy = std::min<unsigned int>(
                                65535u, static_cast<unsigned int>((ib_info.count + 3) / 4));
                            const bool pure_unit_coul =
                                (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
                            auto launch_low_md = [&](auto ctag) {
                                constexpr bool kPure = decltype(ctag)::value;
                                auto launch_pair = [&](auto lo_tag, auto li_tag, auto do_tag, auto di_tag) {
                                    constexpr int kLo = decltype(lo_tag)::value;
                                    constexpr int kLi = decltype(li_tag)::value;
                                    constexpr int kMaxDo = decltype(do_tag)::value;
                                    constexpr int kMaxDi = decltype(di_tag)::value;
                                    eri4c_block_d0_low_l_md_2d_kernel<
                                        kLo, kLi, kMaxDo, kMaxDi, kPure><<<
                                        dim3(gx, gy), 96u, 0, stream>>>(
                                        d_oc, ob.count, d_ic, ib_info.count,
                                        outer_is_bra, braket_sym, diag_sym,
                                        ob.l1, ob.m1, ob.l2, ob.m2,
                                        ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        o_cache.d_shell_pairs.data(),
                                        o_cache.d_md_prim_pairs.data(),
                                        o_cache.d_pair_e_offsets.data(),
                                        o_cache.d_e_tilde.data(),
                                        i_cache.d_shell_pairs.data(),
                                        i_cache.d_md_prim_pairs.data(),
                                        i_cache.d_pair_e_offsets.data(),
                                        i_cache.d_e_tilde.data(),
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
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
                        } else if (L_tot <= 4) {
                            const dim3 block(16u, 8u);
                            const unsigned int gx =
                                static_cast<unsigned int>((kb.count + 15) / 16);
                            const unsigned int gy = std::min<unsigned int>(
                                65535u, static_cast<unsigned int>((bb.count + 7) / 8));
                            if (L_tot <= 2) {
                                eri4c_block_d0_low_l_2d_kernel<9, 4, 2><<<
                                    dim3(gx, gy), block, 0, stream>>>(
                                    d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
                                    scr_mode, abs_ps, scr_thresh,
                                    bra_cache.d_shells.data(),
                                    bra_cache.d_shell_pairs.data(),
                                    bra_cache.d_prim_pairs.data(),
                                    ket_cache.d_shells.data(),
                                    ket_cache.d_shell_pairs.data(),
                                    ket_cache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
                            } else {
                                eri4c_block_d0_low_l_2d_kernel<81, 16, 3><<<
                                    dim3(gx, gy), block, 0, stream>>>(
                                    d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
                                    scr_mode, abs_ps, scr_thresh,
                                    bra_cache.d_shells.data(),
                                    bra_cache.d_shell_pairs.data(),
                                    bra_cache.d_prim_pairs.data(),
                                    ket_cache.d_shells.data(),
                                    ket_cache.d_shell_pairs.data(),
                                    ket_cache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
                            }
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else if (all_l_le_4 && has_ss_side && L_tot <= 8 && dim_H <= 64 &&
                                   e_H_sz <= kEri4cMaxEPairDoubles &&
                                   e_H_sz + gpu_num_hermite(L_tot) <= kEri4cTiledPoolDoubles) {
                            const auto& hb = heavy_is_bra ? bb : kb;
                            const auto& lb_info = heavy_is_bra ? kb : bb;
                            const Eri4cPairCandD0* d_hc = heavy_is_bra ? d_bb : d_kb;
                            const Eri4cPairCandD0* d_lc = heavy_is_bra ? d_kb : d_bb;
                            const auto& h_cache = heavy_is_bra ? bra_cache : ket_cache;
                            const auto& l_cache = heavy_is_bra ? ket_cache : bra_cache;
                            const bool h_has_e = heavy_is_bra ? have_bra_e : have_ket_e;
                            const std::int64_t* h_e_off =
                                h_has_e ? h_cache.d_pair_e_offsets.data() : nullptr;
                            const double* h_e_val =
                                h_has_e ? h_cache.d_e_tilde.data() : nullptr;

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
                                        dim3(gx, gy), kEri4cHermiteThreads, 0, stream>>>(
                                        d_hc, hb.count, d_lc, lb_info.count,
                                        tile_light, heavy_is_bra, braket_sym,
                                        hb.l1, hb.m1, hb.l2, hb.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        h_cache.d_shell_pairs.data(),
                                        h_cache.d_prim_pairs.data(),
                                        h_e_off, h_e_val,
                                        l_cache.d_shell_pairs.data(),
                                        l_cache.d_prim_pairs.data(),
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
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
                        } else if (all_l_le_4 && !has_ss_side && L_tot >= 5 && L_tot <= 12 &&
                                   have_bra_e && have_ket_e &&
                                   bb.max_nprim > 0 && kb.max_nprim > 0 &&
                                   bb.count > 0 && kb.count > 0 &&
                                   ((!can_bra_out && !can_ket_out) ||
                                    ([&]() noexcept {
                                        const int min_max_np =
                                            std::min(bb.max_nprim, kb.max_nprim);
                                        if (min_max_np > 2) return false;
                                        const std::size_t pair_prod =
                                            static_cast<std::size_t>(bb.count) *
                                            static_cast<std::size_t>(kb.count);
                                        const std::size_t inner_cols =
                                            static_cast<std::size_t>(
                                                (bb.max_nprim != kb.max_nprim)
                                                    ? ((bb.max_nprim < kb.max_nprim)
                                                           ? (kb.count * kb.dim_pair)
                                                           : (bb.count * bb.dim_pair))
                                                    : ((bb.l_sum > kb.l_sum ||
                                                        (bb.l_sum == kb.l_sum &&
                                                         bb.dim_pair >= kb.dim_pair))
                                                           ? (kb.count * kb.dim_pair)
                                                           : (bb.count * bb.dim_pair)));
                                        if (L_tot >= 10) {
                                            return pair_prod >= 16u && inner_cols >= 48u;
                                        }
                                        if (L_tot == 9) {
                                            const bool fits_onchip_l9 =
                                                (can_bra_out && bb.dim_pair <= 64 &&
                                                 2 * w_per_q_bra_out <= 2800) ||
                                                (can_ket_out && kb.dim_pair <= 64 &&
                                                 2 * w_per_q_ket_out <= 2800);
                                            return !fits_onchip_l9 &&
                                                   pair_prod >= 16u && inner_cols >= 48u;
                                        }
                                        if (L_tot == 8 && min_max_np == 1 &&
                                            bb.dim_pair >= 25 && kb.dim_pair >= 25) {
                                            return pair_prod >= 64u && inner_cols >= 200u;
                                        }
                                        return false;
                                    }()))) {
                            bool outer_is_bra = true;
                            if (bb.max_nprim != kb.max_nprim) {
                                outer_is_bra = (bb.max_nprim < kb.max_nprim);
                            } else if (bb.l_sum != kb.l_sum) {
                                outer_is_bra = (bb.l_sum > kb.l_sum);
                            } else if (bb.dim_pair != kb.dim_pair) {
                                outer_is_bra = (bb.dim_pair > kb.dim_pair);
                            } else {
                                outer_is_bra = (bb.count <= kb.count);
                            }
                            const auto& ob = outer_is_bra ? bb : kb;
                            const auto& ib_info = outer_is_bra ? kb : bb;
                            const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
                            const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
                            const auto& o_cache = outer_is_bra ? bra_cache : ket_cache;
                            const auto& i_cache = outer_is_bra ? ket_cache : bra_cache;
                            eval_eri4c_d0_batched_gemm_2pass(
                                ws_impl.scratch_arena, stream,
                                d_oc, ob.count, ob.max_nprim,
                                ob.l1, ob.m1, ob.l2, ob.m2, ob.dim_pair,
                                d_ic, ib_info.count,
                                ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2, ib_info.dim_pair,
                                outer_is_bra, braket_sym, diag_sym,
                                scr_mode, abs_ps, scr_thresh,
                                o_cache, o_cache.d_pair_e_offsets.data(), o_cache.d_e_tilde.data(),
                                i_cache, i_cache.d_pair_e_offsets.data(), i_cache.d_e_tilde.data(),
                                rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
                        } else if (all_l_le_4 && !has_ss_side && L_tot <= 12 &&
                                   (can_bra_out || can_ket_out)) {
                            const int multi_w_cap = (L_tot <= 6) ? 2400 : 2000;
                            const int mid_w_cap =
                                (L_tot <= 6)
                                    ? 1120
                                    : ((L_tot == 7) ? 1320
                                                    : ((L_tot == 8) ? 1760
                                                                    : ((L_tot == 9) ? 2800 : 0)));
                            auto pick_multi_to = [&](int dim_o, int dim_i, int wpq, int cnt_o) noexcept -> int {
                                if (!have_bra_e || !have_ket_e || L_tot < 4 || L_tot > 8) return 0;
                                if (cnt_o < 2 || dim_i > 64 || wpq <= 0) return 0;
                                if (dim_o <= 4 && 8 * wpq <= multi_w_cap) return 8;
                                if (dim_o <= 8 && 4 * wpq <= multi_w_cap) return 4;
                                if (dim_o <= 16 && 2 * wpq <= multi_w_cap) return 2;
                                return 0;
                            };
                            const int multi_to_bra = pick_multi_to(
                                bb.dim_pair, kb.dim_pair, w_per_q_bra_out, bb.count);
                            const int multi_to_ket = pick_multi_to(
                                kb.dim_pair, bb.dim_pair, w_per_q_ket_out, kb.count);
                            const bool bra_fits_mid =
                                can_bra_out && L_tot <= 9 && bb.dim_pair <= 64 &&
                                (2 * w_per_q_bra_out <= mid_w_cap);
                            const bool ket_fits_mid =
                                can_ket_out && L_tot <= 9 && kb.dim_pair <= 64 &&
                                (2 * w_per_q_ket_out <= mid_w_cap);

                            bool outer_is_bra = true;
                            int chosen_multi_to = 0;
                            if (multi_to_bra > 0 || multi_to_ket > 0) {
                                if (multi_to_bra > 0 && multi_to_ket > 0) {
                                    if (bb.avg_nprim * 1.5 <= kb.avg_nprim) {
                                        outer_is_bra = true;
                                    } else if (kb.avg_nprim * 1.5 <= bb.avg_nprim) {
                                        outer_is_bra = false;
                                    } else if (multi_to_bra != multi_to_ket) {
                                        outer_is_bra = (multi_to_bra > multi_to_ket);
                                    } else {
                                        outer_is_bra = (w_per_q_bra_out <= w_per_q_ket_out);
                                    }
                                    chosen_multi_to = outer_is_bra ? multi_to_bra : multi_to_ket;
                                } else if (multi_to_bra > 0) {
                                    if (kb.avg_nprim * 1.5 <= bb.avg_nprim && ket_fits_mid) {
                                        outer_is_bra = false;
                                    } else {
                                        outer_is_bra = true;
                                        chosen_multi_to = multi_to_bra;
                                    }
                                } else {
                                    if (bb.avg_nprim * 1.5 <= kb.avg_nprim && bra_fits_mid) {
                                        outer_is_bra = true;
                                    } else {
                                        outer_is_bra = false;
                                        chosen_multi_to = multi_to_ket;
                                    }
                                }
                            } else if (can_bra_out && can_ket_out) {
                                if (bra_fits_mid != ket_fits_mid) {
                                    outer_is_bra = bra_fits_mid;
                                } else if (bb.avg_nprim != kb.avg_nprim) {
                                    outer_is_bra = (bb.avg_nprim < kb.avg_nprim);
                                } else {
                                    outer_is_bra = (w_per_q_bra_out <= w_per_q_ket_out);
                                }
                            } else {
                                outer_is_bra = can_bra_out;
                            }

                            const auto& ob = outer_is_bra ? bb : kb;
                            const auto& ib_info = outer_is_bra ? kb : bb;
                            const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
                            const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
                            const auto& o_cache = outer_is_bra ? bra_cache : ket_cache;
                            const auto& i_cache = outer_is_bra ? ket_cache : bra_cache;
                            const bool o_has_e = outer_is_bra ? have_bra_e : have_ket_e;
                            const bool i_has_e = outer_is_bra ? have_ket_e : have_bra_e;
                            const std::int64_t* o_e_off =
                                o_has_e ? o_cache.d_pair_e_offsets.data() : nullptr;
                            const double* o_e_val =
                                o_has_e ? o_cache.d_e_tilde.data() : nullptr;
                            const std::int64_t* i_e_off =
                                i_has_e ? i_cache.d_pair_e_offsets.data() : nullptr;
                            const double* i_e_val =
                                i_has_e ? i_cache.d_e_tilde.data() : nullptr;
                            const int w_per_q =
                                outer_is_bra ? w_per_q_bra_out : w_per_q_ket_out;

                            const bool use_mid_cached =
                                (chosen_multi_to == 0 &&
                                 o_has_e && i_has_e && L_tot <= 9 && ob.dim_pair <= 64 &&
                                 2 * w_per_q <= mid_w_cap);

                            if (chosen_multi_to > 0) {
                                const bool pure_unit_coul =
                                    (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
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
                                        static_cast<unsigned int>(
                                            (ib_info.count + tile_in - 1) / tile_in));
                                    eri4c_block_d0_hermite_multi_out_kernel<kPure, kMaxLT, kTO, kMC><<<
                                        dim3(gx, gy), kEri4cHermiteThreads, 0, stream>>>(
                                        d_oc, ob.count, d_ic, ib_info.count, tile_in,
                                        outer_is_bra, braket_sym, diag_sym,
                                        ob.l1, ob.m1, ob.l2, ob.m2,
                                        ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        o_cache.d_shell_pairs.data(),
                                        o_cache.d_md_prim_pairs.data(),
                                        o_e_off, o_e_val,
                                        i_cache.d_shell_pairs.data(),
                                        i_cache.d_md_prim_pairs.data(),
                                        i_e_off, i_e_val,
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
                                };
                                auto pick_multi_mc = [&](auto ctag, auto lmax_tag, auto to_tag) {
                                    constexpr int kTO = decltype(to_tag)::value;
                                    constexpr int kWPool = (decltype(lmax_tag)::value <= 6) ? 2400 : 2000;
                                    const int max_ti_w = std::max(1, kWPool / std::max(1, kTO * w_per_q));
                                    const int max_cols = max_ti_w * ib_info.dim_pair;
                                    if (max_cols <= 32) {
                                        launch_multi(ctag, lmax_tag, to_tag, std::integral_constant<int, 2>{});
                                    } else if (max_cols <= 64 || kTO > 2) {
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
                                auto pick_multi_l = [&](auto ctag) {
                                    if (L_tot <= 6) {
                                        pick_multi_to_disp(ctag, std::integral_constant<int, 6>{});
                                    } else {
                                        pick_multi_to_disp(ctag, std::integral_constant<int, 8>{});
                                    }
                                };
                                if (pure_unit_coul) {
                                    pick_multi_l(std::true_type{});
                                } else {
                                    pick_multi_l(std::false_type{});
                                }
                            } else if (use_mid_cached) {
                                const bool pure_unit_coul =
                                    (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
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
                                        static_cast<unsigned int>(
                                            (ib_info.count + tile_in - 1) / tile_in));
                                    eri4c_block_d0_hermite_mid_cached_kernel<
                                        kPure, kMaxLT, kNty, kNtx, kMR, kMC><<<
                                        dim3(gx, gy), kEri4cHermiteThreads, 0, stream>>>(
                                        d_oc, ob.count, d_ic, ib_info.count, tile_in,
                                        outer_is_bra, braket_sym, diag_sym,
                                        ob.l1, ob.m1, ob.l2, ob.m2,
                                        ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        o_cache.d_shell_pairs.data(),
                                        o_cache.d_md_prim_pairs.data(),
                                        o_e_off, o_e_val,
                                        i_cache.d_shell_pairs.data(),
                                        i_cache.d_md_prim_pairs.data(),
                                        i_e_off, i_e_val,
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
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
                                auto pick_mid_l = [&](auto ctag) {
                                    if (L_tot <= 6) {
                                        pick_mid_shape(ctag, std::integral_constant<int, 6>{});
                                    } else if (L_tot == 7) {
                                        pick_mid_shape(ctag, std::integral_constant<int, 7>{});
                                    } else if (L_tot == 8) {
                                        pick_mid_shape(ctag, std::integral_constant<int, 8>{});
                                    } else {
                                        pick_mid_shape(ctag, std::integral_constant<int, 9>{});
                                    }
                                };
                                if (pure_unit_coul) {
                                    pick_mid_l(std::true_type{});
                                } else {
                                    pick_mid_l(std::false_type{});
                                }
                            } else {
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
                                        static_cast<unsigned int>(
                                            (ib_info.count + tile_in - 1) / tile_in));
                                    eri4c_block_d0_hermite_large_quartet_kernel<kNty, kNtx, kMR, kMC><<<
                                        dim3(gx, gy), kEri4cHermiteThreads, 0, stream>>>(
                                        d_oc, ob.count, d_ic, ib_info.count, tile_in,
                                        outer_is_bra, braket_sym, diag_sym,
                                        ob.l1, ob.m1, ob.l2, ob.m2,
                                        ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2,
                                        scr_mode, abs_ps, scr_thresh,
                                        o_cache.d_shell_pairs.data(),
                                        o_cache.d_prim_pairs.data(),
                                        o_e_off, o_e_val,
                                        i_cache.d_shell_pairs.data(),
                                        i_cache.d_prim_pairs.data(),
                                        i_e_off, i_e_val,
                                        rsh, prescale, tables_view, n2, n3, n4, d_chunk_dst);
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
                            }
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else {
                            const std::size_t n_pairs =
                                static_cast<std::size_t>(bb.count) *
                                static_cast<std::size_t>(kb.count);
                            const std::size_t stride = static_cast<std::size_t>(
                                std::max(1, bb.ncart_pair * kb.ncart_pair));
                            const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                                std::max<std::size_t>(
                                    1u, kMaxEri4cDeviceDoubles / (2u * stride)));
                            const unsigned int grid = std::min({
                                static_cast<unsigned int>(
                                    std::min<std::size_t>(n_pairs, max_high_l_blocks)),
                                max_high_l_blocks,
                                mem_cap_blocks});

                            ws_impl.d_block_cart_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride, stream);
                            ws_impl.d_block_xform_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride, stream);
                            if (bb.prod_l1 * kb.prod_l1 > kEri4cD0SharedVrrMaxAxis) {
                                ws_impl.d_block_vrr_scratch.ensure(
                                    static_cast<std::size_t>(grid) * 3u * 2401u, stream);
                            }

                            eri4c_block_d0_high_l_2d_kernel<<<
                                grid, kEri4cTier2Threads, 0, stream>>>(
                                d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
                                scr_mode, abs_ps, scr_thresh,
                                bra_cache.d_shells.data(),
                                bra_cache.d_shell_pairs.data(),
                                bra_cache.d_prim_pairs.data(),
                                ket_cache.d_shells.data(),
                                ket_cache.d_shell_pairs.data(),
                                ket_cache.d_prim_pairs.data(),
                                rsh, prescale, tables_view, n2, n3, n4, stride,
                                ws_impl.d_block_cart_scratch.data(),
                                ws_impl.d_block_xform_scratch.data(),
                                ws_impl.d_block_vrr_scratch.data(),
                                d_chunk_dst);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }

                if (post_sym_ket && single_pass) {
                    const int n_b1_i = static_cast<int>(chunk_n1);
                    const int n_b2_i = static_cast<int>(n2);
                    const int n_k_i = static_cast<int>(n3);
                    const int n_ket_tiles = (n_k_i + 31) / 32;
                    const unsigned int n_tri_tiles =
                        static_cast<unsigned int>(n_ket_tiles * (n_ket_tiles + 1) / 2);
                    const int n_planes = post_sym_bra
                        ? (n_b1_i * (n_b1_i + 1) / 2)
                        : (n_b1_i * n_b2_i);
                    const unsigned int gy_sym = std::min<unsigned int>(
                        65535u, static_cast<unsigned int>(std::max(0, n_planes)));
                    if (n_tri_tiles > 0u && gy_sym > 0u) {
                        eri4c_symmetrize_ket_planes_kernel<<<
                            dim3(n_tri_tiles, gy_sym), dim3(32u, 8u), 0, stream>>>(
                            d_chunk_dst, n_b1_i, n_b2_i, n_k_i, n_ket_tiles, post_sym_bra);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }

                if (post_sym_bra && single_pass) {
                    const int n_b_i = static_cast<int>(chunk_n1);
                    const int n_strict = (n_b_i * (n_b_i - 1)) / 2;
                    if (n_strict > 0 && n34 > 0u) {
                        const unsigned int gx_sym = std::min<unsigned int>(
                            1024u, static_cast<unsigned int>((n34 + 255u) / 256u));
                        const unsigned int gy_sym = std::min<unsigned int>(
                            65535u, static_cast<unsigned int>(n_strict));
                        eri4c_symmetrize_bra_slabs_kernel<<<
                            dim3(gx_sym, gy_sym), 256u, 0, stream>>>(
                            d_chunk_dst, n_b_i, n34);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }

            const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n234;
            if (out_is_device) {
                if (!single_pass) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + r1_dst_off,
                        d_chunk_dst,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToDevice,
                        stream));
                }
            } else {
                if (single_pass) {
                    ws_impl.d_df_out.download(out_or_d_out, chunk_total, stream);
                } else {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + r1_dst_off,
                        d_chunk_dst,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            cur_s1 = next_s1;
        }
        return;
    }

    struct KetCand {
        int p_ket = 0;
        int q_ket = 0;
        int pair_idx = 0;
        int l_sum = 0;
        int ncart2 = 0;
        int n_ori = 0;
        int r3[2]{0, 0};
        int r4[2]{0, 0};
        std::uint8_t swap_ket[2]{0, 0};
        double ln_est = 0.0;
    };

    std::vector<KetCand> ket_cands;
    {
        const int k_min = std::min(s3_begin, s4_begin);
        const int k_max = std::max(s3_end, s4_end);
        for (int pk = k_min; pk < k_max; ++pk) {
            for (int qk = k_min; qk <= pk; ++qk) {
                const bool fwd =
                    (pk >= s3_begin && pk < s3_end) && (qk >= s4_begin && qk < s4_end);
                const bool rev = (pk != qk) &&
                    (qk >= s3_begin && qk < s3_end) && (pk >= s4_begin && pk < s4_end);
                if (!fwd && !rev) continue;

                const std::size_t tri =
                    static_cast<std::size_t>(pk) * static_cast<std::size_t>(pk + 1) / 2u +
                    static_cast<std::size_t>(qk);
                const int kp_idx = ket_cache.host_tri_to_pair_idx[tri];
                if (kp_idx < 0) continue;

                double ke = 0.0;
                if (use_ln_scr) {
                    ke = estimate_pair_ln_scr(
                        k_shells[static_cast<std::size_t>(pk)],
                        k_shells[static_cast<std::size_t>(qk)],
                        scr_method);
                    if (ke < ln_cut) continue;
                }

                const int lc = k_shells[static_cast<std::size_t>(pk)].contr[0].l;
                const int ld = k_shells[static_cast<std::size_t>(qk)].contr[0].l;

                KetCand kc{};
                kc.p_ket = pk;
                kc.q_ket = qk;
                kc.pair_idx = kp_idx;
                kc.l_sum = lc + ld;
                kc.ncart2 = gpu_ncart(lc) * gpu_ncart(ld);
                kc.ln_est = ke;
                if (fwd) {
                    kc.r3[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(pk)] - bf3_base);
                    kc.r4[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(qk)] - bf4_base);
                    kc.swap_ket[kc.n_ori] = 0u;
                    ++kc.n_ori;
                }
                if (rev) {
                    kc.r3[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(qk)] - bf3_base);
                    kc.r4[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(pk)] - bf4_base);
                    kc.swap_ket[kc.n_ori] = 2u;  // bit 1 = swap_ket
                    ++kc.n_ori;
                }
                ket_cands.push_back(kc);
            }
        }
    }

    if (ket_cands.empty()) {
        zero_output();
        return;
    }

    const int tier1_limit = (deriv == 0) ? 4 : ((deriv == 1) ? 2 : 1);
    const std::size_t n_kept_sets = (deriv == 0) ? 1u : ((deriv == 1) ? 9u : 45u);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<Eri4cBlockTask> tier1_tasks;
    std::vector<Eri4cBlockTask> tier2_tasks;
    std::vector<Eri4cBlockTask> all_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = cur_s1;
        std::size_t chunk_n1 = 0;
        while (next_s1 < s1_end) {
            const std::size_t sh_sz = bra_basis.shell_size(next_s1);
            const std::size_t cand_n1 = chunk_n1 + sh_sz;
            const std::size_t cand_total = cand_n1 * n234 * nsets;
            if (next_s1 > cur_s1 && cand_total > kMaxEri4cDeviceDoubles) {
                break;
            }
            chunk_n1 = cand_n1;
            ++next_s1;
        }

        const bool single_pass = (cur_s1 == s1_begin && next_s1 == s1_end);
        const std::size_t bf1_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_s1)];
        const std::size_t chunk_vol = chunk_n1 * n234;
        const std::size_t chunk_total = nsets * chunk_vol;

        tier1_tasks.clear();
        tier2_tasks.clear();
        int max_tier2_ncart4 = 0;
        bool need_global_vrr = false;

        const int b_min = std::min(cur_s1, s2_begin);
        const int b_max = std::max(next_s1, s2_end);
        for (int pb = b_min; pb < b_max; ++pb) {
            for (int qb = b_min; qb <= pb; ++qb) {
                const bool fwd_b =
                    (pb >= cur_s1 && pb < next_s1) && (qb >= s2_begin && qb < s2_end);
                const bool rev_b = (pb != qb) &&
                    (qb >= cur_s1 && qb < next_s1) && (pb >= s2_begin && pb < s2_end);
                if (!fwd_b && !rev_b) continue;

                const std::size_t tri =
                    static_cast<std::size_t>(pb) * static_cast<std::size_t>(pb + 1) / 2u +
                    static_cast<std::size_t>(qb);
                const int bp_idx = bra_cache.host_tri_to_pair_idx[tri];
                if (bp_idx < 0) continue;

                double be = 0.0;
                if (use_ln_scr) {
                    be = estimate_pair_ln_scr(
                        b_shells[static_cast<std::size_t>(pb)],
                        b_shells[static_cast<std::size_t>(qb)],
                        scr_method);
                    if (be < ln_cut) continue;
                }

                int n_bra_ori = 0;
                int br1[2]{0, 0};
                int br2[2]{0, 0};
                std::uint8_t bswap[2]{0, 0};
                if (fwd_b) {
                    br1[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(pb)] - bf1_chunk_base);
                    br2[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(qb)] - bf2_base);
                    bswap[n_bra_ori] = 0u;
                    ++n_bra_ori;
                }
                if (rev_b) {
                    br1[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(qb)] - bf1_chunk_base);
                    br2[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(pb)] - bf2_base);
                    bswap[n_bra_ori] = 1u;  // bit 0 = swap_bra
                    ++n_bra_ori;
                }

                const int la = b_shells[static_cast<std::size_t>(pb)].contr[0].l;
                const int lb = b_shells[static_cast<std::size_t>(qb)].contr[0].l;
                const int l_bra = la + lb;
                const int ncart_bra = gpu_ncart(la) * gpu_ncart(lb);

                for (const KetCand& kc : ket_cands) {
                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr) {
                            bool ok = true;
                            if (deriv == 0) {
                                ok = (sb->quartet_bound_d0(pb, qb, kc.p_ket, kc.q_ket) * abs_ps >=
                                      eff_cutoff);
                            } else if (deriv == 1 && sb->has_deriv1()) {
                                ok = (sb->max_quartet_bound_d1(pb, qb, kc.p_ket, kc.q_ket) *
                                          abs_ps >=
                                      eff_cutoff);
                            } else if (deriv == 2 && sb->has_deriv2()) {
                                ok = (sb->max_quartet_bound_d2(pb, qb, kc.p_ket, kc.q_ket) *
                                          abs_ps >=
                                      eff_cutoff);
                            }
                            if (!ok) continue;
                        } else if (use_ln_scr) {
                            if (!pass_ln_pair(be, kc.ln_est, ln_cut)) {
                                continue;
                            }
                        }
                    }

                    Eri4cBlockTask task{};
                    task.bra_pair_idx = bp_idx;
                    task.ket_pair_idx = kc.pair_idx;
                    for (int ob = 0; ob < n_bra_ori; ++ob) {
                        for (int ok_i = 0; ok_i < kc.n_ori; ++ok_i) {
                            const int d_idx = task.n_dests++;
                            task.r1[d_idx] = br1[ob];
                            task.r2[d_idx] = br2[ob];
                            task.r3[d_idx] = kc.r3[ok_i];
                            task.r4[d_idx] = kc.r4[ok_i];
                            task.orient[d_idx] = static_cast<std::uint8_t>(
                                bswap[ob] | kc.swap_ket[ok_i]);
                        }
                    }

                    const int l_tot = l_bra + kc.l_sum;
                    if (l_tot <= tier1_limit) {
                        tier1_tasks.push_back(task);
                    } else {
                        tier2_tasks.push_back(task);
                        max_tier2_ncart4 =
                            std::max(max_tier2_ncart4, ncart_bra * kc.ncart2);
                        const int lc =
                            k_shells[static_cast<std::size_t>(kc.p_ket)].contr[0].l;
                        const int ld =
                            k_shells[static_cast<std::size_t>(kc.q_ket)].contr[0].l;
                        if (deriv == 0) {
                            const int prod_l1 = (la + 1) * (lb + 1) * (lc + 1) * (ld + 1);
                            if (prod_l1 > kEri4cD0SharedVrrMaxAxis) {
                                need_global_vrr = true;
                            }
                        } else if (deriv == 1) {
                            const int prod_ext = (la + 2) * (lb + 2) * (lc + 2) * (ld + 1);
                            if (prod_ext > kEri4cD1SharedVrrMaxAxis) {
                                need_global_vrr = true;
                            }
                        }
                    }
                }
            }
        }

        double* d_chunk_dst = nullptr;
        if (out_is_device && single_pass) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, chunk_total * sizeof(double), stream));
            d_chunk_dst = out_or_d_out;
        } else {
            ws_impl.d_df_out.zero(chunk_total, stream);
            d_chunk_dst = ws_impl.d_df_out.data();
        }
        const GpuMathTablesView tables_view = *ws_impl.tables;

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            all_tasks.clear();
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            Eri4cBlockTask* d_block_tasks =
                chunk_scope.alloc<Eri4cBlockTask>(all_tasks.size());
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_block_tasks,
                all_tasks.data(),
                all_tasks.size() * sizeof(Eri4cBlockTask),
                cudaMemcpyHostToDevice,
                stream));

            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128u;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                if (deriv == 1) {
                    eri4c_block_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_block_tasks, static_cast<int>(n_t1),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, d_chunk_dst);
                } else {
                    eri4c_block_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_block_tasks, static_cast<int>(n_t1),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, d_chunk_dst);
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }

            if (n_t2 > 0) {
                const std::size_t stride =
                    static_cast<std::size_t>(std::max(1, max_tier2_ncart4));
                const std::size_t per_block_doubles = (n_kept_sets + 1u) * stride;
                const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                    std::max<std::size_t>(
                        1u,
                        kMaxEri4cDeviceDoubles /
                            std::max<std::size_t>(1u, per_block_doubles)));
                const unsigned int grid = std::min({
                    static_cast<unsigned int>(n_t2),
                    max_tier2_blocks,
                    mem_cap_blocks});

                ws_impl.d_block_cart_scratch.ensure(
                    static_cast<std::size_t>(grid) * n_kept_sets * stride, stream);
                ws_impl.d_block_xform_scratch.ensure(
                    static_cast<std::size_t>(grid) * stride, stream);
                if (need_global_vrr) {
                    const std::size_t vrr_per_axis = (deriv == 0) ? 2401u : 2058u;
                    ws_impl.d_block_vrr_scratch.ensure(
                        static_cast<std::size_t>(grid) * 3u * vrr_per_axis, stream);
                }

                if (deriv == 1) {
                    eri4c_block_d1_tier2_kernel<<<
                        grid, kEri4cTier2Threads, 0, stream>>>(
                        d_block_tasks + n_t1, static_cast<int>(n_t2),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        ws_impl.d_block_vrr_scratch.data(),
                        d_chunk_dst);
                } else {
                    eri4c_block_d2_tier2_kernel<<<
                        grid, kEri4cTier2Threads, 0, stream>>>(
                        d_block_tasks + n_t1, static_cast<int>(n_t2),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        d_chunk_dst);
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n234;
        if (out_is_device) {
            if (!single_pass) {
                for (std::size_t set = 0; set < nsets; ++set) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + set * vol + r1_dst_off,
                        d_chunk_dst + set * chunk_vol,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToDevice,
                        stream));
                }
            }
        } else {
            if (single_pass) {
                ws_impl.d_df_out.download(out_or_d_out, chunk_total, stream);
            } else {
                for (std::size_t set = 0; set < nsets; ++set) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + set * vol + r1_dst_off,
                        d_chunk_dst + set * chunk_vol,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_s1 = next_s1;
    }
}

void rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_or_d,
    std::size_t nmo_ket1,
    const double* C_ket2_or_d,
    std::size_t nmo_ket2,
    double* half_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }

    const std::size_t nbf_bra_sub = basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf = basis.nbf();
    const std::size_t c_k1_elems = checked_mul_size(nbf, nmo_ket1, caller);
    const std::size_t c_k2_elems = checked_mul_size(nbf, nmo_ket2, caller);
    const std::size_t k_rs = checked_mul_size(nmo_ket1, nmo_ket2, caller);
    const std::size_t bra_ao_elems = checked_mul_size(nbf_bra_sub, nbf, caller);
    const std::size_t out_elems = checked_mul_size(bra_ao_elems, k_rs, caller);

    if (c_k1_elems > 0) {
        if (C_ket1_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket1_mo buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C_ket1_or_d, c_k1_elems, "C_ket1_mo", caller);
        }
    }
    if (c_k2_elems > 0) {
        if (C_ket2_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket2_mo buffer");
        }
        if (!io_is_device && (C_ket2_or_d != C_ket1_or_d || c_k2_elems != c_k1_elems)) {
            validate_host_finite(C_ket2_or_d, c_k2_elems, "C_ket2_mo", caller);
        }
    }
    if (out_elems > 0) {
        if (half_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null half_out buffer");
        }
        if (buffers_overlap(half_out_or_d, out_elems, C_ket1_or_d, c_k1_elems) ||
            buffers_overlap(half_out_or_d, out_elems, C_ket2_or_d, c_k2_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": half_out must not alias input MO coefficient buffers");
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(half_out_or_d, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(half_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        general_contract_4c_half_transform_bra_shell_range_gpu(
            ev, bra_sh_begin, bra_sh_end,
            C_ket1_or_d, nmo_ket1, C_ket2_or_d, nmo_ket2,
            half_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = !io_is_device && (eff_cutoff > 0.0);
    auto& cache = ws_impl.basis_cache;
    cache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(),
        want_auto_sb,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const bool use_schwarz = !io_is_device && (eff_cutoff > 0.0) && cache.cached_has_schwarz;
    const auto& sh2bf = basis.shell2bf();
    const std::size_t bf_bra_sub_base = sh2bf[static_cast<std::size_t>(bra_sh_begin)];

    struct ActiveBraPair {
        int pair_idx = 0;
        Eri4cBraBatchMeta meta{};
        double schwarz = 0.0;
        int l_sum = 0;
        int ncart2 = 0;
    };

    std::vector<ActiveBraPair> active_bra;
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& bp = cache.host_shell_pairs[idx];
        const bool i_in = (bp.i >= bra_sh_begin && bp.i < bra_sh_end);
        const bool j_in = (bp.j >= bra_sh_begin && bp.j < bra_sh_end);
        if (!i_in && !j_in) continue;

        const int la = basis.shells()[static_cast<std::size_t>(bp.i)].contr[0].l;
        const int lb = basis.shells()[static_cast<std::size_t>(bp.j)].contr[0].l;
        ActiveBraPair abp{};
        abp.pair_idx = static_cast<int>(idx);
        abp.meta.sh_i = bp.i;
        abp.meta.sh_j = bp.j;
        abp.meta.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
        abp.meta.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
        abp.meta.dim_i = static_cast<int>(basis.shell_size(bp.i));
        abp.meta.dim_j = static_cast<int>(basis.shell_size(bp.j));
        abp.meta.sub_off_i = i_in ? static_cast<int>(
            sh2bf[static_cast<std::size_t>(bp.i)] - bf_bra_sub_base) : -1;
        abp.meta.sub_off_j = j_in ? static_cast<int>(
            sh2bf[static_cast<std::size_t>(bp.j)] - bf_bra_sub_base) : -1;
        abp.schwarz = bp.schwarz_norm;
        abp.l_sum = la + lb;
        abp.ncart2 = gpu_ncart(la) * gpu_ncart(lb);
        active_bra.push_back(abp);
    }
    if (active_bra.empty()) return;

    struct ActiveKetPair {
        int pair_idx = 0;
        int k = 0;
        int l = 0;
        int lc = 0;
        int ld = 0;
        int ncart2 = 0;
        double schwarz = 0.0;
    };
    std::vector<ActiveKetPair> all_ket;
    all_ket.reserve(cache.host_shell_pairs.size());
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& kp = cache.host_shell_pairs[idx];
        const int lc = basis.shells()[static_cast<std::size_t>(kp.i)].contr[0].l;
        const int ld = basis.shells()[static_cast<std::size_t>(kp.j)].contr[0].l;
        ActiveKetPair akp{};
        akp.pair_idx = static_cast<int>(idx);
        akp.k = kp.i;
        akp.l = kp.j;
        akp.lc = lc;
        akp.ld = ld;
        akp.ncart2 = gpu_ncart(lc) * gpu_ncart(ld);
        akp.schwarz = kp.schwarz_norm;
        all_ket.push_back(akp);
    }
    if (all_ket.empty()) return;

    const std::size_t max_rs_for_tile = std::max<std::size_t>(
        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, bra_ao_elems));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket2, 32u), 1u, max_rs_for_tile);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket1, 32u), 1u, std::max<std::size_t>(1u, max_rs_for_tile / s_cap));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_c3_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(nbf * r_cap);
    double* d_c4_sub_buf = outer_scope.alloc<double>(nbf * s_cap);
    double* d_half_tile =
        io_is_device ? nullptr : outer_scope.alloc<double>(bra_ao_elems * r_cap * s_cap);

    std::vector<double> h_half_tile;
    std::vector<Eri4cQuarter1Task> t1_tasks;
    std::vector<Eri4cQuarter1Task> t2_tasks;
    std::vector<Eri4cQuarter1Task> all_tasks;
    std::vector<Eri4cBraBatchMeta> batch_metas;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_cap) {
        const std::size_t r_len = std::min<std::size_t>(r_cap, nmo_ket1 - r0);
        const double* d_c3_ptr = nullptr;
        std::size_t c3_ldb = r_len;
        if (io_is_device) {
            d_c3_ptr = C_ket1_or_d + r0;
            c3_ldb = nmo_ket1;
        } else {
            slice_matrix_cols_to_device_ptr(
                C_ket1_or_d, false, nbf, nmo_ket1, r0, r_len, d_c3_sub_buf, stream);
            d_c3_ptr = d_c3_sub_buf;
        }
        const std::vector<double> b_k1 =
            use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket1_or_d, nmo_ket1, r0, r0 + r_len)
                        : std::vector<double>();

        for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_cap) {
            const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_ket2 - s0);
            const double* d_c4_ptr = nullptr;
            if (io_is_device && s0 == 0 && s_len == nmo_ket2) {
                d_c4_ptr = C_ket2_or_d;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C_ket2_or_d, io_is_device, nbf, nmo_ket2, s0, s_len, d_c4_sub_buf, stream);
                d_c4_ptr = d_c4_sub_buf;
            }
            const std::vector<double> b_k2 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket2_or_d, nmo_ket2, s0, s0 + s_len)
                            : std::vector<double>();

            const std::size_t sub_rs = r_len * s_len;
            const std::size_t tile_elems = bra_ao_elems * sub_rs;
            if (!io_is_device) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_half_tile, 0, tile_elems * sizeof(double), stream));
            }

            const std::size_t max_mb = std::max<std::size_t>(
                784u, kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

            std::size_t b_cur = 0;
            while (b_cur < active_bra.size()) {
                batch_metas.clear();
                t1_tasks.clear();
                t2_tasks.clear();
                int max_t2_ncart4 = 0;
                bool need_vrr = false;
                std::size_t m_b = 0;

                std::size_t b_end = b_cur;
                while (b_end < active_bra.size()) {
                    const ActiveBraPair& abp = active_bra[b_end];
                    const auto pair_sz =
                        static_cast<std::size_t>(abp.meta.dim_i * abp.meta.dim_j);
                    if (b_end > b_cur && m_b + pair_sz > max_mb) break;

                    Eri4cBraBatchMeta meta = abp.meta;
                    meta.ab_base = static_cast<int>(m_b);
                    batch_metas.push_back(meta);

                    for (const ActiveKetPair& akp : all_ket) {
                        if (use_schwarz) {
                            const double fk =
                                b_k1[static_cast<std::size_t>(akp.k)] *
                                    b_k2[static_cast<std::size_t>(akp.l)] +
                                ((akp.k != akp.l)
                                     ? (b_k1[static_cast<std::size_t>(akp.l)] *
                                        b_k2[static_cast<std::size_t>(akp.k)])
                                     : 0.0);
                            if (abp.schwarz * akp.schwarz * abs_ps * fk < eff_cutoff) {
                                continue;
                            }
                        }

                        Eri4cQuarter1Task qt{};
                        qt.bra_pair_idx = abp.pair_idx;
                        qt.ket_pair_idx = akp.pair_idx;
                        qt.ab_base = meta.ab_base;

                        if (abp.l_sum + akp.lc + akp.ld <= 4) {
                            t1_tasks.push_back(qt);
                        } else {
                            t2_tasks.push_back(qt);
                            max_t2_ncart4 = std::max(max_t2_ncart4, abp.ncart2 * akp.ncart2);
                            const int la =
                                basis.shells()[static_cast<std::size_t>(meta.sh_i)].contr[0].l;
                            const int lb =
                                basis.shells()[static_cast<std::size_t>(meta.sh_j)].contr[0].l;
                            if ((la + 1) * (lb + 1) * (akp.lc + 1) * (akp.ld + 1) >
                                kEri4cD0SharedVrrMaxAxis) {
                                need_vrr = true;
                            }
                        }
                    }

                    m_b += pair_sz;
                    ++b_end;
                }

                const std::size_t n_t1 = t1_tasks.size();
                const std::size_t n_t2 = t2_tasks.size();
                if (m_b > 0 && n_t1 + n_t2 > 0) {
                    GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                    const std::size_t m_rows = m_b * s_len;
                    double* d_T = batch_scope.alloc<double>(m_rows * nbf);
                    LIBAOINT_CUDA_CHECK(
                        cudaMemsetAsync(d_T, 0, m_rows * nbf * sizeof(double), stream));

                    all_tasks.clear();
                    all_tasks.reserve(n_t1 + n_t2);
                    all_tasks.insert(all_tasks.end(), t1_tasks.begin(), t1_tasks.end());
                    all_tasks.insert(all_tasks.end(), t2_tasks.begin(), t2_tasks.end());
                    Eri4cQuarter1Task* d_q1_tasks =
                        batch_scope.alloc<Eri4cQuarter1Task>(all_tasks.size());
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        d_q1_tasks,
                        all_tasks.data(),
                        all_tasks.size() * sizeof(Eri4cQuarter1Task),
                        cudaMemcpyHostToDevice,
                        stream));

                    if (n_t1 > 0) {
                        constexpr unsigned int kThreads = 128u;
                        const unsigned int grid =
                            static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                        eri4c_quarter1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            d_q1_tasks, static_cast<int>(n_t1),
                            cache.d_shells.data(), cache.d_shell_pairs.data(),
                            cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            d_c4_ptr, s_len, nbf, d_T);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    if (n_t2 > 0) {
                        const std::size_t stride =
                            static_cast<std::size_t>(std::max(1, max_t2_ncart4));
                        const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                            std::max<std::size_t>(
                                1u, kMaxEri4cDeviceDoubles / (2u * stride)));
                        const unsigned int grid = std::min({
                            static_cast<unsigned int>(n_t2),
                            max_tier2_blocks,
                            mem_cap_blocks});

                        ws_impl.d_block_cart_scratch.ensure(
                            static_cast<std::size_t>(grid) * stride, stream);
                        ws_impl.d_block_xform_scratch.ensure(
                            static_cast<std::size_t>(grid) * stride, stream);
                        if (need_vrr) {
                            ws_impl.d_block_vrr_scratch.ensure(
                                static_cast<std::size_t>(grid) * 3u * 2401u, stream);
                        }

                        eri4c_quarter1_tier2_kernel<<<
                            grid, kEri4cTier2Threads, 0, stream>>>(
                            d_q1_tasks + n_t1, static_cast<int>(n_t2),
                            cache.d_shells.data(), cache.d_shell_pairs.data(),
                            cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            d_c4_ptr, s_len, nbf, stride,
                            ws_impl.d_block_cart_scratch.data(),
                            ws_impl.d_block_xform_scratch.data(),
                            ws_impl.d_block_vrr_scratch.data(),
                            d_T);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    double* d_H_tilde = batch_scope.alloc<double>(m_rows * r_len);
                    launch_gpu_dgemm(
                        false, false, m_rows, r_len, nbf,
                        1.0, d_T, nbf, d_c3_ptr, c3_ldb,
                        0.0, d_H_tilde, r_len, stream);

                    Eri4cBraBatchMeta* d_metas =
                        batch_scope.alloc<Eri4cBraBatchMeta>(batch_metas.size());
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        d_metas,
                        batch_metas.data(),
                        batch_metas.size() * sizeof(Eri4cBraBatchMeta),
                        cudaMemcpyHostToDevice,
                        stream));
                    const unsigned int unpack_grid = std::min(
                        static_cast<unsigned int>(batch_metas.size()), max_tier2_blocks);
                    if (io_is_device) {
                        eri4c_half_unpack_kernel<<<unpack_grid, 128u, 0, stream>>>(
                            d_metas, static_cast<int>(batch_metas.size()),
                            d_H_tilde, nbf, r_len, s_len,
                            nmo_ket1, nmo_ket2, r0, s0, half_out_or_d);
                    } else {
                        eri4c_half_unpack_kernel<<<unpack_grid, 128u, 0, stream>>>(
                            d_metas, static_cast<int>(batch_metas.size()),
                            d_H_tilde, nbf, r_len, s_len,
                            r_len, s_len, 0u, 0u, d_half_tile);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }

                b_cur = b_end;
            }

            if (!io_is_device) {
                if (r_len == nmo_ket1 && s_len == nmo_ket2) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        half_out_or_d,
                        d_half_tile,
                        tile_elems * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    h_half_tile.resize(tile_elems);
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        h_half_tile.data(),
                        d_half_tile,
                        tile_elems * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t mn = 0; mn < bra_ao_elems; ++mn) {
                        double* dst_mn = half_out_or_d + mn * k_rs;
                        const double* src_mn = h_half_tile.data() + mn * sub_rs;
                        for (std::size_t r = 0; r < r_len; ++r) {
                            std::copy_n(
                                src_mn + r * s_len,
                                s_len,
                                dst_mn + (r0 + r) * nmo_ket2 + s0);
                        }
                    }
                }
            }
        }
    }
}

void rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_or_d,
    std::size_t nmo_1,
    const double* C2_or_d,
    std::size_t nmo_2,
    const double* C3_or_d,
    std::size_t nmo_3,
    const double* C4_or_d,
    std::size_t nmo_4,
    double* eri_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (p_begin > p_end || p_end > nmo_1) {
        throw std::out_of_range(
            std::string(caller) + ": [p_begin, p_end) out of range [0, nmo_1]");
    }

    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t p_total = p_end - p_begin;
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_1, caller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_2, caller);
    const std::size_t c3_elems = checked_mul_size(nbf, nmo_3, caller);
    const std::size_t c4_elems = checked_mul_size(nbf, nmo_4, caller);

    const std::size_t n34 = checked_mul_size(nmo_3, nmo_4, caller);
    const std::size_t n234 = checked_mul_size(nmo_2, n34, caller);
    const std::size_t out_elems = checked_mul_size(p_total, n234, caller);

    if (c1_elems > 0) {
        if (C1_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C1_mo buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C1_or_d, c1_elems, "C1_mo", caller);
        }
    }
    if (c2_elems > 0) {
        if (C2_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C2_mo buffer");
        }
        if (!io_is_device && (C2_or_d != C1_or_d || c2_elems != c1_elems)) {
            validate_host_finite(C2_or_d, c2_elems, "C2_mo", caller);
        }
    }
    if (c3_elems > 0) {
        if (C3_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C3_mo buffer");
        }
        if (!io_is_device &&
            (C3_or_d != C1_or_d || c3_elems != c1_elems) &&
            (C3_or_d != C2_or_d || c3_elems != c2_elems)) {
            validate_host_finite(C3_or_d, c3_elems, "C3_mo", caller);
        }
    }
    if (c4_elems > 0) {
        if (C4_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C4_mo buffer");
        }
        if (!io_is_device &&
            (C4_or_d != C1_or_d || c4_elems != c1_elems) &&
            (C4_or_d != C2_or_d || c4_elems != c2_elems) &&
            (C4_or_d != C3_or_d || c4_elems != c3_elems)) {
            validate_host_finite(C4_or_d, c4_elems, "C4_mo", caller);
        }
    }

    if (out_elems > 0) {
        if (eri_mo_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null eri_mo_out buffer");
        }
        if (buffers_overlap(eri_mo_out_or_d, out_elems, C1_or_d, c1_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C2_or_d, c2_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C3_or_d, c3_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C4_or_d, c4_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": eri_mo_out must not alias input MO coefficient buffers");
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(eri_mo_out_or_d, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(eri_mo_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || nbf == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        general_contract_4c_mo_transform_bra_mo_range_gpu(
            ev, p_begin, p_end,
            C1_or_d, nmo_1, C2_or_d, nmo_2, C3_or_d, nmo_3, C4_or_d, nmo_4,
            eri_mo_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = !io_is_device && (eff_cutoff > 0.0);
    auto& cache = ws_impl.basis_cache;
    cache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(),
        want_auto_sb,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    if (cache.host_shell_pairs.empty()) return;

    const bool use_schwarz = !io_is_device && (eff_cutoff > 0.0) && cache.cached_has_schwarz;
    const auto& sh2bf = basis.shell2bf();

    struct PairInfo {
        int pair_idx = 0;
        int sh_i = 0;
        int sh_j = 0;
        int off_i = 0;
        int off_j = 0;
        int dim_i = 0;
        int dim_j = 0;
        int la = 0;
        int lb = 0;
        int ncart2 = 0;
        double schwarz = 0.0;
    };

    std::vector<PairInfo> all_pairs;
    all_pairs.reserve(cache.host_shell_pairs.size());
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& sp = cache.host_shell_pairs[idx];
        const int la = basis.shells()[static_cast<std::size_t>(sp.i)].contr[0].l;
        const int lb = basis.shells()[static_cast<std::size_t>(sp.j)].contr[0].l;
        PairInfo pi{};
        pi.pair_idx = static_cast<int>(idx);
        pi.sh_i = sp.i;
        pi.sh_j = sp.j;
        pi.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(sp.i)]);
        pi.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(sp.j)]);
        pi.dim_i = static_cast<int>(basis.shell_size(sp.i));
        pi.dim_j = static_cast<int>(basis.shell_size(sp.j));
        pi.la = la;
        pi.lb = lb;
        pi.ncart2 = gpu_ncart(la) * gpu_ncart(lb);
        pi.schwarz = sp.schwarz_norm;
        all_pairs.push_back(pi);
    }

    const std::vector<double> b_c2 =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C2_or_d, nmo_2, 0, nmo_2)
                    : std::vector<double>();

    const std::size_t max_prs = std::max<std::size_t>(
        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, nbf));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_4, 32u), 1u, max_prs);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_3, 32u), 1u, std::max<std::size_t>(1u, max_prs / s_cap));
    const std::size_t p_cap = std::clamp<std::size_t>(
        p_total, 1u, std::max<std::size_t>(1u, max_prs / (r_cap * s_cap)));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_c1_sub_buf = outer_scope.alloc<double>(nbf * p_cap);
    double* d_c3_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(nbf * r_cap);
    double* d_c4_sub_buf = outer_scope.alloc<double>(nbf * s_cap);
    double* d_V = outer_scope.alloc<double>(p_cap * r_cap * s_cap * nbf);

    std::vector<double> h_out_tile;
    std::vector<double> f_bra(all_pairs.size(), 1.0);
    std::vector<double> f_ket(all_pairs.size(), 1.0);
    std::vector<Eri4cQuarter1Task> t1_tasks;
    std::vector<Eri4cQuarter1Task> t2_tasks;
    std::vector<Eri4cQuarter1Task> all_tasks;
    std::vector<Eri4cBraBatchMeta> batch_metas;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t p0 = p_begin; p0 < p_end; p0 += p_cap) {
        const std::size_t p_len = std::min<std::size_t>(p_cap, p_end - p0);
        const double* d_c1_ptr = nullptr;
        if (io_is_device && p0 == 0 && p_len == nmo_1) {
            d_c1_ptr = C1_or_d;
        } else {
            slice_matrix_cols_to_device_ptr(
                C1_or_d, io_is_device, nbf, nmo_1, p0, p_len, d_c1_sub_buf, stream);
            d_c1_ptr = d_c1_sub_buf;
        }

        if (use_schwarz) {
            const std::vector<double> b_c1 =
                compute_shell_mo_col_l1_max(basis, C1_or_d, nmo_1, p0, p0 + p_len);
            for (std::size_t idx = 0; idx < all_pairs.size(); ++idx) {
                const PairInfo& bp = all_pairs[idx];
                const auto si = static_cast<std::size_t>(bp.sh_i);
                const auto sj = static_cast<std::size_t>(bp.sh_j);
                f_bra[idx] = b_c1[si] * b_c2[sj] +
                             ((bp.sh_i != bp.sh_j) ? (b_c1[sj] * b_c2[si]) : 0.0);
            }
        }

        for (std::size_t r0 = 0; r0 < nmo_3; r0 += r_cap) {
            const std::size_t r_len = std::min<std::size_t>(r_cap, nmo_3 - r0);
            const double* d_c3_ptr = nullptr;
            std::size_t c3_ldb = r_len;
            if (io_is_device) {
                d_c3_ptr = C3_or_d + r0;
                c3_ldb = nmo_3;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C3_or_d, false, nbf, nmo_3, r0, r_len, d_c3_sub_buf, stream);
                d_c3_ptr = d_c3_sub_buf;
            }
            const std::vector<double> b_c3 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C3_or_d, nmo_3, r0, r0 + r_len)
                            : std::vector<double>();

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += s_cap) {
                const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_4 - s0);
                const double* d_c4_ptr = nullptr;
                if (io_is_device && s0 == 0 && s_len == nmo_4) {
                    d_c4_ptr = C4_or_d;
                } else {
                    slice_matrix_cols_to_device_ptr(
                        C4_or_d, io_is_device, nbf, nmo_4, s0, s_len, d_c4_sub_buf, stream);
                    d_c4_ptr = d_c4_sub_buf;
                }

                double max_ket_prod = 0.0;
                if (use_schwarz) {
                    const std::vector<double> b_c4 =
                        compute_shell_mo_col_l1_max(basis, C4_or_d, nmo_4, s0, s0 + s_len);
                    for (std::size_t idx = 0; idx < all_pairs.size(); ++idx) {
                        const PairInfo& kp = all_pairs[idx];
                        const auto sk = static_cast<std::size_t>(kp.sh_i);
                        const auto sl = static_cast<std::size_t>(kp.sh_j);
                        f_ket[idx] = b_c3[sk] * b_c4[sl] +
                                     ((kp.sh_i != kp.sh_j) ? (b_c3[sl] * b_c4[sk]) : 0.0);
                        max_ket_prod = std::max(max_ket_prod, kp.schwarz * f_ket[idx]);
                    }
                    if (!(max_ket_prod > 0.0)) continue;
                }

                const std::size_t k_rs = r_len * s_len;
                const std::size_t n_prs = p_len * k_rs;
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_V, 0, n_prs * nbf * sizeof(double), stream));

                const std::size_t max_mb = std::max<std::size_t>(
                    784u, kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

                std::size_t b_cur = 0;
                while (b_cur < all_pairs.size()) {
                    batch_metas.clear();
                    t1_tasks.clear();
                    t2_tasks.clear();
                    int max_t2_ncart4 = 0;
                    bool need_vrr = false;
                    std::size_t m_b = 0;

                    std::size_t b_end = b_cur;
                    while (b_end < all_pairs.size()) {
                        const PairInfo& bp = all_pairs[b_end];
                        if (use_schwarz &&
                            bp.schwarz * f_bra[b_end] * max_ket_prod * abs_ps < eff_cutoff) {
                            ++b_end;
                            continue;
                        }

                        const auto pair_sz = static_cast<std::size_t>(bp.dim_i * bp.dim_j);
                        if (!batch_metas.empty() && m_b + pair_sz > max_mb) break;

                        bool any_ket = false;
                        const int ab_base = static_cast<int>(m_b);
                        for (std::size_t k_idx = 0; k_idx < all_pairs.size(); ++k_idx) {
                            const PairInfo& kp = all_pairs[k_idx];
                            if (use_schwarz) {
                                if (bp.schwarz * kp.schwarz * abs_ps *
                                        f_bra[b_end] * f_ket[k_idx] <
                                    eff_cutoff) {
                                    continue;
                                }
                            }
                            any_ket = true;

                            Eri4cQuarter1Task qt{};
                            qt.bra_pair_idx = bp.pair_idx;
                            qt.ket_pair_idx = kp.pair_idx;
                            qt.ab_base = ab_base;

                            if (bp.la + bp.lb + kp.la + kp.lb <= 4) {
                                t1_tasks.push_back(qt);
                            } else {
                                t2_tasks.push_back(qt);
                                max_t2_ncart4 =
                                    std::max(max_t2_ncart4, bp.ncart2 * kp.ncart2);
                                if ((bp.la + 1) * (bp.lb + 1) * (kp.la + 1) * (kp.lb + 1) >
                                    kEri4cD0SharedVrrMaxAxis) {
                                    need_vrr = true;
                                }
                            }
                        }

                        if (any_ket) {
                            Eri4cBraBatchMeta meta{};
                            meta.sh_i = bp.sh_i;
                            meta.sh_j = bp.sh_j;
                            meta.off_i = bp.off_i;
                            meta.off_j = bp.off_j;
                            meta.dim_i = bp.dim_i;
                            meta.dim_j = bp.dim_j;
                            meta.ab_base = ab_base;
                            batch_metas.push_back(meta);
                            m_b += pair_sz;
                        }
                        ++b_end;
                    }

                    const std::size_t n_t1 = t1_tasks.size();
                    const std::size_t n_t2 = t2_tasks.size();
                    if (m_b > 0 && n_t1 + n_t2 > 0) {
                        GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                        const std::size_t m_rows = m_b * s_len;
                        double* d_T = batch_scope.alloc<double>(m_rows * nbf);
                        LIBAOINT_CUDA_CHECK(
                            cudaMemsetAsync(d_T, 0, m_rows * nbf * sizeof(double), stream));

                        all_tasks.clear();
                        all_tasks.reserve(n_t1 + n_t2);
                        all_tasks.insert(all_tasks.end(), t1_tasks.begin(), t1_tasks.end());
                        all_tasks.insert(all_tasks.end(), t2_tasks.begin(), t2_tasks.end());
                        Eri4cQuarter1Task* d_q1_tasks =
                            batch_scope.alloc<Eri4cQuarter1Task>(all_tasks.size());
                        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                            d_q1_tasks,
                            all_tasks.data(),
                            all_tasks.size() * sizeof(Eri4cQuarter1Task),
                            cudaMemcpyHostToDevice,
                            stream));

                        if (n_t1 > 0) {
                            constexpr unsigned int kThreads = 128u;
                            const unsigned int grid =
                                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                            eri4c_quarter1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                                d_q1_tasks, static_cast<int>(n_t1),
                                cache.d_shells.data(), cache.d_shell_pairs.data(),
                                cache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                d_c4_ptr, s_len, nbf, d_T);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (n_t2 > 0) {
                            const std::size_t stride =
                                static_cast<std::size_t>(std::max(1, max_t2_ncart4));
                            const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                                std::max<std::size_t>(
                                    1u, kMaxEri4cDeviceDoubles / (2u * stride)));
                            const unsigned int grid = std::min({
                                static_cast<unsigned int>(n_t2),
                                max_tier2_blocks,
                                mem_cap_blocks});

                            ws_impl.d_block_cart_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride, stream);
                            ws_impl.d_block_xform_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride, stream);
                            if (need_vrr) {
                                ws_impl.d_block_vrr_scratch.ensure(
                                    static_cast<std::size_t>(grid) * 3u * 2401u, stream);
                            }

                            eri4c_quarter1_tier2_kernel<<<
                                grid, kEri4cTier2Threads, 0, stream>>>(
                                d_q1_tasks + n_t1, static_cast<int>(n_t2),
                                cache.d_shells.data(), cache.d_shell_pairs.data(),
                                cache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                d_c4_ptr, s_len, nbf, stride,
                                ws_impl.d_block_cart_scratch.data(),
                                ws_impl.d_block_xform_scratch.data(),
                                ws_impl.d_block_vrr_scratch.data(),
                                d_T);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        double* d_H_tilde = batch_scope.alloc<double>(m_rows * r_len);
                        launch_gpu_dgemm(
                            false, false, m_rows, r_len, nbf,
                            1.0, d_T, nbf, d_c3_ptr, c3_ldb,
                            0.0, d_H_tilde, r_len, stream);

                        Eri4cBraBatchMeta* d_metas =
                            batch_scope.alloc<Eri4cBraBatchMeta>(batch_metas.size());
                        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                            d_metas,
                            batch_metas.data(),
                            batch_metas.size() * sizeof(Eri4cBraBatchMeta),
                            cudaMemcpyHostToDevice,
                            stream));
                        const unsigned int s3_grid = std::min(
                            static_cast<unsigned int>(batch_metas.size()), max_tier2_blocks);
                        eri4c_stage3_bra_accum_kernel<<<s3_grid, 128u, 0, stream>>>(
                            d_metas, static_cast<int>(batch_metas.size()),
                            d_H_tilde, d_c1_ptr,
                            p_len, r_len, s_len, nbf, d_V);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    b_cur = b_end;
                }

                const std::size_t q_cap = std::clamp<std::size_t>(
                    nmo_2, 1u,
                    std::max<std::size_t>(
                        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, n_prs)));

                for (std::size_t q0 = 0; q0 < nmo_2; q0 += q_cap) {
                    GpuScratchScope q_scope(ws_impl.scratch_arena, stream);
                    const std::size_t q_len = std::min<std::size_t>(q_cap, nmo_2 - q0);
                    const double* d_c2_ptr = nullptr;
                    std::size_t c2_ldb = q_len;
                    if (io_is_device) {
                        d_c2_ptr = C2_or_d + q0;
                        c2_ldb = nmo_2;
                    } else {
                        double* d_c2_sub = q_scope.alloc<double>(nbf * q_len);
                        slice_matrix_cols_to_device_ptr(
                            C2_or_d, false, nbf, nmo_2, q0, q_len, d_c2_sub, stream);
                        d_c2_ptr = d_c2_sub;
                    }

                    const std::size_t tile_elems = n_prs * q_len;
                    double* d_W = q_scope.alloc<double>(tile_elems);
                    launch_gpu_dgemm(
                        false, false, n_prs, q_len, nbf,
                        1.0, d_V, nbf, d_c2_ptr, c2_ldb,
                        0.0, d_W, q_len, stream);

                    constexpr unsigned int kPermThreads = 256u;
                    const unsigned int perm_grid = static_cast<unsigned int>(
                        (tile_elems + kPermThreads - 1u) / kPermThreads);
                    if (io_is_device) {
                        eri4c_stage4_permute_kernel<<<
                            perm_grid, kPermThreads, 0, stream>>>(
                            d_W, p_len, q_len, r_len, s_len,
                            nmo_2, nmo_3, nmo_4,
                            p0 - p_begin, q0, r0, s0,
                            eri_mo_out_or_d);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    } else {
                        double* d_out_tile = q_scope.alloc<double>(tile_elems);
                        eri4c_stage4_permute_kernel<<<
                            perm_grid, kPermThreads, 0, stream>>>(
                            d_W, p_len, q_len, r_len, s_len,
                            q_len, r_len, s_len,
                            0u, 0u, 0u, 0u,
                            d_out_tile);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        if (p0 == p_begin && p_len == p_total &&
                            q0 == 0 && q_len == nmo_2 &&
                            r0 == 0 && r_len == nmo_3 &&
                            s0 == 0 && s_len == nmo_4) {
                            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                                eri_mo_out_or_d,
                                d_out_tile,
                                tile_elems * sizeof(double),
                                cudaMemcpyDeviceToHost,
                                stream));
                            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                        } else {
                            h_out_tile.resize(tile_elems);
                            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                                h_out_tile.data(),
                                d_out_tile,
                                tile_elems * sizeof(double),
                                cudaMemcpyDeviceToHost,
                                stream));
                            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                            for (std::size_t p_rel = 0; p_rel < p_len; ++p_rel) {
                                const std::size_t p_dst = (p0 - p_begin) + p_rel;
                                for (std::size_t q_rel = 0; q_rel < q_len; ++q_rel) {
                                    double* dst_pq =
                                        eri_mo_out_or_d + (p_dst * nmo_2 + (q0 + q_rel)) * n34;
                                    const double* src_pq =
                                        h_out_tile.data() + (p_rel * q_len + q_rel) * k_rs;
                                    for (std::size_t r_rel = 0; r_rel < r_len; ++r_rel) {
                                        std::copy_n(
                                            src_pq + r_rel * s_len,
                                            s_len,
                                            dst_pq + (r0 + r_rel) * nmo_4 + s0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace detail

// ===========================================================================
// Public GPU Drivers
// ===========================================================================

void compute4c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute4c_block_gpu(
        ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

void contract_4c_half_transform_bra_shell_range(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
        ev, bra_sh_begin, bra_sh_end,
        C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
        half_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_half_transform_bra_shell_range");
}

void contract_4c_half_transform(
    const Evaluator& ev,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
        ev, 0, ev.bra_basis().nshells(),
        C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
        half_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_half_transform");
}

void contract_4c_mo_transform_bra_mo_range(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
        ev, p_begin, p_end,
        C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
        eri_mo_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_mo_transform_bra_mo_range");
}

void contract_4c_mo_transform(
    const Evaluator& ev,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
        ev, 0u, nmo_1,
        C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
        eri_mo_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_mo_transform");
}

}  // namespace libaoint::gpu
