// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`deriv_order == 0`) low-L McMurchie-Davidson GPU
// kernels (`sss`, `xss_md`, `low_l_md`) and host launchers.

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
// 3c DF `d0` dedicated `(s | s s)` 2D kernel (`0 B` shared, `0 B` stack, full occupancy)
// `blockDim = (16, 8)`: 16 `obs_pairs` along `x` x 8 `aux` shells along `y`.
// ---------------------------------------------------------------------------
template <bool IsPureUnitCoulomb>
__global__ __launch_bounds__(128, 8) void df_3c_d0_sss_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    const double* __restrict__ boys_grid_cheb,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    const int obs_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int aux_idx = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        if (sp.nprim_pairs <= 0) continue;
        const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

        double sum = 0.0;
        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuMdPrimPair bp = b_pp[ib];
            const double bp_pref = kGpuTwoPi52 * bp.pref;
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuMdPrimPair kp = k_pp[ik];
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

        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        scatter_3c_tile_element_device(
            aux_on_bra, oc.swapped_obs != 0u, 1, 1, 1,
            r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
            n2, n3, 0, prescale * sum, d_out);
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` dedicated 1-center `(X | s s)` (`1 <= Lp <= 4`) compile-time unrolled
// MD 2D kernel (`0 B` local stack, `2..18 KB` shared -> 5..16 blocks/SM, 0 Rys roots!).
// ---------------------------------------------------------------------------
template <int Lp, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(64, (Lp <= 2) ? 8 : ((Lp == 3) ? 5 : 4))
void df_3c_d0_xss_md_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuAxisMode mode_p,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuMdPrimPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuMdPrimPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    constexpr int kNH = gpu_num_hermite(Lp);
    constexpr int kHTop0 = gpu_num_hermite(Lp - 1);

    __shared__ double s_R_tot[kNH][65];
    __shared__ GpuAuxSparseEHat s_ehat_p;

    const int tx = static_cast<int>(threadIdx.x);
    const int ty = static_cast<int>(threadIdx.y);
    const int tid = ty * 16 + tx;

    load_aux_sparse_ehat_block_device(
        tables, Lp, mode_p, /*apply_parity_sign=*/false, tid, 64, s_ehat_p);
    __syncthreads();

    const int obs_idx = static_cast<int>(blockIdx.x) * 16 + tx;
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
    if (kp_entry.nprim_pairs <= 0) return;
    const GpuMdPrimPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    const int dim_p = s_ehat_p.dim_out;
    const bool top_only = (s_ehat_p.pure_top_only != 0);
    const bool swapped = (oc.swapped_obs != 0u);
    const int step_y = static_cast<int>(gridDim.y) * 4;

    for (int aux_idx = static_cast<int>(blockIdx.y) * 4 + ty;
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        if (sp.nprim_pairs <= 0) continue;
        const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

        LIBAOINT_GPU_UNROLL
        for (int h = 0; h < kNH; ++h) s_R_tot[h][tid] = 0.0;

        if (top_only) {
            for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                const GpuMdPrimPair bp = b_pp[ib];
                const double bp_fac =
                    kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, Lp);
                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuMdPrimPair kp = k_pp[ik];
                    const double pq[3] = {
                        bp.center[0] - kp.center[0],
                        bp.center[1] - kp.center[1],
                        bp.center[2] - kp.center[2],
                    };
                    const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                    const double inv_s = rsqrt_s * rsqrt_s;
                    const double rho = (bp.zeta * kp.zeta) * inv_s;
                    const double base_pref = (bp_fac * kp.pref) * rsqrt_s;
                    double r_tmp[kNH];
                    eval_rsh_hermite_r_static_strided_device<Lp, IsPureUnitCoulomb, 1>(
                        rho, pq, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                    LIBAOINT_GPU_UNROLL
                    for (int h = kHTop0; h < kNH; ++h) {
                        s_R_tot[h][tid] += r_tmp[h];
                    }
                }
            }
        } else {
            for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                const GpuMdPrimPair bp = b_pp[ib];
                const double bp_pref = kGpuTwoPi52 * bp.pref;
                const double sc_top = gpu_int_pow_small(bp.half_inv, Lp);
                const double sc_m2 =
                    (Lp >= 2) ? gpu_int_pow_small(bp.half_inv, Lp - 1) : 0.0;
                const double sc_m4 =
                    (Lp >= 4) ? gpu_int_pow_small(bp.half_inv, Lp - 2) : 0.0;
                for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                    const GpuMdPrimPair kp = k_pp[ik];
                    const double pq[3] = {
                        bp.center[0] - kp.center[0],
                        bp.center[1] - kp.center[1],
                        bp.center[2] - kp.center[2],
                    };
                    const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                    const double inv_s = rsqrt_s * rsqrt_s;
                    const double rho = (bp.zeta * kp.zeta) * inv_s;
                    const double base_pref = (bp_pref * kp.pref) * rsqrt_s;
                    double r_tmp[kNH];
                    eval_rsh_hermite_r_static_strided_device<Lp, IsPureUnitCoulomb, 1>(
                        rho, pq, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                    LIBAOINT_GPU_UNROLL
                    for (int h = kHTop0; h < kNH; ++h) {
                        s_R_tot[h][tid] = std::fma(sc_top, r_tmp[h], s_R_tot[h][tid]);
                    }
                    if constexpr (Lp >= 2) {
                        constexpr int kHM2_0 = (Lp == 2) ? 0 : gpu_num_hermite(Lp - 3);
                        constexpr int kHM2_1 = gpu_num_hermite(Lp - 2);
                        LIBAOINT_GPU_UNROLL
                        for (int h = kHM2_0; h < kHM2_1; ++h) {
                            s_R_tot[h][tid] = std::fma(sc_m2, r_tmp[h], s_R_tot[h][tid]);
                        }
                    }
                    if constexpr (Lp >= 4) {
                        s_R_tot[0][tid] = std::fma(sc_m4, r_tmp[0], s_R_tot[0][tid]);
                    }
                }
            }
        }

        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        for (int a_p = 0; a_p < dim_p; ++a_p) {
            double val = 0.0;
            const int e_end = s_ehat_p.row_ptr[a_p + 1];
            for (int e = s_ehat_p.row_ptr[a_p]; e < e_end; ++e) {
                const int h = gpu_hermite_index(
                    static_cast<int>(s_ehat_p.t1[e]),
                    static_cast<int>(s_ehat_p.u1[e]),
                    static_cast<int>(s_ehat_p.v1[e]));
                val = std::fma(s_ehat_p.val[e], s_R_tot[h][tid], val);
            }
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, 1, 1,
                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                n2, n3, a_p, prescale * val, d_out);
        }
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Cooperative-`E_cd` Compile-Time Unrolled Low-L MD 2D Kernel
// (`0 <= Lp <= 2, 1 <= Lcd <= 2, L = Lp + Lcd <= 4`, consuming cached `obs_e_tilde`).
// `blockDim = (16, 4) = 64` (`16` aux shells x `4` obs pairs = 64 triplets/block,
//  `0 B` local stack spills, shared `s_E_cd[4][90]` = 2.88 KB!).
// ---------------------------------------------------------------------------
template <int Lp, int Lcd, bool IsPureUnitCoulomb>
__global__ __launch_bounds__(64, (Lp + Lcd <= 2) ? 8 : ((Lp + Lcd == 3) ? 5 : 3))
void df_3c_d0_low_l_md_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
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
    constexpr int kL = Lp + Lcd;
    constexpr int kNHCd = gpu_num_hermite(Lcd);
    constexpr int kNLowCd = gpu_num_hermite(Lcd - 1);
    constexpr int kNTopCd = gpu_ncart(Lcd);
    constexpr int kNHL = gpu_num_hermite(kL);
    constexpr int kMaxDimP = (Lp == 0) ? 1 : ((Lp == 1) ? 3 : 6);
    constexpr int kMaxDimCd = (Lcd == 1) ? 3 : 9;
    constexpr int kMaxELowCd = kNLowCd * kMaxDimCd;
    constexpr int kRRows = (Lp == 0) ? 1 : kNHL;

    __shared__ double s_E_cd_low[4][kMaxELowCd];
    __shared__ double s_R_sh[kRRows][65];
    __shared__ double s_w_top[kMaxDimP * kNTopCd][65];
    __shared__ GpuMdPrimPair s_kp[4];
    __shared__ std::int64_t s_e_base[4];
    __shared__ int s_k_nprim[4];
    __shared__ int s_k_pp_off[4];
    __shared__ double s_k_scr[4];
    __shared__ int s_max_k_cd;
    __shared__ GpuAuxSparseEHat s_ehat_p;
    __shared__ GpuSmallPairTopCsr s_top_cd;
    __shared__ std::uint8_t s_tuv_cd[10][3];

    const int tx = static_cast<int>(threadIdx.x);  // 0..15 (aux lane)
    const int ty = static_cast<int>(threadIdx.y);  // 0..3  (obs_pair lane)
    const int tid = ty * 16 + tx;

    const int obs_idx = static_cast<int>(blockIdx.x) * 4 + ty;
    const bool valid_obs = (obs_idx < num_obs);
    Df3cObsPairCandD0 oc{};
    if (valid_obs) {
        oc = obs_cands[obs_idx];
    }

    load_pair_top_csr_block_device(
        tables, l_hi, mode_hi, l_lo, mode_lo, prescale, tid, 64, s_top_cd);
    if constexpr (Lp > 0) {
        load_aux_sparse_ehat_block_device(
            tables, Lp, mode_p, /*apply_parity_sign=*/true, tid, 64, s_ehat_p);
        load_hermite_tuv_block_device(tables, kNHCd, tid, 64, s_tuv_cd);
    }
    if (tx == 0) {
        if (valid_obs) {
            const GpuShellPairEntry kp_e = obs_pairs[oc.obs_pair_idx];
            s_k_nprim[ty] = kp_e.nprim_pairs;
            s_k_pp_off[ty] = kp_e.prim_pair_offset;
            s_e_base[ty] = obs_e_offsets[oc.obs_pair_idx];
            s_k_scr[ty] = oc.scr_val;
        } else {
            s_k_nprim[ty] = 0;
            s_k_pp_off[ty] = 0;
            s_e_base[ty] = -1;
            s_k_scr[ty] = 0.0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mk = 0;
        for (int y = 0; y < 4; ++y) {
            if (s_k_nprim[y] > mk) mk = s_k_nprim[y];
        }
        s_max_k_cd = mk;
    }
    __syncthreads();

    const int max_k_cd = s_max_k_cd;
    if (max_k_cd <= 0) return;

    const int dim_p = (Lp == 0) ? 1 : s_ehat_p.dim_out;
    const int dim_hi = gpu_axis_output_dim(l_hi, mode_hi);
    const int dim_lo = gpu_axis_output_dim(l_lo, mode_lo);
    const int dim_cd = dim_hi * dim_lo;
    const int e_cd_full_sz = kNHCd * dim_cd;
    const int e_cd_low_sz = kNLowCd * dim_cd;
    const int step_y = static_cast<int>(gridDim.y) * 16;

    for (int aux_base = static_cast<int>(blockIdx.y) * 16;
         aux_base < num_aux;
         aux_base += step_y) {
        const int aux_idx = aux_base + tx;
        const bool valid_aux = (aux_idx < num_aux);
        Df3cAuxCandD0 ac{};
        GpuAuxShellEntry sp{};
        bool active_pair = false;
        if (valid_aux && valid_obs && s_k_nprim[ty] > 0) {
            ac = aux_cands[aux_idx];
            if (pass_d0_pair_screen_device(
                    scr_mode, ac.scr_val, s_k_scr[ty], abs_ps, scr_thresh)) {
                sp = aux_shells[ac.aux_sh];
                active_pair = (sp.nprim_pairs > 0);
            }
        }

        double acc[kMaxDimP * kMaxDimCd];
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxDimP * kMaxDimCd; ++k) acc[k] = 0.0;
        LIBAOINT_GPU_UNROLL
        for (int k = 0; k < kMaxDimP * kNTopCd; ++k) s_w_top[k][tid] = 0.0;

        for (int ik = 0; ik < max_k_cd; ++ik) {
            const bool y_has_ik = (ik < s_k_nprim[ty]);
            if (y_has_ik) {
                if (tx == 0) {
                    s_kp[ty] = obs_prim_pairs[s_k_pp_off[ty] + ik];
                }
                const double* g_e =
                    obs_e_tilde + s_e_base[ty] + static_cast<std::int64_t>(ik) * e_cd_full_sz;
                for (int idx = tx; idx < e_cd_low_sz; idx += 16) {
                    s_E_cd_low[ty][idx] = prescale * gpu_ldg(g_e + idx);
                }
            }
            __syncthreads();

            if (active_pair && y_has_ik) {
                const GpuMdPrimPair kp = s_kp[ty];
                const double top_scale = kp.pref * gpu_int_pow_small(kp.half_inv, Lcd);
                const GpuMdPrimPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;

                if constexpr (Lp == 0) {
                    double r_sum[kNHCd];
                    LIBAOINT_GPU_UNROLL
                    for (int q = 0; q < kNHCd; ++q) r_sum[q] = 0.0;

                    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                        const GpuMdPrimPair bp = b_pp[ib];
                        const double qp[3] = {
                            kp.center[0] - bp.center[0],
                            kp.center[1] - bp.center[1],
                            kp.center[2] - bp.center[2],
                        };
                        const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                        const double inv_s = rsqrt_s * rsqrt_s;
                        const double rho = (bp.zeta * kp.zeta) * inv_s;
                        const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                        double r_tmp[kNHCd];
                        eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                            rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                        LIBAOINT_GPU_UNROLL
                        for (int q = 0; q < kNHCd; ++q) r_sum[q] += r_tmp[q];
                    }

                    LIBAOINT_GPU_UNROLL
                    for (int q = 0; q < kNLowCd; ++q) {
                        const double rq = r_sum[q];
                        LIBAOINT_GPU_UNROLL
                        for (int cd = 0; cd < kMaxDimCd; ++cd) {
                            if (cd < dim_cd) {
                                acc[cd] = std::fma(rq, s_E_cd_low[ty][q * dim_cd + cd], acc[cd]);
                            }
                        }
                    }
                    LIBAOINT_GPU_UNROLL
                    for (int qt = 0; qt < kNTopCd; ++qt) {
                        s_w_top[qt][tid] = std::fma(top_scale, r_sum[kNLowCd + qt], s_w_top[qt][tid]);
                    }
                } else {
                    const bool top_only = (s_ehat_p.pure_top_only != 0);
                    if (top_only) {
                        LIBAOINT_GPU_UNROLL
                        for (int h = 0; h < kNHL; ++h) s_R_sh[h][tid] = 0.0;

                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuMdPrimPair bp = b_pp[ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref =
                                (kGpuTwoPi52 * bp.pref * gpu_int_pow_small(bp.half_inv, Lp)) *
                                rsqrt_s;
                            double r_tmp[kNHL];
                            eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                                rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                            LIBAOINT_GPU_UNROLL
                            for (int h = 0; h < kNHL; ++h) {
                                s_R_sh[h][tid] += r_tmp[h];
                            }
                        }

                        double w_low[kMaxDimP][kNLowCd];
                        LIBAOINT_GPU_UNROLL
                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                            if (ap < dim_p) {
                                const int e_end = s_ehat_p.row_ptr[ap + 1];
                                LIBAOINT_GPU_UNROLL
                                for (int q = 0; q < kNLowCd; ++q) {
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    double wv = 0.0;
                                    for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        wv = std::fma(s_ehat_p.val[e], s_R_sh[h_pq][tid], wv);
                                    }
                                    w_low[ap][q] = wv;
                                }
                                LIBAOINT_GPU_UNROLL
                                for (int qt = 0; qt < kNTopCd; ++qt) {
                                    const int q = kNLowCd + qt;
                                    const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                    const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                    const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                    double wv = 0.0;
                                    for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                        const int h_pq = gpu_hermite_index(
                                            static_cast<int>(s_ehat_p.t1[e]) + t2,
                                            static_cast<int>(s_ehat_p.u1[e]) + u2,
                                            static_cast<int>(s_ehat_p.v1[e]) + v2);
                                        wv = std::fma(s_ehat_p.val[e], s_R_sh[h_pq][tid], wv);
                                    }
                                    s_w_top[ap * kNTopCd + qt][tid] = std::fma(
                                        top_scale, wv, s_w_top[ap * kNTopCd + qt][tid]);
                                }
                            } else {
                                LIBAOINT_GPU_UNROLL
                                for (int q = 0; q < kNLowCd; ++q) w_low[ap][q] = 0.0;
                            }
                        }
                        LIBAOINT_GPU_UNROLL
                        for (int q = 0; q < kNLowCd; ++q) {
                            LIBAOINT_GPU_UNROLL
                            for (int cd = 0; cd < kMaxDimCd; ++cd) {
                                if (cd < dim_cd) {
                                    const double ev = s_E_cd_low[ty][q * dim_cd + cd];
                                    LIBAOINT_GPU_UNROLL
                                    for (int ap = 0; ap < kMaxDimP; ++ap) {
                                        acc[ap * kMaxDimCd + cd] = std::fma(
                                            w_low[ap][q], ev, acc[ap * kMaxDimCd + cd]);
                                    }
                                }
                            }
                        }
                    } else {
                        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
                            const GpuMdPrimPair bp = b_pp[ib];
                            const double qp[3] = {
                                kp.center[0] - bp.center[0],
                                kp.center[1] - bp.center[1],
                                kp.center[2] - bp.center[2],
                            };
                            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                            const double inv_s = rsqrt_s * rsqrt_s;
                            const double rho = (bp.zeta * kp.zeta) * inv_s;
                            const double base_pref = (kGpuTwoPi52 * bp.pref) * rsqrt_s;
                            double r_tmp[kNHL];
                            eval_rsh_hermite_r_static_strided_device<kL, IsPureUnitCoulomb, 1>(
                                rho, qp, base_pref, rsh, tables.boys_grid_cheb, r_tmp);
                            LIBAOINT_GPU_UNROLL
                            for (int h = 0; h < kNHL; ++h) s_R_sh[h][tid] = r_tmp[h];

                            double w_low[kMaxDimP][kNLowCd];
                            LIBAOINT_GPU_UNROLL
                            for (int ap = 0; ap < kMaxDimP; ++ap) {
                                if (ap < dim_p) {
                                    const int e_end = s_ehat_p.row_ptr[ap + 1];
                                    LIBAOINT_GPU_UNROLL
                                    for (int q = 0; q < kNLowCd; ++q) {
                                        const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                        const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                        const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                        double wv = 0.0;
                                        for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                            const int h_pq = gpu_hermite_index(
                                                static_cast<int>(s_ehat_p.t1[e]) + t2,
                                                static_cast<int>(s_ehat_p.u1[e]) + u2,
                                                static_cast<int>(s_ehat_p.v1[e]) + v2);
                                            const double sc =
                                                s_ehat_p.val[e] *
                                                gpu_int_pow_small(
                                                    bp.half_inv,
                                                    static_cast<int>(s_ehat_p.sigma_pow[e]));
                                            wv = std::fma(sc, s_R_sh[h_pq][tid], wv);
                                        }
                                        w_low[ap][q] = wv;
                                    }
                                    LIBAOINT_GPU_UNROLL
                                    for (int qt = 0; qt < kNTopCd; ++qt) {
                                        const int q = kNLowCd + qt;
                                        const int t2 = static_cast<int>(s_tuv_cd[q][0]);
                                        const int u2 = static_cast<int>(s_tuv_cd[q][1]);
                                        const int v2 = static_cast<int>(s_tuv_cd[q][2]);
                                        double wv = 0.0;
                                        for (int e = s_ehat_p.row_ptr[ap]; e < e_end; ++e) {
                                            const int h_pq = gpu_hermite_index(
                                                static_cast<int>(s_ehat_p.t1[e]) + t2,
                                                static_cast<int>(s_ehat_p.u1[e]) + u2,
                                                static_cast<int>(s_ehat_p.v1[e]) + v2);
                                            const double sc =
                                                s_ehat_p.val[e] *
                                                gpu_int_pow_small(
                                                    bp.half_inv,
                                                    static_cast<int>(s_ehat_p.sigma_pow[e]));
                                            wv = std::fma(sc, s_R_sh[h_pq][tid], wv);
                                        }
                                        s_w_top[ap * kNTopCd + qt][tid] = std::fma(
                                            top_scale, wv, s_w_top[ap * kNTopCd + qt][tid]);
                                    }
                                } else {
                                    LIBAOINT_GPU_UNROLL
                                    for (int q = 0; q < kNLowCd; ++q) w_low[ap][q] = 0.0;
                                }
                            }
                            LIBAOINT_GPU_UNROLL
                            for (int q = 0; q < kNLowCd; ++q) {
                                LIBAOINT_GPU_UNROLL
                                for (int cd = 0; cd < kMaxDimCd; ++cd) {
                                    if (cd < dim_cd) {
                                        const double ev = s_E_cd_low[ty][q * dim_cd + cd];
                                        LIBAOINT_GPU_UNROLL
                                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                                            acc[ap * kMaxDimCd + cd] = std::fma(
                                                w_low[ap][q], ev, acc[ap * kMaxDimCd + cd]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (active_pair) {
            LIBAOINT_GPU_UNROLL
            for (int cd = 0; cd < kMaxDimCd; ++cd) {
                if (cd < dim_cd) {
                    const int p_beg = s_top_cd.row_ptr[cd];
                    const int p_end = s_top_cd.row_ptr[cd + 1];
                    for (int p = p_beg; p < p_end; ++p) {
                        const int qt = static_cast<int>(s_top_cd.q_top[p]);
                        const double cv = s_top_cd.val[p];
                        LIBAOINT_GPU_UNROLL
                        for (int ap = 0; ap < kMaxDimP; ++ap) {
                            acc[ap * kMaxDimCd + cd] = std::fma(
                                s_w_top[ap * kNTopCd + qt][tid], cv, acc[ap * kMaxDimCd + cd]);
                        }
                    }
                }
            }
            const bool swapped = (oc.swapped_obs != 0u);
            const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
            const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
            const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
            LIBAOINT_GPU_UNROLL
            for (int ap = 0; ap < kMaxDimP; ++ap) {
                if (ap < dim_p) {
                    LIBAOINT_GPU_UNROLL
                    for (int cd = 0; cd < kMaxDimCd; ++cd) {
                        if (cd < dim_cd) {
                            scatter_3c_tile_element_device(
                                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                                n2, n3, ap * dim_cd + cd,
                                acc[ap * kMaxDimCd + cd], d_out);
                        }
                    }
                }
            }
        }
    }
}


}  // namespace

void launch_df_3c_d0_sss(
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const DeviceAuxBasisCache& aux_cache,
    const DeviceBasisCache& obs_cache,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    std::size_t n2,
    std::size_t n3,
    double* d_dst)
{
    const dim3 block(16u, 8u);
    const unsigned int gx = static_cast<unsigned int>((ob_count + 15) / 16);
    const unsigned int gy = std::min<unsigned int>(
        65535u, static_cast<unsigned int>((ab_count + 7) / 8));
    const bool pure_unit_coul =
        (rsh.has_full && !rsh.has_lr && rsh.full_scale == 1.0);
    if (pure_unit_coul) {
        df_3c_d0_sss_2d_kernel<true><<<dim3(gx, gy), block, 0, stream>>>(
            d_ab, ab_count, d_ob, ob_count, aux_on_bra,
            scr_mode, abs_ps, scr_thresh,
            aux_cache.d_shells.data(),
            aux_cache.d_md_prim_pairs.data(),
            obs_cache.d_shell_pairs.data(),
            obs_cache.d_md_prim_pairs.data(),
            rsh, prescale, tables_view.boys_grid_cheb, n2, n3, d_dst);
    } else {
        df_3c_d0_sss_2d_kernel<false><<<dim3(gx, gy), block, 0, stream>>>(
            d_ab, ab_count, d_ob, ob_count, aux_on_bra,
            scr_mode, abs_ps, scr_thresh,
            aux_cache.d_shells.data(),
            aux_cache.d_md_prim_pairs.data(),
            obs_cache.d_shell_pairs.data(),
            obs_cache.d_md_prim_pairs.data(),
            rsh, prescale, tables_view.boys_grid_cheb, n2, n3, d_dst);
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

bool try_launch_df_3c_d0_low_l_md(
    cudaStream_t stream,
    const Df3cAuxCandD0* d_ab,
    int ab_count,
    int lp,
    GpuAxisMode mode_p,
    const Df3cObsPairCandD0* d_ob,
    int ob_count,
    int l_hi,
    GpuAxisMode mode_hi,
    int l_lo,
    GpuAxisMode mode_lo,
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

    if (l_cd == 0 && lp >= 1 && lp <= 4) {
        const dim3 block(16u, 4u);
        const unsigned int gx = static_cast<unsigned int>((ob_count + 15) / 16);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + 3) / 4));
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_lp = [&](auto lp_tag) {
                constexpr int kLp = decltype(lp_tag)::value;
                df_3c_d0_xss_md_2d_kernel<kLp, kPure><<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab_count, d_ob, ob_count, aux_on_bra, mode_p,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    rsh, prescale, tables_view, n2, n3, d_dst);
            };
            if (lp == 1) launch_lp(std::integral_constant<int, 1>{});
            else if (lp == 2) launch_lp(std::integral_constant<int, 2>{});
            else if (lp == 3) launch_lp(std::integral_constant<int, 3>{});
            else launch_lp(std::integral_constant<int, 4>{});
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (obs_e_offsets == nullptr || obs_e_tilde == nullptr || l_hi > 4 || l_lo > 4) {
        return false;
    }

    if (lp <= 2 && l_cd >= 1 && l_cd <= 2 && L <= 4) {
        const dim3 block(16u, 4u);
        const unsigned int gx = static_cast<unsigned int>((ob_count + 3) / 4);
        const unsigned int gy = std::min<unsigned int>(
            65535u, static_cast<unsigned int>((ab_count + 15) / 16));
        with_coul([&](auto ctag) {
            constexpr bool kPure = decltype(ctag)::value;
            auto launch_low = [&](auto lp_tag, auto lcd_tag) {
                constexpr int kLp = decltype(lp_tag)::value;
                constexpr int kLcd = decltype(lcd_tag)::value;
                df_3c_d0_low_l_md_2d_kernel<kLp, kLcd, kPure><<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab_count, d_ob, ob_count, aux_on_bra,
                    mode_p, l_hi, mode_hi, l_lo, mode_lo,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_md_prim_pairs.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_md_prim_pairs.data(),
                    obs_e_offsets, obs_e_tilde,
                    rsh, prescale, tables_view, n2, n3, d_dst);
            };
            if (lp == 0 && l_cd == 1) launch_low(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            else if (lp == 0 && l_cd == 2) launch_low(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            else if (lp == 1 && l_cd == 1) launch_low(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            else if (lp == 1 && l_cd == 2) launch_low(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            else if (lp == 2 && l_cd == 1) launch_low(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
            else launch_low(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        });
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return true;
    }

    return false;
}

}  // namespace libaoint::gpu::detail
