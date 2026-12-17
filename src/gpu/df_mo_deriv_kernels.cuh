// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 16 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`) MO-space 1st / 2nd nuclear derivative
// contractions and 1st nuclear derivative 2-index MO transformations:
//   - `contract_3c_mo_deriv1*` (`d1`, `l_aux <= 6, l_obs <= 5`):
//       `grad[x] += sum_{P,mu,nu} (sum_{p,q} C_bra[mu,p] Gamma[P,p,q] C_ket[nu,q]) d(P|mu nu)/dR_x`
//   - `contract_3c_mo_deriv2*` (`d2`, `l_aux <= 5, l_obs <= 4`):
//       `hess[x,y] += sum_{P,mu,nu} (sum_{p,q} C_bra[mu,p] Gamma[P,p,q] C_ket[nu,q]) d^2(P|mu nu)/(dR_x dR_y)`
//   - `contract_3c_mo_transform_deriv1*` (`d1`, `l_aux <= 6, l_obs <= 5`):
//       `B_mo_deriv[x, P, p, q] = sum_{mu,nu} (d(P|mu nu)/dR_x) C_bra[mu,p] C_ket[nu,q]`.

#pragma once

#include "df_cphf_deriv1_kernels.cuh"
#include "df_mo_rik_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDfMoDerivThreads = 128;
inline constexpr int kDfMoDerivGemmThreads = 256;
inline constexpr int kDfMoDerivSmallCartCap = 1680;  // 35.73 KB static shared memory
inline constexpr int kDfMoTransD1SmallCartCap = 324; // 6*324 + 2*324 -> 29.73 KB static shared memory
inline constexpr int kDfMoTransD1Tier2TileQ = 16;    // 2 * 21 * 16 = 672 <= 1176 doubles in s_vrr

// ---------------------------------------------------------------------------
// 1. Serial 3-axis transposed weight transformation
//    `[dim_p, dim_hi, dim_lo] -> [np, n_hi, n_lo]`
//    (`W_cart = prescale * (T_p^T (x) T_hi^T (x) T_lo^T) W_ao`), exact adjoint
//    of `transform_3c_axes_serial_device`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_3c_weight_transpose_serial_device(
    int la,
    int lb,
    int lc,
    GpuAxisMode ma,
    GpuAxisMode mb,
    GpuAxisMode mc,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[3] = {la, lb, lc};
    const GpuAxisMode m_arr[3] = {ma, mb, mc};
    int dims[3] = {
        gpu_axis_output_dim(la, ma),
        gpu_axis_output_dim(lb, mb),
        gpu_axis_output_dim(lc, mc),
    };

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 2; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
        transform_xl_axis_transpose_serial_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        dims[ax] = gpu_ncart(l);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2];
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

#if defined(__CUDACC__) || defined(__CUDA__)
// Block-cooperative (128 threads, atomic-free) single-axis transposed weight
// transformation `GpuAxisMode (dim_out) -> xl_cartesian (dim_cart)`.
__device__ inline void transform_df3c_axis_transpose_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_cart = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_cart * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total;
                     idx += kDfMoDerivThreads) {
                    dst[idx] = src[idx];
                }
            }
        } else {
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < total;
                 idx += kDfMoDerivThreads) {
                dst[idx] = scale * src[idx];
            }
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_cart * inner;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < total;
             idx += kDfMoDerivThreads) {
            const int c = (idx / inner) % dim_cart;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int outer_inner = outer * inner;
    for (int oi = static_cast<int>(threadIdx.x);
         oi < outer_inner;
         oi += kDfMoDerivThreads) {
        const int o = oi / inner;
        const int in = oi % inner;
        const double* s_blk = src + o * dim_out * inner + in;
        double* d_blk = dst + o * dim_cart * inner + in;
        for (int c = 0; c < dim_cart; ++c) {
            d_blk[c * inner] = 0.0;
        }
        for (int r = 0; r < dim_out; ++r) {
            const double sv = scale * s_blk[r * inner];
            if (sv == 0.0) continue;
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            for (int p = p0; p < p1; ++p) {
                const int col = csr.cols[p];
                d_blk[col * inner] = std::fma(sv, csr.vals[p], d_blk[col * inner]);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// 2. Host/device reference half-backtransform building block:
//    `U_sub[(P_rel * nbf + mu) * sub_nket + q] =
//         sum_{p = 0..nmo_bra-1} C_bra[mu * nmo_bra + p] * Gamma_sub[(P_rel * nmo_bra + p) * sub_nket + q]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void df_mo_half_backtransform_serial_device(
    const double* __restrict__ C_bra,
    const double* __restrict__ Gamma_sub,
    std::size_t sub_naux,
    std::size_t nbf,
    std::size_t nmo_bra,
    std::size_t sub_nket,
    double* __restrict__ U_sub_out) noexcept
{
    for (std::size_t P_rel = 0; P_rel < sub_naux; ++P_rel) {
        const double* G_P = Gamma_sub + P_rel * nmo_bra * sub_nket;
        double* U_P = U_sub_out + P_rel * nbf * sub_nket;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            const double* cb_row = C_bra + mu * nmo_bra;
            double* u_row = U_P + mu * sub_nket;
            for (std::size_t q = 0; q < sub_nket; ++q) u_row[q] = 0.0;
            for (std::size_t p = 0; p < nmo_bra; ++p) {
                const double cbp = cb_row[p];
                if (cbp == 0.0) continue;
                const double* g_row = G_P + p * sub_nket;
                for (std::size_t q = 0; q < sub_nket; ++q) {
                    u_row[q] = std::fma(cbp, g_row[q], u_row[q]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Folded canonical 3-centre MO->AO->Cartesian triplet weight builder:
//    Forms `W^AO[a, b, c]` on canonical orbital pair `(sh_hi >= sh_lo)` from
//    `U_sub[sub_naux, nbf, sub_nket]` and `C_ket_sub[nbf, sub_nket]`, then
//    applies 3-axis transposed transformation into `[np, n_hi, n_lo]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_df3c_mo_folded_weight_serial_device(
    std::size_t aux_bf_base,
    const GpuAuxShellEntry& sp,
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (sh_hi == sh_lo);
    const std::size_t u_p_stride = nbf * sub_nket;

    for (int a = 0; a < dim_p; ++a) {
        const double* U_P = d_U_sub + (rel_bf_p + static_cast<std::size_t>(a)) * u_p_stride;
        for (int b = 0; b < dim_hi; ++b) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
            const double* u_mu = U_P + mu * sub_nket;
            const double* ck_mu = d_C_ket_sub + mu * sub_nket;
            for (int c = 0; c < dim_lo; ++c) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                const double* ck_nu = d_C_ket_sub + nu * sub_nket;
                double sum = 0.0;
                for (std::size_t q = 0; q < sub_nket; ++q) {
                    sum = std::fma(u_mu[q], ck_nu[q], sum);
                }
                if (!same_obs) {
                    const double* u_nu = U_P + nu * sub_nket;
                    for (std::size_t q = 0; q < sub_nket; ++q) {
                        sum = std::fma(u_nu[q], ck_mu[q], sum);
                    }
                }
                w_buf0[(a * dim_hi + b) * dim_lo + c] = sum;
            }
        }
    }

    return transform_3c_weight_transpose_serial_device(
        sp.l, s_hi.l, s_lo.l,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, ftab, w_buf0, w_buf1);
}

// ---------------------------------------------------------------------------
// 4. Serial host/device 3c MO-space `d1` nuclear gradient contraction
//    (`l_aux <= 6, l_obs <= 5`). Used directly by Tier-1 GPU threads
//    (`L_total <= 3`, `VrrCap = 64`, `w_buf0/1` size 36) and host tests.
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_deriv1_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    if (sub_nket == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;
    if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) return;

    const double* w_cart = load_df3c_mo_folded_weight_serial_device(
        aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    int drop_c = 0;
    int kept_c[2] = {1, 2};
    choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
    const int c0 = kept_c[0];
    const int c1 = kept_c[1];

    const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
    const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
    const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);

    const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;  // <= 9
    const int s_k = lp_ext + 1;
    const int s_l = (lhi_ext + 1) * s_k;
    const int step_c[3] = {1, s_k, s_l};

    double t2_arr[18];
    double prefW_arr[18];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];
    double acc6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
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
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const double w = w_cart[(ia * n_hi + ib_c) * n_lo + ic];
                            if (w == 0.0) continue;
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d6);
                            for (int s = 0; s < 6; ++s) {
                                acc6[s] = std::fma(w, d6[s], acc6[s]);
                            }
                        }
                    }
                }
            }
        }
    }

    scatter_df3c_d1_contracted_grad_atomic_device(
        atoms_c[c0], atoms_c[c1], atoms_c[drop_c], acc6, d_grad);
}

// ---------------------------------------------------------------------------
// 5. Serial host/device 3c MO-space `d2` nuclear Hessian contraction
//    (`l_aux <= 5, l_obs <= 4`). Used directly by Tier-1 GPU threads
//    (`L_total <= 2`, `VrrCap = 64`, `w_buf0/1` size 27) and host tests.
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_deriv2_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    if (sub_nket == 0 || ncoords == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;
    if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) return;

    const double* w_cart = load_df3c_mo_folded_weight_serial_device(
        aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    int drop_c = 0;
    int kept_c[2] = {1, 2};
    choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
    const int c0 = kept_c[0];
    const int c1 = kept_c[1];

    const int lp_ext = lp + ((drop_c != 0) ? 2 : 0);
    const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
    const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);

    const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;  // <= 8
    const int s_k = lp_ext + 1;
    const int s_l = (lhi_ext + 1) * s_k;
    const int step_c[3] = {1, s_k, s_l};

    double t2_arr[18];
    double prefW_arr[18];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];
    double acc21[21]{};

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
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
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const double w = w_cart[(ia * n_hi + ib_c) * n_lo + ic];
                            if (w == 0.0) continue;
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            double d21[21];
                            eval_df3c_d2_21_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d21);
                            for (int s = 0; s < 21; ++s) {
                                acc21[s] = std::fma(w, d21[s], acc21[s]);
                            }
                        }
                    }
                }
            }
        }
    }

    scatter_df3c_d2_contracted_hess_atomic_device(
        atoms_c[c0], atoms_c[c1], atoms_c[drop_c], ncoords, acc21, d_hess);
}

// ---------------------------------------------------------------------------
// 6. Serial host/device 1-pass 3c `d1` 2-index MO transformation
//    (`l_aux <= 6, l_obs <= 5`):
//    `B_mo_deriv[((x - sub_c0) * sub_naux + P_rel) * (sub_nbra * sub_nket) + p * sub_nket + q]
//         += sum_{mu, nu} (d(P | mu nu)/dR_x) C_bra[mu, p] C_ket[nu, q]`.
// ---------------------------------------------------------------------------
template <int VrrCap = 392, int MaxObsDim = 21>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_transform_deriv1_serial_device(
    const Df3cContractTask& task,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart6,
    double* __restrict__ work0,
    double* __restrict__ work1,
    double* __restrict__ d_B_mo_deriv_out) noexcept
{
    if (sub_c0 >= sub_c1 || sub_naux == 0 || sub_nbra == 0 || sub_nket == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    int uniq_atoms[3]{-1, -1, -1};
    const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
    if (n_uniq <= 0) return;

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    int drop_c = 0;
    int kept_c[2] = {1, 2};
    choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
    const int c0 = kept_c[0];
    const int c1 = kept_c[1];

    const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
    const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
    const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart3; ++idx) cart6[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;  // <= 9
    const int s_k = lp_ext + 1;
    const int s_l = (lhi_ext + 1) * s_k;
    const int step_c[3] = {1, s_k, s_l};

    double t2_arr[18];
    double prefW_arr[18];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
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
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                int elem = 0;
                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic, ++elem) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d6);
                            for (int s = 0; s < 6; ++s) {
                                cart6[s * ncart3 + elem] += d6[s];
                            }
                        }
                    }
                }
            }
        }
    }

    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);
    const std::size_t mo_pair_elems = sub_nbra * sub_nket;
    const std::size_t coord_plane_elems = sub_naux * mo_pair_elems;

    double t1[MaxObsDim * kDf3cMoSerialTileQ];
    double t2[MaxObsDim * kDf3cMoSerialTileQ];

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        if (sig0 == 0 && sig1 == 0) continue;

        for (int ax = 0; ax < 3; ++ax) {
            const auto x = static_cast<std::size_t>(3 * A + ax);
            if (x < sub_c0 || x >= sub_c1) continue;

            const double* src0 = cart6 + (0 + ax) * ncart3;
            const double* src1 = cart6 + (3 + ax) * ncart3;
            for (int idx = 0; idx < ncart3; ++idx) {
                work0[idx] =
                    static_cast<double>(sig0) * src0[idx] +
                    static_cast<double>(sig1) * src1[idx];
            }

            const double* blk = transform_3c_axes_serial_device(
                lp, l_hi, l_lo,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, work0, work1);

            double* coord_dst = d_B_mo_deriv_out + (x - sub_c0) * coord_plane_elems;

            for (std::size_t q0 = 0;
                 q0 < sub_nket;
                 q0 += static_cast<std::size_t>(kDf3cMoSerialTileQ)) {
                const std::size_t rem_q = sub_nket - q0;
                const int q_cnt = static_cast<int>(
                    rem_q < static_cast<std::size_t>(kDf3cMoSerialTileQ)
                        ? rem_q
                        : static_cast<std::size_t>(kDf3cMoSerialTileQ));

                for (int a = 0; a < dim_p; ++a) {
                    const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                    const double* blk_a = blk + a * dim_hi * dim_lo;

                    for (int b = 0; b < dim_hi; ++b) {
                        double acc[kDf3cMoSerialTileQ]{};
                        const double* row_ab = blk_a + b * dim_lo;
                        for (int c = 0; c < dim_lo; ++c) {
                            const double v = row_ab[c];
                            const double* ck =
                                d_C_ket + (bf_lo + static_cast<std::size_t>(c)) * sub_nket + q0;
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                acc[qt] = std::fma(v, ck[qt], acc[qt]);
                            }
                        }
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            t1[b * kDf3cMoSerialTileQ + qt] = acc[qt];
                        }
                    }

                    if (!same_obs) {
                        for (int c = 0; c < dim_lo; ++c) {
                            double acc[kDf3cMoSerialTileQ]{};
                            for (int b = 0; b < dim_hi; ++b) {
                                const double v = blk_a[b * dim_lo + c];
                                const double* ck =
                                    d_C_ket + (bf_hi + static_cast<std::size_t>(b)) * sub_nket + q0;
                                for (int qt = 0; qt < q_cnt; ++qt) {
                                    acc[qt] = std::fma(v, ck[qt], acc[qt]);
                                }
                            }
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                t2[c * kDf3cMoSerialTileQ + qt] = acc[qt];
                            }
                        }
                    }

                    double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                    for (std::size_t p = 0; p < sub_nbra; ++p) {
                        double out_q[kDf3cMoSerialTileQ]{};
                        for (int b = 0; b < dim_hi; ++b) {
                            const double cb =
                                d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                out_q[qt] =
                                    std::fma(cb, t1[b * kDf3cMoSerialTileQ + qt], out_q[qt]);
                            }
                        }
                        if (!same_obs) {
                            for (int c = 0; c < dim_lo; ++c) {
                                const double cb =
                                    d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                                for (int qt = 0; qt < q_cnt; ++qt) {
                                    out_q[qt] =
                                        std::fma(cb, t2[c * kDf3cMoSerialTileQ + qt], out_q[qt]);
                                }
                            }
                        }
                        double* dst_row = dst_plane + p * sub_nket;
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            if (out_q[qt] != 0.0) {
                                gpu_atomic_add_f64(dst_row + qt, out_q[qt]);
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
