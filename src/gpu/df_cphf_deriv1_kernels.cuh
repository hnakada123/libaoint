// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for RI-CPHF / RI-CPKS and
// analytical RI-Hessian 2-centre & 3-centre Density-Fitting 1st nuclear
// derivative skeleton contractions over coordinate windows `[sub_c0, sub_c1)`:
//   - `contract_2c_deriv1_to_aux*` (`BraKet::xs_xs`, `d1`, `l_P, l_Q <= 6`):
//       `w^(x)_P = sum_Q (d(P | Q)/dR_x) * c_Q`
//   - `contract_3c_deriv1_to_aux*` (`BraKet::xs_xx` / `xx_xs`, `d1`,
//     `l_aux <= 6, l_obs <= 5`):
//       `v^(x)_P = sum_{mu,nu} (d(P | mu nu)/dR_x) * D_{mu,nu}`
//   - `contract_3c_deriv1_from_aux*` (`BraKet::xs_xx` / `xx_xs`, `d1`,
//     `l_aux <= 6, l_obs <= 5`):
//       `J^(x),3c_{mu,nu} = sum_P c_P * (d(P | mu nu)/dR_x)`
//
// Exploits Cartesian separability and translational invariance so 3D/4D
// Cartesian intermediate tensors are never materialized.

#pragma once

#include "df_contraction_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// Collects up to 3 distinct nuclear atoms (`>= 0`) from `atoms_c[0..2]` whose
// coordinate triple `[3*atom, 3*atom + 3)` overlaps `[sub_c0, sub_c1)`.
LIBAOINT_GPU_HOST_DEVICE inline int collect_active_df3c_atoms_device(
    const int (&atoms_c)[3],
    std::size_t sub_c0,
    std::size_t sub_c1,
    int (&uniq_out)[3]) noexcept
{
    int n_uniq = 0;
    for (int s = 0; s < 3; ++s) {
        const int a = atoms_c[s];
        if (a < 0) continue;
        const auto c_lo = static_cast<std::size_t>(3 * a);
        if (c_lo + 3u <= sub_c0 || c_lo >= sub_c1) continue;
        bool seen = false;
        for (int k = 0; k < n_uniq; ++k) {
            if (uniq_out[k] == a) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            uniq_out[n_uniq++] = a;
        }
    }
    return n_uniq;
}

// ---------------------------------------------------------------------------
// 1. 2-centre DF `d1` auxiliary matvec (`p > q`, `sp.atom != sq.atom`,
//    `l_P, l_Q <= 6`, max 1D VRR `(6+1)*(6+2) = 56 <= 64`).
//    Used directly by Tier-1 GPU threads (`l_P + l_Q <= 3`) and host tests.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_2c_deriv1_to_aux_pair_serial_device(
    int p,
    int q,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ d_w_out) noexcept
{
    if (sub_c0 >= sub_c1) return;
    const GpuAuxShellEntry sp = aux_shells[p];
    const GpuAuxShellEntry sq = aux_shells[q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) return;

    bool need_p[3]{false, false, false};
    bool need_q[3]{false, false, false};
    bool any_need = false;
    for (int ax = 0; ax < 3; ++ax) {
        if (sp.atom >= 0) {
            const auto xp = static_cast<std::size_t>(3 * sp.atom + ax);
            need_p[ax] = (xp >= sub_c0 && xp < sub_c1);
        }
        if (sq.atom >= 0) {
            const auto xq = static_cast<std::size_t>(3 * sq.atom + ax);
            need_q[ax] = (xq >= sub_c0 && xq < sub_c1);
        }
        if (need_p[ax] || need_q[ax]) any_need = true;
    }
    if (!any_need) return;

    const int lp = sp.l;
    const int lq = sq.l;
    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);

    double tmp_p0[28], cp_cart_buf[28];
    double tmp_q0[28], cq_cart_buf[28];
    const double* cp_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, tmp_p0, cp_cart_buf);
    const double* cq_cart = load_aux_shell_weight_cart_serial_device(
        sq, d_c_aux, 1.0, *tables.fused_xform, tmp_q0, cq_cart_buf);

    double up_cart[3 * 28];
    double uq_cart[3 * 28];
    for (int idx = 0; idx < 3 * np; ++idx) up_cart[idx] = 0.0;
    for (int idx = 0; idx < 3 * nq; ++idx) uq_cart[idx] = 0.0;

    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 1 : 0);
    const int lq_ext = lq + (X == 1 ? 1 : 0);
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;
    const double sign_p = (X == 0) ? 1.0 : -1.0;
    const int nroots = (lp + lq + 1) / 2 + 1;  // <= 7

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = aux_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    lp_ext, 0, lq_ext, 0, 1.0,
                    cx[0] * tr, cx[0] * tr, -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lq_ext, 0, prefW_arr[r],
                    cx[1] * tr, cx[1] * tr, -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lq_ext, 0, 1.0,
                    cx[2] * tr, cx[2] * tr, -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    const double cp_a = cp_cart[ia];
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const double cq_b = cq_cart[ib_c];
                        if (cp_a == 0.0 && cq_b == 0.0) continue;
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d1[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d1);
                        const double vp0 = sign_p * d1[0];
                        const double vp1 = sign_p * d1[1];
                        const double vp2 = sign_p * d1[2];

                        up_cart[0 * np + ia] = std::fma(vp0, cq_b, up_cart[0 * np + ia]);
                        up_cart[1 * np + ia] = std::fma(vp1, cq_b, up_cart[1 * np + ia]);
                        up_cart[2 * np + ia] = std::fma(vp2, cq_b, up_cart[2 * np + ia]);

                        uq_cart[0 * nq + ib_c] = std::fma(vp0, cp_a, uq_cart[0 * nq + ib_c]);
                        uq_cart[1 * nq + ib_c] = std::fma(vp1, cp_a, uq_cart[1 * nq + ib_c]);
                        uq_cart[2 * nq + ib_c] = std::fma(vp2, cp_a, uq_cart[2 * nq + ib_c]);
                    }
                }
            }
        }
    }

    double up_ao[3 * 28];
    double uq_ao[3 * 28];
    transform_xl_axis_serial_device(
        lp, static_cast<GpuAxisMode>(sp.axis_mode),
        3, 1, prescale, *tables.fused_xform, up_cart, up_ao);
    transform_xl_axis_serial_device(
        lq, static_cast<GpuAxisMode>(sq.axis_mode),
        3, 1, prescale, *tables.fused_xform, uq_cart, uq_ao);

    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    const auto bf_q = static_cast<std::size_t>(sq.bf_offset);

    for (int ax = 0; ax < 3; ++ax) {
        if (need_p[ax]) {
            const std::size_t rel =
                static_cast<std::size_t>(3 * sp.atom + ax) - sub_c0;
            double* dst = d_w_out + rel * naux;
            for (int a = 0; a < dim_p; ++a) {
                const double v = up_ao[ax * dim_p + a];
                if (v != 0.0) gpu_atomic_add_f64(dst + bf_p + static_cast<std::size_t>(a), v);
            }
            for (int b = 0; b < dim_q; ++b) {
                const double v = uq_ao[ax * dim_q + b];
                if (v != 0.0) gpu_atomic_add_f64(dst + bf_q + static_cast<std::size_t>(b), v);
            }
        }
        if (need_q[ax]) {
            const std::size_t rel =
                static_cast<std::size_t>(3 * sq.atom + ax) - sub_c0;
            double* dst = d_w_out + rel * naux;
            for (int a = 0; a < dim_p; ++a) {
                const double v = -up_ao[ax * dim_p + a];
                if (v != 0.0) gpu_atomic_add_f64(dst + bf_p + static_cast<std::size_t>(a), v);
            }
            for (int b = 0; b < dim_q; ++b) {
                const double v = -uq_ao[ax * dim_q + b];
                if (v != 0.0) gpu_atomic_add_f64(dst + bf_q + static_cast<std::size_t>(b), v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. 3-centre DF `d1` density-to-auxiliary projection (`l_aux <= 6, l_obs <= 5`)
//    `v^(x)_P += sum_{mu in i, nu in j} (d(P | mu nu)/dR_x) * W_{mu,nu}`.
//    Used directly by Tier-1 GPU threads (`L_total <= 3`, `VrrCap = 64`) and
//    host tests (`VrrCap = 392`).
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_deriv1_to_aux_serial_device(
    const Df3cContractTask& task,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_v_out) noexcept
{
    if (sub_c0 >= sub_c1) return;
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

    const double* w_obs_cart = load_obs_pair_folded_weight_serial_device(
        kp_entry.i, kp_entry.j, s_hi, s_lo, d_D, nbf,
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

    double u6_cart[6 * 28];
    double u6_ao[6 * 28];
    for (int idx = 0; idx < 6 * np; ++idx) u6_cart[idx] = 0.0;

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

                for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                    const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                    for (int ic = 0; ic < n_lo; ++ic) {
                        const double w = w_obs_cart[ib_c * n_lo + ic];
                        if (w == 0.0) continue;
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        for (int ia = 0; ia < np; ++ia) {
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d6);
                            for (int s = 0; s < 6; ++s) {
                                u6_cart[s * np + ia] =
                                    std::fma(w, d6[s], u6_cart[s * np + ia]);
                            }
                        }
                    }
                }
            }
        }
    }

    transform_xl_axis_serial_device(
        lp, static_cast<GpuAxisMode>(sp.axis_mode),
        6, 1, 1.0, *tables.fused_xform, u6_cart, u6_ao);

    const int dim_p = sp.dim_out;
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        if (sig0 == 0 && sig1 == 0) continue;

        for (int ax = 0; ax < 3; ++ax) {
            const auto x = static_cast<std::size_t>(3 * A + ax);
            if (x < sub_c0 || x >= sub_c1) continue;
            double* dst = d_v_out + (x - sub_c0) * naux + bf_p;
            const double* u0 = u6_ao + (0 + ax) * dim_p;
            const double* u1 = u6_ao + (3 + ax) * dim_p;
            for (int a = 0; a < dim_p; ++a) {
                const double val =
                    static_cast<double>(sig0) * u0[a] +
                    static_cast<double>(sig1) * u1[a];
                if (val != 0.0) {
                    gpu_atomic_add_f64(dst + static_cast<std::size_t>(a), val);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 3-centre DF `d1` auxiliary-to-orbital matrix assembly
//    (`l_aux <= 6, l_obs <= 5`):
//    `J^(x),3c_{mu,nu} += sum_{p in P} c_p * (d(p | mu nu)/dR_x)`.
//    `j6_cart` has capacity `6 * n_hi * n_lo` (`<= 6 * 441 = 2646`),
//    `j_buf0`, `j_buf1` each have capacity `n_hi * n_lo` (`<= 441`).
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_deriv1_from_aux_serial_device(
    const Df3cContractTask& task,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ j6_cart,
    double* __restrict__ j_buf0,
    double* __restrict__ j_buf1,
    double* __restrict__ d_J_out) noexcept
{
    if (sub_c0 >= sub_c1) return;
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

    double c_buf0[28];
    double c_buf1[28];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);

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
    const int ncart_obs = n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart_obs; ++idx) j6_cart[idx] = 0.0;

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

                for (int ia = 0; ia < np; ++ia) {
                    const double ca = c_cart[ia];
                    if (ca == 0.0) continue;
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d6);
                            const int obs_elem = ib_c * n_lo + ic;
                            for (int s = 0; s < 6; ++s) {
                                j6_cart[s * ncart_obs + obs_elem] = std::fma(
                                    ca, d6[s], j6_cart[s * ncart_obs + obs_elem]);
                            }
                        }
                    }
                }
            }
        }
    }

    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);
    const std::size_t mat_elems = nbf * nbf;

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        if (sig0 == 0 && sig1 == 0) continue;

        for (int ax = 0; ax < 3; ++ax) {
            const auto x = static_cast<std::size_t>(3 * A + ax);
            if (x < sub_c0 || x >= sub_c1) continue;

            const double* j0 = j6_cart + (0 + ax) * ncart_obs;
            const double* j1 = j6_cart + (3 + ax) * ncart_obs;
            for (int idx = 0; idx < ncart_obs; ++idx) {
                j_buf0[idx] =
                    static_cast<double>(sig0) * j0[idx] +
                    static_cast<double>(sig1) * j1[idx];
            }

            const double* j_blk = transform_2c_axes_serial_device(
                l_hi, l_lo,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, j_buf0, j_buf1);

            double* J_plane = d_J_out + (x - sub_c0) * mat_elems;
            for (int a = 0; a < dim_hi; ++a) {
                const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                for (int b = 0; b < dim_lo; ++b) {
                    const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                    const double val = j_blk[a * dim_lo + b];
                    if (val == 0.0) continue;
                    gpu_atomic_add_f64(J_plane + mu * nbf + nu, val);
                    if (!same_obs) {
                        gpu_atomic_add_f64(J_plane + nu * nbf + mu, val);
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
