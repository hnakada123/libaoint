// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for RI-CPHF / RI-CPKS and
// analytical RI-Hessian 2-centre & 3-centre Density-Fitting 1st nuclear
// derivative skeleton contractions over coordinate windows `[sub_c0, sub_c1)`:
//   - `contract_2c_deriv1_to_aux_pair_serial_device` (`BraKet::xs_xs`, `d1`)
//   - `contract_3c_deriv1_to_aux_serial_device` (`BraKet::xs_xx` / `xx_xs`, `d1`)
//   - `contract_3c_deriv1_from_aux_serial_device` (`BraKet::xs_xx` / `xx_xs`, `d1`).

#pragma once

#include "df/df_contraction_kernels.cuh"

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
// 1. 2-centre DF `d1` auxiliary matvec (`p > q`, `sp.atom != sq.atom`, `l <= 6`)
// ---------------------------------------------------------------------------
struct Df2cDeriv1ToAuxSerialPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    const double* cp_cart;
    const double* cq_cart;
    double* up_cart;
    double* uq_cart;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const double cp_a = cp_cart[ia];
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const double cq_b = cq_cart[ib_c];
                if (cp_a == 0.0 && cq_b == 0.0) continue;
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d1[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d1);
                const double vp0 = meta.sign_p * d1[0];
                const double vp1 = meta.sign_p * d1[1];
                const double vp2 = meta.sign_p * d1[2];

                up_cart[0 * np + ia] = std::fma(vp0, cq_b, up_cart[0 * np + ia]);
                up_cart[1 * np + ia] = std::fma(vp1, cq_b, up_cart[1 * np + ia]);
                up_cart[2 * np + ia] = std::fma(vp2, cq_b, up_cart[2 * np + ia]);

                uq_cart[0 * nq + ib_c] = std::fma(vp0, cp_a, uq_cart[0 * nq + ib_c]);
                uq_cart[1 * nq + ib_c] = std::fma(vp1, cp_a, uq_cart[1 * nq + ib_c]);
                uq_cart[2 * nq + ib_c] = std::fma(vp2, cp_a, uq_cart[2 * nq + ib_c]);
            }
        }
    }
};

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

    const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
    DfRysSerialCtx<64, 16> ctx;
    Df2cDeriv1ToAuxSerialPolicy policy{meta, np, nq, cp_cart, cq_cart, up_cart, uq_cart};
    for_each_df2c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, sq, aux_prim_pairs, meta, rsh, tables, ctx, policy);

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
// ---------------------------------------------------------------------------
struct Df3cDeriv1ToAuxSerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    const double* w_obs_cart;
    double* u6_cart;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
            for (int ic = 0; ic < n_lo; ++ic) {
                const double w = w_obs_cart[ib_c * n_lo + ic];
                if (w == 0.0) continue;
                const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
                    double d6[6];
                    eval_df3c_d1_6_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
                        Ix, Iy, Iz, d6);
                    for (int s = 0; s < 6; ++s) {
                        u6_cart[s * np + ia] =
                            std::fma(w, d6[s], u6_cart[s * np + ia]);
                    }
                }
            }
        }
    }
};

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
    const int np = gpu_ncart(lp);
    double u6_cart[6 * 28];
    double u6_ao[6 * 28];
    for (int idx = 0; idx < 6 * np; ++idx) u6_cart[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, s_hi.l, s_lo.l);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cDeriv1ToAuxSerialPolicy policy{
        meta, np, gpu_ncart(s_hi.l), gpu_ncart(s_lo.l), w_obs_cart, u6_cart};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    transform_xl_axis_serial_device(
        lp, static_cast<GpuAxisMode>(sp.axis_mode),
        6, 1, 1.0, *tables.fused_xform, u6_cart, u6_ao);

    const int dim_p = sp.dim_out;
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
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
// 3. 3-centre DF `d1` auxiliary-to-orbital matrix assembly (`l_aux <= 6, l_obs <= 5`)
// ---------------------------------------------------------------------------
struct Df3cDeriv1FromAuxSerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    int ncart_obs;
    const double* c_cart;
    double* j6_cart;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int ia = 0; ia < np; ++ia) {
            const double ca = c_cart[ia];
            if (ca == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic) {
                    const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                    double d6[6];
                    eval_df3c_d1_6_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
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
};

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
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart_obs = n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart_obs; ++idx) j6_cart[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cDeriv1FromAuxSerialPolicy policy{meta, np, n_hi, n_lo, ncart_obs, c_cart, j6_cart};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);
    const std::size_t mat_elems = nbf * nbf;

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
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
