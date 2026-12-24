// SPDX-License-Identifier: Apache-2.0
//
// Unified 3-centre Density-Fitting (`BraKet::xs_xx` / `xx_xs`, `d0..d2`) Rys
// VRR execution engine, translational-invariance center-omission selector, and
// 6-component `d1` / 21-component `d2` element evaluators shared across all
// Tier-1 serial and Tier-2 block-cooperative CUDA kernels.

#pragma once

#include "df/df_rys_2c_core.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Chooses the canonical center `drop_c in {0=P, 1=o_hi, 2=o_lo}` with largest
// angular momentum to omit via 3-centre translational invariance.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void choose_df3c_dropped_center_device(
    int lp,
    int l_hi,
    int l_lo,
    int& drop_c,
    int (&kept_c)[2]) noexcept
{
    drop_c = 0;
    int best_l = lp;
    if (l_hi > best_l) {
        drop_c = 1;
        best_l = l_hi;
    }
    if (l_lo > best_l) {
        drop_c = 2;
    }
    kept_c[0] = (drop_c == 0) ? 1 : 0;
    kept_c[1] = (drop_c == 2) ? 1 : 2;
}

// ---------------------------------------------------------------------------
// 3-centre DF Rys metadata & unified primitive-pair / root traversal
// ---------------------------------------------------------------------------
struct Df3cRysMeta {
    int lp;
    int l_hi;
    int l_lo;
    int drop_c;
    int c0;
    int c1;
    int lp_ext;
    int lhi_ext;
    int llo_ext;
    int nroots;
    int s_k;
    int s_l;
    int step_c[3];
};

template <int DerivOrder>
LIBAOINT_GPU_HOST_DEVICE inline Df3cRysMeta make_df3c_rys_meta(
    int lp,
    int l_hi,
    int l_lo) noexcept
{
    Df3cRysMeta m{};
    m.lp = lp;
    m.l_hi = l_hi;
    m.l_lo = l_lo;
    if constexpr (DerivOrder == 0) {
        m.drop_c = 0;
        m.c0 = 1;
        m.c1 = 2;
        m.lp_ext = lp;
        m.lhi_ext = l_hi;
        m.llo_ext = l_lo;
        m.nroots = (lp + l_hi + l_lo) / 2 + 1;
    } else {
        int kept[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, m.drop_c, kept);
        m.c0 = kept[0];
        m.c1 = kept[1];
        m.lp_ext = lp + ((m.drop_c != 0) ? DerivOrder : 0);
        m.lhi_ext = l_hi + ((m.drop_c != 1) ? DerivOrder : 0);
        m.llo_ext = l_lo + ((m.drop_c != 2) ? DerivOrder : 0);
        m.nroots = (lp + l_hi + l_lo + DerivOrder) / 2 + 1;
    }
    m.s_k = m.lp_ext + 1;
    m.s_l = (m.lhi_ext + 1) * m.s_k;
    m.step_c[0] = 1;
    m.step_c[1] = m.s_k;
    m.step_c[2] = m.s_l;
    return m;
}

template <int DerivOrder, typename ExecCtx, typename AccumPolicy>
LIBAOINT_GPU_HOST_DEVICE inline void for_each_df3c_rys_vrr_root_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellPairEntry& kp_entry,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const Df3cRysMeta& meta,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    ExecCtx& ctx,
    AccumPolicy& policy) noexcept
{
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

            const int total_roots =
                ctx.fill_roots(meta.nroots, T, rho, base_pref, rsh, tables);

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
                if constexpr (DerivOrder == 0) {
                    if (meta.lp == 0 && meta.l_hi == 0 && meta.l_lo == 0) {
                        ctx.set_s_only(r);
                        policy(ctx.vx(), ctx.vy(), ctx.vz(), two_a);
                        ctx.after_root();
                        continue;
                    }
                }
                const double tr = ctx.root_t2(r);
                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                ctx.build_vrr_3c(
                    meta.lp_ext, meta.lhi_ext, meta.llo_ext, r,
                    cx, cpx, kp.minus_first, kp.minus_second,
                    b10, b00, bp01);
                policy(ctx.vx(), ctx.vy(), ctx.vz(), two_a);
                ctx.after_root();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3-centre DF `d1` (6 active sets) and `d2` (21 active sets) element
// evaluators from 1D Rys VRR tables.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_df3c_d1_6_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& ch,
    const GpuCcaComp& cl,
    int s_k,
    int s_l,
    int c0,
    int st0,
    double ta0,
    int c1,
    int st1,
    double ta1,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d6_out)[6]) noexcept
{
    const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
    const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
    const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
    const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
    const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
    const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

    const double ix0 = Ix[ex];
    const double iy0 = Iy[ey];
    const double iz0 = Iz[ez];

    double dx0 = ta0 * Ix[ex + st0];
    if (pw_x[c0] > 0) dx0 = std::fma(-static_cast<double>(pw_x[c0]), Ix[ex - st0], dx0);
    double dy0 = ta0 * Iy[ey + st0];
    if (pw_y[c0] > 0) dy0 = std::fma(-static_cast<double>(pw_y[c0]), Iy[ey - st0], dy0);
    double dz0 = ta0 * Iz[ez + st0];
    if (pw_z[c0] > 0) dz0 = std::fma(-static_cast<double>(pw_z[c0]), Iz[ez - st0], dz0);

    double dx1 = ta1 * Ix[ex + st1];
    if (pw_x[c1] > 0) dx1 = std::fma(-static_cast<double>(pw_x[c1]), Ix[ex - st1], dx1);
    double dy1 = ta1 * Iy[ey + st1];
    if (pw_y[c1] > 0) dy1 = std::fma(-static_cast<double>(pw_y[c1]), Iy[ey - st1], dy1);
    double dz1 = ta1 * Iz[ez + st1];
    if (pw_z[c1] > 0) dz1 = std::fma(-static_cast<double>(pw_z[c1]), Iz[ez - st1], dz1);

    d6_out[0] = dx0 * iy0 * iz0;
    d6_out[1] = ix0 * dy0 * iz0;
    d6_out[2] = ix0 * iy0 * dz0;
    d6_out[3] = dx1 * iy0 * iz0;
    d6_out[4] = ix0 * dy1 * iz0;
    d6_out[5] = ix0 * iy0 * dz1;
}

LIBAOINT_GPU_HOST_DEVICE inline double df3c_vrr_d1_1d_device(
    const double* __restrict__ V,
    int e,
    int st,
    int pw,
    double ta) noexcept
{
    double v = ta * V[e + st];
    if (pw > 0) v = std::fma(-static_cast<double>(pw), V[e - st], v);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double df3c_vrr_d2_same_1d_device(
    const double* __restrict__ V,
    int e,
    int st,
    int pw,
    double ta,
    double fa2) noexcept
{
    double v = std::fma(-ta * static_cast<double>(2 * pw + 1), V[e], fa2 * V[e + 2 * st]);
    if (pw >= 2) v = std::fma(static_cast<double>(pw * (pw - 1)), V[e - 2 * st], v);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double df3c_vrr_d2_cross_1d_device(
    const double* __restrict__ V,
    int e,
    int s1,
    int p1,
    double a1,
    int s2,
    int p2,
    double a2,
    double fa12) noexcept
{
    double v = fa12 * V[e + s1 + s2];
    if (p2 > 0) v = std::fma(-a1 * static_cast<double>(p2), V[e + s1 - s2], v);
    if (p1 > 0) v = std::fma(-a2 * static_cast<double>(p1), V[e - s1 + s2], v);
    if (p1 > 0 && p2 > 0) {
        v = std::fma(static_cast<double>(p1 * p2), V[e - s1 - s2], v);
    }
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_df3c_d2_21_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& ch,
    const GpuCcaComp& cl,
    int s_k,
    int s_l,
    int c0,
    int st0,
    double ta0,
    int c1,
    int st1,
    double ta1,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d21_out)[21]) noexcept
{
    const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
    const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
    const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
    const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
    const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
    const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

    const double ix0 = Ix[ex];
    const double iy0 = Iy[ey];
    const double iz0 = Iz[ez];

    const double gx0 = df3c_vrr_d1_1d_device(Ix, ex, st0, pw_x[c0], ta0);
    const double gx1 = df3c_vrr_d1_1d_device(Iy, ey, st0, pw_y[c0], ta0);
    const double gx2 = df3c_vrr_d1_1d_device(Iz, ez, st0, pw_z[c0], ta0);

    const double gy0 = df3c_vrr_d1_1d_device(Ix, ex, st1, pw_x[c1], ta1);
    const double gy1 = df3c_vrr_d1_1d_device(Iy, ey, st1, pw_y[c1], ta1);
    const double gy2 = df3c_vrr_d1_1d_device(Iz, ez, st1, pw_z[c1], ta1);

    const double fa0 = ta0 * ta0;
    const double fa1 = ta1 * ta1;
    const double fa01 = ta0 * ta1;

    const double d2xx0 = df3c_vrr_d2_same_1d_device(Ix, ex, st0, pw_x[c0], ta0, fa0);
    const double d2xx1 = df3c_vrr_d2_same_1d_device(Iy, ey, st0, pw_y[c0], ta0, fa0);
    const double d2xx2 = df3c_vrr_d2_same_1d_device(Iz, ez, st0, pw_z[c0], ta0, fa0);

    const double d2yy0 = df3c_vrr_d2_same_1d_device(Ix, ex, st1, pw_x[c1], ta1, fa1);
    const double d2yy1 = df3c_vrr_d2_same_1d_device(Iy, ey, st1, pw_y[c1], ta1, fa1);
    const double d2yy2 = df3c_vrr_d2_same_1d_device(Iz, ez, st1, pw_z[c1], ta1, fa1);

    const double d2xy0 =
        df3c_vrr_d2_cross_1d_device(Ix, ex, st0, pw_x[c0], ta0, st1, pw_x[c1], ta1, fa01);
    const double d2xy1 =
        df3c_vrr_d2_cross_1d_device(Iy, ey, st0, pw_y[c0], ta0, st1, pw_y[c1], ta1, fa01);
    const double d2xy2 =
        df3c_vrr_d2_cross_1d_device(Iz, ez, st0, pw_z[c0], ta0, st1, pw_z[c1], ta1, fa01);

    const double iy_iz = iy0 * iz0;
    const double ix_iz = ix0 * iz0;
    const double ix_iy = ix0 * iy0;

    d21_out[0]  = d2xx0 * iy_iz;
    d21_out[1]  = gx0 * gx1 * iz0;
    d21_out[2]  = gx0 * iy0 * gx2;
    d21_out[3]  = d2xx1 * ix_iz;
    d21_out[4]  = ix0 * gx1 * gx2;
    d21_out[5]  = d2xx2 * ix_iy;

    d21_out[6]  = d2yy0 * iy_iz;
    d21_out[7]  = gy0 * gy1 * iz0;
    d21_out[8]  = gy0 * iy0 * gy2;
    d21_out[9]  = d2yy1 * ix_iz;
    d21_out[10] = ix0 * gy1 * gy2;
    d21_out[11] = d2yy2 * ix_iy;

    d21_out[12] = d2xy0 * iy_iz;
    d21_out[13] = gx0 * gy1 * iz0;
    d21_out[14] = gx0 * iy0 * gy2;
    d21_out[15] = gy0 * gx1 * iz0;
    d21_out[16] = d2xy1 * ix_iz;
    d21_out[17] = ix0 * gx1 * gy2;
    d21_out[18] = gy0 * iy0 * gx2;
    d21_out[19] = ix0 * gy1 * gx2;
    d21_out[20] = d2xy2 * ix_iy;
}

}  // namespace libaoint::gpu::detail
