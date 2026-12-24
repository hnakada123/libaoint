// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for 2-centre (`BraKet::xs_xs`) and
// 3-centre (`BraKet::xs_xx`, `BraKet::xx_xs`) Density-Fitting (DF / RI)
// Coulomb and range-separated Coulomb integral blocks:
//   - 2c DF (`d0`, `l_P, l_Q <= 7`; `d1`, `l_P, l_Q <= 6`; `d2`, `l_P, l_Q <= 5`)
//   - 3c DF (`d0`, `l_aux <= 7, l_obs <= 6`; `d1`, `l_aux <= 6, l_obs <= 5`;
//            `d2`, `l_aux <= 5, l_obs <= 4`)
//   - Direct 2c DF `d1` / `d2` pair contractions.

#pragma once

#include "df_rys_3c_core.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Serial 2-axis `xl_cartesian` -> `GpuAxisMode` transformation + `prescale`
// for `[na, nb]` -> `[dim_a, dim_b]` (`l_a, l_b <= 7`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_2c_axes_serial_device(
    int la,
    int lb,
    GpuAxisMode ma,
    GpuAxisMode mb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = buf0;
    double* nxt = buf1;
    int dim_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_serial_device(lb, mb, na, 1, prescale, ftab, cur, nxt);
        dim_b = gpu_axis_output_dim(lb, mb);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_serial_device(
            la, ma, 1, dim_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = na * dim_b;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Serial 3-axis `xl_cartesian` -> `GpuAxisMode` transformation + `prescale`
// for `[na, nb, nc]` -> `[dim_a, dim_b, dim_c]` (`la <= 7, lb <= 6, lc <= 6`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_3c_axes_serial_device(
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
    int dims[3] = {gpu_ncart(la), gpu_ncart(lb), gpu_ncart(lc)};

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
        int outer = 1, inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
        transform_xl_axis_serial_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        dims[ax] = gpu_axis_output_dim(l, mode);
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

// ---------------------------------------------------------------------------
// Host/device single-thread 2c DF evaluator (`(P | Q)`, `lP, lQ <= 7`)
// Used directly by Tier-1 GPU threads (`lP + lQ <= 4`) and host unit tests.
// ---------------------------------------------------------------------------
struct Df2cD0SerialAccumPolicy {
    int lp;
    int lq;
    int np;
    int nq;
    int s_k;
    double* cart_buf0;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(lp, ia);
            double* row = cart_buf0 + ia * nq;
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                const double vx = Ix[cq.lx * s_k + cp.lx];
                const double vy = Iy[cq.ly * s_k + cp.ly];
                const double vz = Iz[cq.lz * s_k + cp.lz];
                row[ib_c] = std::fma(vx * vy, vz, row[ib_c]);
            }
        }
    }
};

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_2c_pair_serial_device(
    const Df2cTask& task,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ cart_buf0,
    double* __restrict__ cart_buf1,
    double* __restrict__ out_mat) noexcept
{
    const GpuAuxShellEntry sp = bra_shells[task.p];
    const GpuAuxShellEntry sq = ket_shells[task.q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) return;

    const int lp = sp.l;
    const int lq = sq.l;
    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int ncart2 = np * nq;
    for (int idx = 0; idx < ncart2; ++idx) cart_buf0[idx] = 0.0;

    const Df2cRysMeta meta = make_df2c_rys_meta<0>(lp, lq);
    DfRysSerialCtx<64, 16> ctx;
    Df2cD0SerialAccumPolicy policy{lp, lq, np, nq, meta.s_k, cart_buf0};
    for_each_df2c_rys_vrr_root_device<0>(
        sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

    const double* blk = transform_2c_axes_serial_device(
        lp, lq,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(sq.axis_mode),
        prescale, *tables.fused_xform, cart_buf0, cart_buf1);

    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const auto row0 = static_cast<std::size_t>(task.row_off);
    const auto col0 = static_cast<std::size_t>(task.col_off);

    for (int a = 0; a < dim_p; ++a) {
        double* dst = out_mat + (row0 + static_cast<std::size_t>(a)) * nbf_sub_ket + col0;
        const double* src = blk + a * dim_q;
        for (int b = 0; b < dim_q; ++b) dst[b] = src[b];
    }
    if (task.mirror_row_off >= 0) {
        const auto mrow0 = static_cast<std::size_t>(task.mirror_row_off);
        const auto mcol0 = static_cast<std::size_t>(task.mirror_col_off);
        for (int a = 0; a < dim_p; ++a) {
            const double* src = blk + a * dim_q;
            for (int b = 0; b < dim_q; ++b) {
                out_mat[(mrow0 + static_cast<std::size_t>(b)) * nbf_sub_ket +
                        (mcol0 + static_cast<std::size_t>(a))] = src[b];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Scatter helper for a transformed 3-centre `[dim_p, dim_hi, dim_lo]` tile
// into `[n1, n2, n3]` output plane for either `BraKet::xs_xx` (`aux_on_bra`)
// or `BraKet::xx_xs` (`!aux_on_bra`), handling `swapped_obs` and `d0` mirror.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_3c_tile_element_device(
    bool aux_on_bra,
    bool swapped_obs,
    int dim_p,
    int dim_hi,
    int dim_lo,
    int r1,
    int r2,
    int r3,
    int mirror_r_o1,
    int mirror_r_o2,
    std::size_t n2,
    std::size_t n3,
    int idx,
    double val,
    double* __restrict__ out_plane) noexcept
{
    const int bc_stride = dim_hi * dim_lo;
    const int a_aux = idx / bc_stride;
    const int rem = idx % bc_stride;
    const int b_hi = rem / dim_lo;
    const int c_lo = rem % dim_lo;
    (void)dim_p;

    const int idx_o1 = swapped_obs ? c_lo : b_hi;
    const int idx_o2 = swapped_obs ? b_hi : c_lo;

    if (aux_on_bra) {
        const std::size_t i1 = static_cast<std::size_t>(r1 + a_aux);
        const std::size_t i2 = static_cast<std::size_t>(r2 + idx_o1);
        const std::size_t i3 = static_cast<std::size_t>(r3 + idx_o2);
        out_plane[(i1 * n2 + i2) * n3 + i3] = val;
        if (mirror_r_o1 >= 0) {
            const std::size_t m2 = static_cast<std::size_t>(mirror_r_o1 + idx_o2);
            const std::size_t m3 = static_cast<std::size_t>(mirror_r_o2 + idx_o1);
            out_plane[(i1 * n2 + m2) * n3 + m3] = val;
        }
    } else {
        const std::size_t i1 = static_cast<std::size_t>(r1 + idx_o1);
        const std::size_t i2 = static_cast<std::size_t>(r2 + idx_o2);
        const std::size_t i3 = static_cast<std::size_t>(r3 + a_aux);
        out_plane[(i1 * n2 + i2) * n3 + i3] = val;
        if (mirror_r_o1 >= 0) {
            const std::size_t m1 = static_cast<std::size_t>(mirror_r_o1 + idx_o2);
            const std::size_t m2 = static_cast<std::size_t>(mirror_r_o2 + idx_o1);
            out_plane[(m1 * n2 + m2) * n3 + i3] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// Host/device single-thread 3c DF `d0` evaluator (`l_aux <= 7, l_obs <= 6`)
// Used by Tier-1 GPU threads (`L_total <= 4`, max Cartesian = 54) and host tests.
// ---------------------------------------------------------------------------
struct Df3cD0CartSerialAccumPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int np;
    int n_hi;
    int n_lo;
    int s_k;
    int s_l;
    double* cart_buf0;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&)[3]) const noexcept
    {
        int out_idx = 0;
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                const int base_x = ch.lx * s_k + cp.lx;
                const int base_y = ch.ly * s_k + cp.ly;
                const int base_z = ch.lz * s_k + cp.lz;
                for (int ic = 0; ic < n_lo; ++ic, ++out_idx) {
                    const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                    const double vx = Ix[cl.lx * s_l + base_x];
                    const double vy = Iy[cl.ly * s_l + base_y];
                    const double vz = Iz[cl.lz * s_l + base_z];
                    cart_buf0[out_idx] = std::fma(vx * vy, vz, cart_buf0[out_idx]);
                }
            }
        }
    }
};

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_3c_d0_serial_device(
    const Df3cTask& task,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ cart_buf0,
    double* __restrict__ cart_buf1,
    double* __restrict__ out_plane) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < ncart3; ++idx) cart_buf0[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 20> ctx;
    Df3cD0CartSerialAccumPolicy policy{lp, l_hi, l_lo, np, n_hi, n_lo, meta.s_k, meta.s_l, cart_buf0};
    for_each_df3c_rys_vrr_root_device<0>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    const double* blk = transform_3c_axes_serial_device(
        lp, l_hi, l_lo,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart_buf0, cart_buf1);

    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const int total_out = dim_p * dim_hi * dim_lo;
    const bool swapped = (task.swapped_obs != 0u);

    for (int idx = 0; idx < total_out; ++idx) {
        scatter_3c_tile_element_device(
            aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
            task.r1, task.r2, task.r3, task.mirror_r_o1, task.mirror_r_o2,
            n2, n3, idx, blk[idx], out_plane);
    }
}

// ---------------------------------------------------------------------------
// Host/device single-thread 3c DF `d1` evaluator (`nsets = 9`,
// `l_aux <= 6, l_obs <= 5`) with translational-invariance center omission.
// ---------------------------------------------------------------------------
struct Df3cD1Cart6SerialAccumPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    int ncart3;
    double* cart6;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        int out_idx = 0;
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic, ++out_idx) {
                    const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                    double d6[6];
                    eval_df3c_d1_6_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
                        Ix, Iy, Iz, d6);
                    for (int s = 0; s < 6; ++s) {
                        cart6[s * ncart3 + out_idx] += d6[s];
                    }
                }
            }
        }
    }
};

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_3c_d1_serial_device(
    const Df3cTask& task,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ cart6,
    double* __restrict__ xform_tmp,
    double* __restrict__ out_tensor) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart3; ++idx) cart6[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cD1Cart6SerialAccumPolicy policy{meta, np, n_hi, n_lo, ncart3, cart6};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
    const GpuAxisMode mhi = static_cast<GpuAxisMode>(s_hi.axis_mode);
    const GpuAxisMode mlo = static_cast<GpuAxisMode>(s_lo.axis_mode);
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const int total_out = dim_p * dim_hi * dim_lo;

    const double* xformed[6];
    for (int s = 0; s < 6; ++s) {
        double* slot_buf = cart6 + s * ncart3;
        const double* res = transform_3c_axes_serial_device(
            lp, l_hi, l_lo, mp, mhi, mlo, prescale, *tables.fused_xform, slot_buf, xform_tmp);
        if (res != slot_buf) {
            for (int i = 0; i < total_out; ++i) slot_buf[i] = res[i];
        }
        xformed[s] = slot_buf;
    }

    const bool swapped = (task.swapped_obs != 0u);
    const int out_slot_of_canon[3] = {
        aux_on_bra ? 0 : 2,
        aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
        aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
    };

    const int slot_k0 = out_slot_of_canon[meta.c0];
    const int slot_k1 = out_slot_of_canon[meta.c1];
    const int slot_dr = out_slot_of_canon[meta.drop_c];

    for (int ax = 0; ax < 3; ++ax) {
        const double* v0 = xformed[0 + ax];
        const double* v1 = xformed[3 + ax];
        double* dst_k0 = out_tensor + static_cast<std::size_t>(3 * slot_k0 + ax) * set_vol;
        double* dst_k1 = out_tensor + static_cast<std::size_t>(3 * slot_k1 + ax) * set_vol;
        double* dst_dr = out_tensor + static_cast<std::size_t>(3 * slot_dr + ax) * set_vol;

        for (int idx = 0; idx < total_out; ++idx) {
            const double g0 = v0[idx];
            const double g1 = v1[idx];
            const double gd = -(g0 + g1);
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g0, dst_k0);
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g1, dst_k1);
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gd, dst_dr);
        }
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d2` (`nsets = 45`, `l_aux <= 5, l_obs <= 4`) helpers & serial evaluator
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE constexpr int df_3c_hess9_slot(int p, int q) noexcept
{
    if (p > q) {
        const int tmp = p;
        p = q;
        q = tmp;
    }
    return gpu_tri_index(9, p, q);
}

LIBAOINT_GPU_HOST_DEVICE inline void accumulate_df3c_d2_elem_from_vrr_device(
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
    int ncart3,
    int out_idx,
    double* __restrict__ cart21) noexcept
{
    double d21[21];
    eval_df3c_d2_21_from_vrr_device(
        cp, ch, cl, s_k, s_l, c0, st0, ta0, c1, st1, ta1, Ix, Iy, Iz, d21);
    for (int s = 0; s < 21; ++s) {
        cart21[s * ncart3 + out_idx] += d21[s];
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_d2_hess45_elem_device(
    bool aux_on_bra,
    bool swapped,
    int dim_p,
    int dim_hi,
    int dim_lo,
    int r1,
    int r2,
    int r3,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    const double* __restrict__ act21,
    int set_stride,
    int idx,
    int slot_k0,
    int slot_k1,
    int slot_dr,
    double* __restrict__ out_tensor) noexcept
{
    double hxx[6];
    double hyy[6];
    double hxy[3][3];
    for (int k = 0; k < 6; ++k) {
        hxx[k] = act21[k * set_stride + idx];
        hyy[k] = act21[(6 + k) * set_stride + idx];
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxy[i][j] = act21[(12 + 3 * i + j) * set_stride + idx];
        }
    }

    auto sym3 = [](const double (&h6)[6], int i, int j) noexcept -> double {
        if (i > j) {
            const int tmp = i;
            i = j;
            j = tmp;
        }
        return h6[gpu_tri_index(3, i, j)];
    };

    double hxz[3][3];
    double hyz[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxz[i][j] = -(sym3(hxx, i, j) + hxy[i][j]);
            hyz[i][j] = -(hxy[j][i] + sym3(hyy, i, j));
        }
    }

    auto emit = [&](int plane, double val) noexcept {
        scatter_3c_tile_element_device(
            aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
            r1, r2, r3, -1, -1, n2, n3, idx, val,
            out_tensor + static_cast<std::size_t>(plane) * set_vol);
    };

    int k = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++k) {
            emit(df_3c_hess9_slot(3 * slot_k0 + i, 3 * slot_k0 + j), hxx[k]);
            emit(df_3c_hess9_slot(3 * slot_k1 + i, 3 * slot_k1 + j), hyy[k]);
            emit(df_3c_hess9_slot(3 * slot_dr + i, 3 * slot_dr + j), -(hxz[i][j] + hyz[i][j]));
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            emit(df_3c_hess9_slot(3 * slot_k0 + i, 3 * slot_k1 + j), hxy[i][j]);
            emit(df_3c_hess9_slot(3 * slot_k0 + i, 3 * slot_dr + j), hxz[i][j]);
            emit(df_3c_hess9_slot(3 * slot_k1 + i, 3 * slot_dr + j), hyz[i][j]);
        }
    }
}

struct Df3cD2Cart21SerialAccumPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    int ncart3;
    double* cart21;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        int out_idx = 0;
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic, ++out_idx) {
                    const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                    accumulate_df3c_d2_elem_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
                        Ix, Iy, Iz, ncart3, out_idx, cart21);
                }
            }
        }
    }
};

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_3c_d2_serial_device(
    const Df3cTask& task,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ cart21,
    double* __restrict__ xform_tmp,
    double* __restrict__ out_tensor) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 21 * ncart3; ++idx) cart21[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<2>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 16> ctx;
    Df3cD2Cart21SerialAccumPolicy policy{meta, np, n_hi, n_lo, ncart3, cart21};
    for_each_df3c_rys_vrr_root_device<2>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
    const GpuAxisMode mhi = static_cast<GpuAxisMode>(s_hi.axis_mode);
    const GpuAxisMode mlo = static_cast<GpuAxisMode>(s_lo.axis_mode);
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const int total_out = dim_p * dim_hi * dim_lo;

    for (int s = 0; s < 21; ++s) {
        double* slot_buf = cart21 + s * ncart3;
        const double* res = transform_3c_axes_serial_device(
            lp, l_hi, l_lo, mp, mhi, mlo, prescale, *tables.fused_xform, slot_buf, xform_tmp);
        if (res != slot_buf) {
            for (int i = 0; i < total_out; ++i) slot_buf[i] = res[i];
        }
    }

    const bool swapped = (task.swapped_obs != 0u);
    const int out_slot_of_canon[3] = {
        aux_on_bra ? 0 : 2,
        aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
        aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
    };
    const int slot_k0 = out_slot_of_canon[meta.c0];
    const int slot_k1 = out_slot_of_canon[meta.c1];
    const int slot_dr = out_slot_of_canon[meta.drop_c];

    for (int idx = 0; idx < total_out; ++idx) {
        scatter_df3c_d2_hess45_elem_device(
            aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
            task.r1, task.r2, task.r3, n2, n3, set_vol,
            cart21, ncart3, idx, slot_k0, slot_k1, slot_dr, out_tensor);
    }
}

// ---------------------------------------------------------------------------
// 2-centre DF `d1` (`nsets = 6`, `lP, lQ <= 6`) and `d2` (`nsets = 21`,
// `lP, lQ <= 5`) scatterers and serial evaluators.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_2c_d1_elem_device(
    const Df2cTask& task,
    int dim_q,
    int X,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    const double* __restrict__ blk3,
    int blk_stride,
    int elem_idx,
    double* __restrict__ out_tensor) noexcept
{
    const int a = elem_idx / dim_q;
    const int b = elem_idx % dim_q;
    const double sign_p = (X == 0) ? 1.0 : -1.0;
    const std::size_t dst_off =
        static_cast<std::size_t>(task.row_off + a) * nbf_sub_ket +
        static_cast<std::size_t>(task.col_off + b);
    const bool has_mirror = (task.mirror_row_off >= 0);
    const std::size_t mir_off = has_mirror
        ? (static_cast<std::size_t>(task.mirror_row_off + b) * nbf_sub_ket +
           static_cast<std::size_t>(task.mirror_col_off + a))
        : 0u;

    for (int ax = 0; ax < 3; ++ax) {
        const double vp = sign_p * blk3[ax * blk_stride + elem_idx];
        out_tensor[static_cast<std::size_t>(ax) * plane_stride + dst_off] = vp;
        out_tensor[static_cast<std::size_t>(3 + ax) * plane_stride + dst_off] = -vp;
        if (has_mirror) {
            out_tensor[static_cast<std::size_t>(ax) * plane_stride + mir_off] = -vp;
            out_tensor[static_cast<std::size_t>(3 + ax) * plane_stride + mir_off] = vp;
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_2c_d2_elem_device(
    const Df2cTask& task,
    int dim_q,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    const double* __restrict__ blk6,
    int blk_stride,
    int elem_idx,
    double* __restrict__ out_tensor) noexcept
{
    const int a = elem_idx / dim_q;
    const int b = elem_idx % dim_q;
    const std::size_t dst_off =
        static_cast<std::size_t>(task.row_off + a) * nbf_sub_ket +
        static_cast<std::size_t>(task.col_off + b);
    const bool has_mirror = (task.mirror_row_off >= 0);
    const std::size_t mir_off = has_mirror
        ? (static_cast<std::size_t>(task.mirror_row_off + b) * nbf_sub_ket +
           static_cast<std::size_t>(task.mirror_col_off + a))
        : 0u;

    double d2[6];
    for (int uv = 0; uv < 6; ++uv) {
        d2[uv] = blk6[uv * blk_stride + elem_idx];
    }

    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            const double val = d2[uv];
            const std::size_t s_pp =
                static_cast<std::size_t>(gpu_tri_index(6, i, j)) * plane_stride;
            const std::size_t s_qq =
                static_cast<std::size_t>(gpu_tri_index(6, 3 + i, 3 + j)) * plane_stride;
            out_tensor[s_pp + dst_off] = val;
            out_tensor[s_qq + dst_off] = val;
            if (has_mirror) {
                out_tensor[s_pp + mir_off] = val;
                out_tensor[s_qq + mir_off] = val;
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int lo = (i < j) ? i : j;
            const int hi = (i < j) ? j : i;
            const double val = -d2[gpu_tri_index(3, lo, hi)];
            const std::size_t s_pq =
                static_cast<std::size_t>(gpu_tri_index(6, i, 3 + j)) * plane_stride;
            out_tensor[s_pq + dst_off] = val;
            if (has_mirror) {
                out_tensor[s_pq + mir_off] = val;
            }
        }
    }
}

struct Df2cD1Cart3SerialAccumPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    int ncart2;
    double* cart3;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d1_v[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d1_v);
                const int elem = ia * nq + ib_c;
                cart3[0 * ncart2 + elem] += d1_v[0];
                cart3[1 * ncart2 + elem] += d1_v[1];
                cart3[2 * ncart2 + elem] += d1_v[2];
            }
        }
    }
};

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_2c_d1_serial_device(
    const Df2cTask& task,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ cart3,
    double* __restrict__ xform_tmp,
    double* __restrict__ out_tensor) noexcept
{
    const GpuAuxShellEntry sp = bra_shells[task.p];
    const GpuAuxShellEntry sq = ket_shells[task.q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) return;

    const int lp = sp.l;
    const int lq = sq.l;
    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int ncart2 = np * nq;
    for (int idx = 0; idx < 3 * ncart2; ++idx) cart3[idx] = 0.0;

    const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
    DfRysSerialCtx<64, 16> ctx;
    Df2cD1Cart3SerialAccumPolicy policy{meta, np, nq, ncart2, cart3};
    for_each_df2c_rys_vrr_root_device<1>(
        sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

    const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
    const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const int total_out = dim_p * dim_q;

    for (int ax = 0; ax < 3; ++ax) {
        double* slot_buf = cart3 + ax * ncart2;
        const double* res = transform_2c_axes_serial_device(
            lp, lq, mp, mq, prescale, *tables.fused_xform, slot_buf, xform_tmp);
        if (res != slot_buf) {
            for (int idx = 0; idx < total_out; ++idx) slot_buf[idx] = res[idx];
        }
    }

    for (int idx = 0; idx < total_out; ++idx) {
        scatter_2c_d1_elem_device(
            task, dim_q, meta.X, nbf_sub_ket, plane_stride,
            cart3, ncart2, idx, out_tensor);
    }
}

struct Df2cD2Cart6SerialAccumPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    int ncart2;
    double* cart6;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d2_v[6];
                eval_2c_d2_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d2_v);
                const int elem = ia * nq + ib_c;
                for (int uv = 0; uv < 6; ++uv) {
                    cart6[uv * ncart2 + elem] += d2_v[uv];
                }
            }
        }
    }
};

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_2c_d2_serial_device(
    const Df2cTask& task,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    std::size_t plane_stride,
    double* __restrict__ cart6,
    double* __restrict__ xform_tmp,
    double* __restrict__ out_tensor) noexcept
{
    const GpuAuxShellEntry sp = bra_shells[task.p];
    const GpuAuxShellEntry sq = ket_shells[task.q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) return;

    const int lp = sp.l;
    const int lq = sq.l;
    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int ncart2 = np * nq;
    for (int idx = 0; idx < 6 * ncart2; ++idx) cart6[idx] = 0.0;

    const Df2cRysMeta meta = make_df2c_rys_meta<2>(lp, lq);
    DfRysSerialCtx<64, 16> ctx;
    Df2cD2Cart6SerialAccumPolicy policy{meta, np, nq, ncart2, cart6};
    for_each_df2c_rys_vrr_root_device<2>(
        sp, bra_prim_pairs, sq, ket_prim_pairs, meta, rsh, tables, ctx, policy);

    const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
    const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const int total_out = dim_p * dim_q;

    for (int uv = 0; uv < 6; ++uv) {
        double* slot_buf = cart6 + uv * ncart2;
        const double* res = transform_2c_axes_serial_device(
            lp, lq, mp, mq, prescale, *tables.fused_xform, slot_buf, xform_tmp);
        if (res != slot_buf) {
            for (int idx = 0; idx < total_out; ++idx) slot_buf[idx] = res[idx];
        }
    }

    for (int idx = 0; idx < total_out; ++idx) {
        scatter_2c_d2_elem_device(
            task, dim_q, nbf_sub_ket, plane_stride,
            cart6, ncart2, idx, out_tensor);
    }
}

// ---------------------------------------------------------------------------
// Direct 2c DF nuclear gradient (`d1`) and Hessian (`d2`) pair contractions
// ---------------------------------------------------------------------------
struct Df2cContractD1SerialPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    const double* w_cart;
    double acc[3];

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const double w = w_cart[ia * nq + ib_c];
                if (w == 0.0) continue;
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d1_v[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d1_v);
                acc[0] = std::fma(w, d1_v[0], acc[0]);
                acc[1] = std::fma(w, d1_v[1], acc[1]);
                acc[2] = std::fma(w, d1_v[2], acc[2]);
            }
        }
    }
};

struct Df2cContractD2SerialPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    const double* w_cart;
    double* hess6;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const double w = w_cart[ia * nq + ib_c];
                if (w == 0.0) continue;
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d2_v[6];
                eval_2c_d2_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d2_v);
                for (int uv = 0; uv < 6; ++uv) {
                    hess6[uv] = std::fma(w, d2_v[uv], hess6[uv]);
                }
            }
        }
    }
};

LIBAOINT_GPU_HOST_DEVICE inline const double* load_2c_folded_weight_serial_device(
    int p,
    int q,
    const GpuAuxShellEntry& sp,
    const GpuAuxShellEntry& sq,
    const double* __restrict__ d_D,
    std::size_t naux,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    const auto bf_q = static_cast<std::size_t>(sq.bf_offset);

    if (p == q) {
        for (int a = 0; a < dim_p; ++a) {
            for (int b = 0; b < dim_q; ++b) {
                w_buf0[a * dim_q + b] =
                    d_D[(bf_p + static_cast<std::size_t>(a)) * naux +
                        (bf_q + static_cast<std::size_t>(b))];
            }
        }
    } else {
        for (int a = 0; a < dim_p; ++a) {
            for (int b = 0; b < dim_q; ++b) {
                const std::size_t pa = bf_p + static_cast<std::size_t>(a);
                const std::size_t qb = bf_q + static_cast<std::size_t>(b);
                w_buf0[a * dim_q + b] = d_D[pa * naux + qb] + d_D[qb * naux + pa];
            }
        }
    }

    return transform_2axis_weight_transpose_serial_device(
        sp.l, sq.l,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(sq.axis_mode),
        prescale, ftab, w_buf0, w_buf1);
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_2c_d1_pair_serial_device(
    int p,
    int q,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double (&grad_p_out)[3]) noexcept
{
    grad_p_out[0] = 0.0;
    grad_p_out[1] = 0.0;
    grad_p_out[2] = 0.0;

    const GpuAuxShellEntry sp = shells[p];
    const GpuAuxShellEntry sq = shells[q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) return;

    const double* w_cart = load_2c_folded_weight_serial_device(
        p, q, sp, sq, d_D, naux, prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df2cRysMeta meta = make_df2c_rys_meta<1>(sp.l, sq.l);
    DfRysSerialCtx<64, 16> ctx;
    Df2cContractD1SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(sq.l), w_cart, {0.0, 0.0, 0.0}};
    for_each_df2c_rys_vrr_root_device<1>(
        sp, prim_pairs, sq, prim_pairs, meta, rsh, tables, ctx, policy);

    grad_p_out[0] = meta.sign_p * policy.acc[0];
    grad_p_out[1] = meta.sign_p * policy.acc[1];
    grad_p_out[2] = meta.sign_p * policy.acc[2];
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_2c_d2_pair_serial_device(
    int p,
    int q,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_D,
    std::size_t naux,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double (&hess6_out)[6]) noexcept
{
    for (int uv = 0; uv < 6; ++uv) hess6_out[uv] = 0.0;

    const GpuAuxShellEntry sp = shells[p];
    const GpuAuxShellEntry sq = shells[q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) return;

    const double* w_cart = load_2c_folded_weight_serial_device(
        p, q, sp, sq, d_D, naux, prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df2cRysMeta meta = make_df2c_rys_meta<2>(sp.l, sq.l);
    DfRysSerialCtx<64, 16> ctx;
    Df2cContractD2SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(sq.l), w_cart, hess6_out};
    for_each_df2c_rys_vrr_root_device<2>(
        sp, prim_pairs, sq, prim_pairs, meta, rsh, tables, ctx, policy);
}

}  // namespace libaoint::gpu::detail
