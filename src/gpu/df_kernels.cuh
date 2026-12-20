// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for 2-centre (`BraKet::xs_xs`) and
// 3-centre (`BraKet::xs_xx`, `BraKet::xx_xs`) Density-Fitting (DF / RI)
// Coulomb and range-separated Coulomb integral blocks:
//   - 2c DF (`d0`, `l_P, l_Q <= 7`) via Direct Rys `(lP, 0, lQ, 0)`
//   - 3c DF (`d0`, `l_aux <= 7, l_obs <= 6`) via Direct Rys `(lP, 0, l_hi, l_lo)`
//   - 3c DF (`d1`, `nsets = 9`, `l_aux <= 6, l_obs <= 5`) with translational-
//     invariance omission of the highest-angular-momentum center.

#pragma once

#include "device_tables.cuh"
#include "fock_kernels.cuh"
#include "fock_types.cuh"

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

    const int nroots = (lp + lq) / 2 + 1;  // <= 8
    const int s_k = lp + 1;

    double t2_arr[2 * 8];
    double prefW_arr[2 * 8];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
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
                if (lp == 0 && lq == 0) {
                    cart_buf0[0] += prefW_arr[r];
                    continue;
                }
                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, lq, 0, 1.0,
                    cx[0] * tr, cx[0] * tr, -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, lq, 0, prefW_arr[r],
                    cx[1] * tr, cx[1] * tr, -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, lq, 0, 1.0,
                    cx[2] * tr, cx[2] * tr, -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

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
        }
    }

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

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[2 * 10];
    double prefW_arr[2 * 10];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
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
                if (lp == 0 && l_hi == 0 && l_lo == 0) {
                    cart_buf0[0] += prefW_arr[r];
                    continue;
                }
                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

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
        }
    }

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
// `cart6` must have capacity `6 * ncart(lp) * ncart(l_hi) * ncart(l_lo)`,
// and `xform_tmp` must have capacity `ncart(lp) * ncart(l_hi) * ncart(l_lo)`.
// ---------------------------------------------------------------------------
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

    // Canonical centers: 0 = P, 1 = o_hi, 2 = o_lo.
    // Omit whichever center has the largest angular momentum.
    int drop_c = 0;
    int best_l = lp;
    if (l_hi > best_l) {
        drop_c = 1;
        best_l = l_hi;
    }
    if (l_lo > best_l) {
        drop_c = 2;
    }
    const int kept_c[2] = {
        (drop_c == 0) ? 1 : 0,
        (drop_c == 2) ? 1 : 2,
    };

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

    double t2_arr[2 * 9];
    double prefW_arr[2 * 9];
    double Ix[392];
    double Iy[392];
    double Iz[392];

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

                int out_idx = 0;
                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic, ++out_idx) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
                            const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
                            const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
                            const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
                            const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
                            const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

                            const double ix0 = Ix[ex];
                            const double iy0 = Iy[ey];
                            const double iz0 = Iz[ez];

                            for (int ki = 0; ki < 2; ++ki) {
                                const int c = kept_c[ki];
                                const int st = step_c[c];
                                const double ta = two_a[c];

                                double dx = ta * Ix[ex + st];
                                if (pw_x[c] > 0) dx -= static_cast<double>(pw_x[c]) * Ix[ex - st];
                                double dy = ta * Iy[ey + st];
                                if (pw_y[c] > 0) dy -= static_cast<double>(pw_y[c]) * Iy[ey - st];
                                double dz = ta * Iz[ez + st];
                                if (pw_z[c] > 0) dz -= static_cast<double>(pw_z[c]) * Iz[ez - st];

                                cart6[(3 * ki + 0) * ncart3 + out_idx] =
                                    std::fma(dx * iy0, iz0, cart6[(3 * ki + 0) * ncart3 + out_idx]);
                                cart6[(3 * ki + 1) * ncart3 + out_idx] =
                                    std::fma(ix0 * dy, iz0, cart6[(3 * ki + 1) * ncart3 + out_idx]);
                                cart6[(3 * ki + 2) * ncart3 + out_idx] =
                                    std::fma(ix0 * iy0, dz, cart6[(3 * ki + 2) * ncart3 + out_idx]);
                            }
                        }
                    }
                }
            }
        }
    }

    // Transform the 6 evaluated sets in-place into the front `dim_p*dim_hi*dim_lo`
    // prefix of each `cart6[s * ncart3 ..]` slot (`dim_out <= ncart` always).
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

    // Map canonical centers `{0=P, 1=o_hi, 2=o_lo}` -> output derivative center
    // slots `{0..2}` in `out_tensor`:
    //   - `xs_xx` (`aux_on_bra`): slot 0 = P, slot 1 = o1, slot 2 = o2
    //   - `xx_xs` (`!aux_on_bra`): slot 0 = o1, slot 1 = o2, slot 2 = P
    const bool swapped = (task.swapped_obs != 0u);
    const int out_slot_of_canon[3] = {
        aux_on_bra ? 0 : 2,
        aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
        aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
    };

    const int slot_k0 = out_slot_of_canon[kept_c[0]];
    const int slot_k1 = out_slot_of_canon[kept_c[1]];
    const int slot_dr = out_slot_of_canon[drop_c];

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
    const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
    const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
    const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
    const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
    const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
    const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

    const double ix0 = Ix[ex];
    const double iy0 = Iy[ey];
    const double iz0 = Iz[ez];

    auto d1_at = [](const double* V, int e, int st, int pw, double ta) noexcept -> double {
        double v = ta * V[e + st];
        if (pw > 0) v = std::fma(-static_cast<double>(pw), V[e - st], v);
        return v;
    };
    auto d2_same_at = [](const double* V, int e, int st, int pw,
                         double ta, double fa2) noexcept -> double {
        double v = std::fma(-ta * static_cast<double>(2 * pw + 1), V[e], fa2 * V[e + 2 * st]);
        if (pw >= 2) v = std::fma(static_cast<double>(pw * (pw - 1)), V[e - 2 * st], v);
        return v;
    };
    auto d2_cross_at = [](const double* V, int e,
                          int s1, int p1, double a1,
                          int s2, int p2, double a2,
                          double fa12) noexcept -> double {
        double v = fa12 * V[e + s1 + s2];
        if (p2 > 0) v = std::fma(-a1 * static_cast<double>(p2), V[e + s1 - s2], v);
        if (p1 > 0) v = std::fma(-a2 * static_cast<double>(p1), V[e - s1 + s2], v);
        if (p1 > 0 && p2 > 0) {
            v = std::fma(static_cast<double>(p1 * p2), V[e - s1 - s2], v);
        }
        return v;
    };

    const double gx0 = d1_at(Ix, ex, st0, pw_x[c0], ta0);
    const double gx1 = d1_at(Iy, ey, st0, pw_y[c0], ta0);
    const double gx2 = d1_at(Iz, ez, st0, pw_z[c0], ta0);

    const double gy0 = d1_at(Ix, ex, st1, pw_x[c1], ta1);
    const double gy1 = d1_at(Iy, ey, st1, pw_y[c1], ta1);
    const double gy2 = d1_at(Iz, ez, st1, pw_z[c1], ta1);

    const double fa0 = ta0 * ta0;
    const double fa1 = ta1 * ta1;
    const double fa01 = ta0 * ta1;

    const double d2xx0 = d2_same_at(Ix, ex, st0, pw_x[c0], ta0, fa0);
    const double d2xx1 = d2_same_at(Iy, ey, st0, pw_y[c0], ta0, fa0);
    const double d2xx2 = d2_same_at(Iz, ez, st0, pw_z[c0], ta0, fa0);

    const double d2yy0 = d2_same_at(Ix, ex, st1, pw_x[c1], ta1, fa1);
    const double d2yy1 = d2_same_at(Iy, ey, st1, pw_y[c1], ta1, fa1);
    const double d2yy2 = d2_same_at(Iz, ez, st1, pw_z[c1], ta1, fa1);

    const double d2xy0 = d2_cross_at(Ix, ex, st0, pw_x[c0], ta0, st1, pw_x[c1], ta1, fa01);
    const double d2xy1 = d2_cross_at(Iy, ey, st0, pw_y[c0], ta0, st1, pw_y[c1], ta1, fa01);
    const double d2xy2 = d2_cross_at(Iz, ez, st0, pw_z[c0], ta0, st1, pw_z[c1], ta1, fa01);

    const double iy_iz = iy0 * iz0;
    const double ix_iz = ix0 * iz0;
    const double ix_iy = ix0 * iy0;

    cart21[0 * ncart3 + out_idx]  = std::fma(d2xx0, iy_iz, cart21[0 * ncart3 + out_idx]);
    cart21[1 * ncart3 + out_idx]  = std::fma(gx0 * gx1, iz0, cart21[1 * ncart3 + out_idx]);
    cart21[2 * ncart3 + out_idx]  = std::fma(gx0 * iy0, gx2, cart21[2 * ncart3 + out_idx]);
    cart21[3 * ncart3 + out_idx]  = std::fma(d2xx1, ix_iz, cart21[3 * ncart3 + out_idx]);
    cart21[4 * ncart3 + out_idx]  = std::fma(ix0 * gx1, gx2, cart21[4 * ncart3 + out_idx]);
    cart21[5 * ncart3 + out_idx]  = std::fma(d2xx2, ix_iy, cart21[5 * ncart3 + out_idx]);

    cart21[6 * ncart3 + out_idx]  = std::fma(d2yy0, iy_iz, cart21[6 * ncart3 + out_idx]);
    cart21[7 * ncart3 + out_idx]  = std::fma(gy0 * gy1, iz0, cart21[7 * ncart3 + out_idx]);
    cart21[8 * ncart3 + out_idx]  = std::fma(gy0 * iy0, gy2, cart21[8 * ncart3 + out_idx]);
    cart21[9 * ncart3 + out_idx]  = std::fma(d2yy1, ix_iz, cart21[9 * ncart3 + out_idx]);
    cart21[10 * ncart3 + out_idx] = std::fma(ix0 * gy1, gy2, cart21[10 * ncart3 + out_idx]);
    cart21[11 * ncart3 + out_idx] = std::fma(d2yy2, ix_iy, cart21[11 * ncart3 + out_idx]);

    cart21[12 * ncart3 + out_idx] = std::fma(d2xy0, iy_iz, cart21[12 * ncart3 + out_idx]);
    cart21[13 * ncart3 + out_idx] = std::fma(gx0 * gy1, iz0, cart21[13 * ncart3 + out_idx]);
    cart21[14 * ncart3 + out_idx] = std::fma(gx0 * iy0, gy2, cart21[14 * ncart3 + out_idx]);
    cart21[15 * ncart3 + out_idx] = std::fma(gy0 * gx1, iz0, cart21[15 * ncart3 + out_idx]);
    cart21[16 * ncart3 + out_idx] = std::fma(d2xy1, ix_iz, cart21[16 * ncart3 + out_idx]);
    cart21[17 * ncart3 + out_idx] = std::fma(ix0 * gx1, gy2, cart21[17 * ncart3 + out_idx]);
    cart21[18 * ncart3 + out_idx] = std::fma(gy0 * iy0, gx2, cart21[18 * ncart3 + out_idx]);
    cart21[19 * ncart3 + out_idx] = std::fma(ix0 * gy1, gx2, cart21[19 * ncart3 + out_idx]);
    cart21[20 * ncart3 + out_idx] = std::fma(d2xy2, ix_iy, cart21[20 * ncart3 + out_idx]);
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

    int drop_c = 0;
    int best_l = lp;
    if (l_hi > best_l) {
        drop_c = 1;
        best_l = l_hi;
    }
    if (l_lo > best_l) {
        drop_c = 2;
    }
    const int kept_c[2] = {
        (drop_c == 0) ? 1 : 0,
        (drop_c == 2) ? 1 : 2,
    };

    const int lp_ext  = lp   + ((drop_c != 0) ? 2 : 0);
    const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
    const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 21 * ncart3; ++idx) cart21[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;  // <= 8
    const int s_k = lp_ext + 1;
    const int s_l = (lhi_ext + 1) * s_k;
    const int step_c[3] = {1, s_k, s_l};

    double t2_arr[2 * 8];
    double prefW_arr[2 * 8];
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
            const int c0 = kept_c[0];
            const int c1 = kept_c[1];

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

                int out_idx = 0;
                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic, ++out_idx) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            accumulate_df3c_d2_elem_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, ncart3, out_idx, cart21);
                        }
                    }
                }
            }
        }
    }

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
    const int slot_k0 = out_slot_of_canon[kept_c[0]];
    const int slot_k1 = out_slot_of_canon[kept_c[1]];
    const int slot_dr = out_slot_of_canon[drop_c];

    for (int idx = 0; idx < total_out; ++idx) {
        scatter_df3c_d2_hess45_elem_device(
            aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
            task.r1, task.r2, task.r3, n2, n3, set_vol,
            cart21, ncart3, idx, slot_k0, slot_k1, slot_dr, out_tensor);
    }
}

// ---------------------------------------------------------------------------
// 2-axis transposed weight transformation `[dim_p, dim_q]` -> `[np, nq]`
// (`W_cart = prescale * (T_p^T * W * T_q)`), exact adjoint of
// `transform_2c_axes_serial_device`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_2c_weight_transpose_serial_device(
    int lp,
    int lq,
    GpuAxisMode mp,
    GpuAxisMode mq,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int nq = gpu_ncart(lq);
    const bool xform_q =
        !(lq == 0 || mq == GpuAxisMode::xl_cartesian ||
          (lq == 1 && mq == GpuAxisMode::uniform_cartesian));
    const bool xform_p =
        !(lp == 0 || mp == GpuAxisMode::xl_cartesian ||
          (lp == 1 && mp == GpuAxisMode::uniform_cartesian));

    double* cur = buf0;
    double* nxt = buf1;
    int cur_q = gpu_axis_output_dim(lq, mq);
    bool scaled = false;

    if (xform_q) {
        transform_xl_axis_transpose_serial_device(
            lq, mq, dim_p, 1, prescale, ftab, cur, nxt);
        cur_q = nq;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_p) {
        transform_xl_axis_transpose_serial_device(
            lp, mp, 1, cur_q, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = gpu_ncart(lp) * nq;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// 2-centre DF `d1` (`nsets = 6`, `lP, lQ <= 6`) and `d2` (`nsets = 21`,
// `lP, lQ <= 5`) element accumulators, scatterers, and serial evaluators.
// By 2-centre translational invariance (`d/dQ = -d/dP`), only the lower-`l`
// shell `X` in `{0, 1}` is differentiated (`3` active sets for `d1`, `6` active
// sets `XX, XY, XZ, YY, YZ, ZZ` for `d2`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_2c_d1_elem_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& cq,
    int s_k,
    int X,
    int step_x,
    double two_aX,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d1_out)[3]) noexcept
{
    const int bx = cq.lx * s_k + cp.lx;
    const int by = cq.ly * s_k + cp.ly;
    const int bz = cq.lz * s_k + cp.lz;
    const int px = static_cast<int>(X == 0 ? cp.lx : cq.lx);
    const int py = static_cast<int>(X == 0 ? cp.ly : cq.ly);
    const int pz = static_cast<int>(X == 0 ? cp.lz : cq.lz);

    const double vx0 = Ix[bx];
    const double vy0 = Iy[by];
    const double vz0 = Iz[bz];

    double vx1 = two_aX * Ix[bx + step_x];
    if (px > 0) vx1 -= static_cast<double>(px) * Ix[bx - step_x];
    double vy1 = two_aX * Iy[by + step_x];
    if (py > 0) vy1 -= static_cast<double>(py) * Iy[by - step_x];
    double vz1 = two_aX * Iz[bz + step_x];
    if (pz > 0) vz1 -= static_cast<double>(pz) * Iz[bz - step_x];

    d1_out[0] = vx1 * vy0 * vz0;
    d1_out[1] = vx0 * vy1 * vz0;
    d1_out[2] = vx0 * vy0 * vz1;
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_2c_d2_elem_from_vrr_device(
    const GpuCcaComp& cp,
    const GpuCcaComp& cq,
    int s_k,
    int X,
    int step_x,
    double two_aX,
    const double* __restrict__ Ix,
    const double* __restrict__ Iy,
    const double* __restrict__ Iz,
    double (&d2_out)[6]) noexcept
{
    const int bx = cq.lx * s_k + cp.lx;
    const int by = cq.ly * s_k + cp.ly;
    const int bz = cq.lz * s_k + cp.lz;
    const int px = static_cast<int>(X == 0 ? cp.lx : cq.lx);
    const int py = static_cast<int>(X == 0 ? cp.ly : cq.ly);
    const int pz = static_cast<int>(X == 0 ? cp.lz : cq.lz);
    const double four_aX2 = two_aX * two_aX;

    const double vx0 = Ix[bx];
    const double vy0 = Iy[by];
    const double vz0 = Iz[bz];

    double vx1 = two_aX * Ix[bx + step_x];
    if (px > 0) vx1 -= static_cast<double>(px) * Ix[bx - step_x];
    double vy1 = two_aX * Iy[by + step_x];
    if (py > 0) vy1 -= static_cast<double>(py) * Iy[by - step_x];
    double vz1 = two_aX * Iz[bz + step_x];
    if (pz > 0) vz1 -= static_cast<double>(pz) * Iz[bz - step_x];

    double vx2 = four_aX2 * Ix[bx + 2 * step_x] -
                 two_aX * static_cast<double>(2 * px + 1) * vx0;
    if (px >= 2) vx2 += static_cast<double>(px * (px - 1)) * Ix[bx - 2 * step_x];
    double vy2 = four_aX2 * Iy[by + 2 * step_x] -
                 two_aX * static_cast<double>(2 * py + 1) * vy0;
    if (py >= 2) vy2 += static_cast<double>(py * (py - 1)) * Iy[by - 2 * step_x];
    double vz2 = four_aX2 * Iz[bz + 2 * step_x] -
                 two_aX * static_cast<double>(2 * pz + 1) * vz0;
    if (pz >= 2) vz2 += static_cast<double>(pz * (pz - 1)) * Iz[bz - 2 * step_x];

    d2_out[0] = vx2 * vy0 * vz0;
    d2_out[1] = vx1 * vy1 * vz0;
    d2_out[2] = vx1 * vy0 * vz1;
    d2_out[3] = vx0 * vy2 * vz0;
    d2_out[4] = vx0 * vy1 * vz1;
    d2_out[5] = vx0 * vy0 * vz2;
}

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

    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 1 : 0);
    const int lq_ext = lq + (X == 1 ? 1 : 0);
    const int nroots = (lp + lq + 1) / 2 + 1;  // <= 7
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;
            if (lp == 0 && lq == 0 && d2 == 0.0) continue;

            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const int total_roots = fill_rys_rsh_roots_device(
                nroots, rho * d2, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d1_v[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d1_v);
                        const int elem = ia * nq + ib_c;
                        cart3[0 * ncart2 + elem] += d1_v[0];
                        cart3[1 * ncart2 + elem] += d1_v[1];
                        cart3[2 * ncart2 + elem] += d1_v[2];
                    }
                }
            }
        }
    }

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
            task, dim_q, X, nbf_sub_ket, plane_stride,
            cart3, ncart2, idx, out_tensor);
    }
}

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

    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 2 : 0);
    const int lq_ext = lq + (X == 1 ? 2 : 0);
    const int nroots = (lp + lq + 2) / 2 + 1;  // <= 7
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const int total_roots = fill_rys_rsh_roots_device(
                nroots, rho * d2, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d2_v[6];
                        eval_2c_d2_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d2_v);
                        const int elem = ia * nq + ib_c;
                        for (int uv = 0; uv < 6; ++uv) {
                            cart6[uv * ncart2 + elem] += d2_v[uv];
                        }
                    }
                }
            }
        }
    }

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
// (`p >= q`, `sp.atom != sq.atom`), returning the `3` gradient scalars of `P`
// (`g_Q = -g_P`) or `6` second-derivative scalars `D_{XX, XY, XZ, YY, YZ, ZZ}`
// (`H_{PP} = H_{QQ} = +D`, `H_{PQ} = H_{QP} = -D`).
// ---------------------------------------------------------------------------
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

    const int lp = sp.l;
    const int lq = sq.l;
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

    const double* w_cart = transform_2c_weight_transpose_serial_device(
        lp, lq,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(sq.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 1 : 0);
    const int lq_ext = lq + (X == 1 ? 1 : 0);
    const int nroots = (lp + lq + 1) / 2 + 1;
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];
    double acc_x[3] = {0.0, 0.0, 0.0};

    const GpuRysPreparedPair* b_pp = prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;
            if (lp == 0 && lq == 0 && d2 == 0.0) continue;

            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const int total_roots = fill_rys_rsh_roots_device(
                nroots, rho * d2, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const double w = w_cart[ia * nq + ib_c];
                        if (w == 0.0) continue;
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d1_v[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d1_v);
                        acc_x[0] = std::fma(w, d1_v[0], acc_x[0]);
                        acc_x[1] = std::fma(w, d1_v[1], acc_x[1]);
                        acc_x[2] = std::fma(w, d1_v[2], acc_x[2]);
                    }
                }
            }
        }
    }

    const double sign_p = (X == 0) ? 1.0 : -1.0;
    grad_p_out[0] = sign_p * acc_x[0];
    grad_p_out[1] = sign_p * acc_x[1];
    grad_p_out[2] = sign_p * acc_x[2];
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

    const int lp = sp.l;
    const int lq = sq.l;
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

    const double* w_cart = transform_2c_weight_transpose_serial_device(
        lp, lq,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(sq.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 2 : 0);
    const int lq_ext = lq + (X == 1 ? 2 : 0);
    const int nroots = (lp + lq + 2) / 2 + 1;
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const int total_roots = fill_rys_rsh_roots_device(
                nroots, rho * d2, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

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
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const double w = w_cart[ia * nq + ib_c];
                        if (w == 0.0) continue;
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d2_v[6];
                        eval_2c_d2_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d2_v);
                        for (int uv = 0; uv < 6; ++uv) {
                            hess6_out[uv] = std::fma(w, d2_v[uv], hess6_out[uv]);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
