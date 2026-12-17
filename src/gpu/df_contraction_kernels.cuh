// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for 3-centre Density-Fitting (`BraKet::xs_xx`
// and `BraKet::xx_xs`) direct density-matrix and auxiliary-vector contractions:
//   - `d0` RI-J projection `v_P = sum_{mu,nu} (P | mu nu) D_{mu,nu}` (`l_aux <= 7, l_obs <= 6`)
//   - `d0` RI-J Coulomb assembly `J_{mu,nu} = sum_P c_P (P | mu nu)` (`l_aux <= 7, l_obs <= 6`)
//   - `d1` nuclear gradient contraction `sum_{P,mu,nu} c_P D_{mu,nu} (P | mu nu)^[1]`
//     (`l_aux <= 6, l_obs <= 5`, 6 active register scalars via translational invariance)
//   - `d2` nuclear Hessian contraction `sum_{P,mu,nu} c_P D_{mu,nu} (P | mu nu)^[2]`
//     (`l_aux <= 5, l_obs <= 4`, 21 active register scalars via translational invariance)
//
// Exploits the separability `(T_P^T c_P)_a * (prescale * T_hi^T W_obs T_lo)_{b,c}`
// to eliminate 3D Cartesian intermediate tensors completely.

#pragma once

#include "df_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Folded canonical OBS shell-pair (`i >= j`) weight loader + 2-axis transpose
// transformation `[dim_hi, dim_lo]` -> `[n_hi, n_lo]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_obs_pair_folded_weight_serial_device(
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);

    if (sh_hi == sh_lo) {
        for (int a = 0; a < dim_hi; ++a) {
            for (int b = 0; b < dim_lo; ++b) {
                w_buf0[a * dim_lo + b] =
                    d_D[(bf_hi + static_cast<std::size_t>(a)) * nbf +
                        (bf_lo + static_cast<std::size_t>(b))];
            }
        }
    } else {
        for (int a = 0; a < dim_hi; ++a) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_lo; ++b) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                w_buf0[a * dim_lo + b] = d_D[mu * nbf + nu] + d_D[nu * nbf + mu];
            }
        }
    }

    return transform_2c_weight_transpose_serial_device(
        s_hi.l, s_lo.l,
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, ftab, w_buf0, w_buf1);
}

// ---------------------------------------------------------------------------
// 1-axis auxiliary shell vector loader + transpose transformation
// `[dim_p]` -> `[ncart(lp)]` (`c_buf1` always receives the transformed vector).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_aux_shell_weight_cart_serial_device(
    const GpuAuxShellEntry& sp,
    const double* __restrict__ d_c_aux,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ c_buf0,
    double* __restrict__ c_buf1) noexcept
{
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    for (int a = 0; a < sp.dim_out; ++a) {
        c_buf0[a] = d_c_aux[bf_p + static_cast<std::size_t>(a)];
    }
    transform_xl_axis_transpose_serial_device(
        sp.l, static_cast<GpuAxisMode>(sp.axis_mode),
        1, 1, scale, ftab, c_buf0, c_buf1);
    return c_buf1;
}

// ---------------------------------------------------------------------------
// `d0` RI-J projection: `v_P += sum_{mu in i, nu in j} (P | mu nu) W_{mu,nu}`
// Serial host/device evaluator (`l_aux <= 7, l_obs <= 6`).
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_to_aux_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_v_aux) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const double* w_obs_cart = load_obs_pair_folded_weight_serial_device(
        kp_entry.i, kp_entry.j, s_hi, s_lo, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);

    double u_cart[36];
    double u_out[36];
    for (int ia = 0; ia < np; ++ia) u_cart[ia] = 0.0;

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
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
                    u_cart[0] = std::fma(prefW_arr[r], w_obs_cart[0], u_cart[0]);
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

                for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                    const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                    for (int ic = 0; ic < n_lo; ++ic) {
                        const double w = w_obs_cart[ib_c * n_lo + ic];
                        if (w == 0.0) continue;
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        const int off_x = cl.lx * s_l + ch.lx * s_k;
                        const int off_y = cl.ly * s_l + ch.ly * s_k;
                        const int off_z = cl.lz * s_l + ch.lz * s_k;
                        for (int ia = 0; ia < np; ++ia) {
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            const double v =
                                Ix[off_x + cp.lx] * Iy[off_y + cp.ly] * Iz[off_z + cp.lz];
                            u_cart[ia] = std::fma(w, v, u_cart[ia]);
                        }
                    }
                }
            }
        }
    }

    transform_xl_axis_serial_device(
        lp, static_cast<GpuAxisMode>(sp.axis_mode),
        1, 1, 1.0, *tables.fused_xform, u_cart, u_out);

    double* dst = d_v_aux + sp.bf_offset;
    for (int a = 0; a < sp.dim_out; ++a) {
        gpu_atomic_add_f64(dst + a, u_out[a]);
    }
}

// ---------------------------------------------------------------------------
// `d0` RI-J Coulomb assembly: `J_{mu,nu} += sum_{p in P} c_p (p | mu nu)`
// Serial host/device evaluator (`l_aux <= 7, l_obs <= 6`).
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_from_aux_serial_device(
    const Df3cContractTask& task,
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
    double* __restrict__ j_buf0,
    double* __restrict__ j_buf1,
    double* __restrict__ d_J) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    double c_buf0[36];
    double c_buf1[36];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart_obs = n_hi * n_lo;
    for (int idx = 0; idx < ncart_obs; ++idx) j_buf0[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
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
                    j_buf0[0] = std::fma(prefW_arr[r], c_cart[0], j_buf0[0]);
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

                for (int ia = 0; ia < np; ++ia) {
                    const double ca = c_cart[ia];
                    if (ca == 0.0) continue;
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const int base_x = ch.lx * s_k + cp.lx;
                        const int base_y = ch.ly * s_k + cp.ly;
                        const int base_z = ch.lz * s_k + cp.lz;
                        double* row = j_buf0 + ib_c * n_lo;
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            const double v =
                                Ix[cl.lx * s_l + base_x] *
                                Iy[cl.ly * s_l + base_y] *
                                Iz[cl.lz * s_l + base_z];
                            row[ic] = std::fma(ca, v, row[ic]);
                        }
                    }
                }
            }
        }
    }

    const double* j_blk = transform_2c_axes_serial_device(
        l_hi, l_lo,
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, j_buf0, j_buf1);

    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);

    for (int a = 0; a < dim_hi; ++a) {
        const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
        for (int b = 0; b < dim_lo; ++b) {
            const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
            const double val = j_blk[a * dim_lo + b];
            gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
            if (!same_obs) {
                gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `d1` & `d2` 3c DF element derivative evaluators & contracted atomic scatterers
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

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_d1_contracted_grad_atomic_device(
    int atom_k0,
    int atom_k1,
    int atom_dr,
    const double (&acc6)[6],
    double* __restrict__ d_grad) noexcept
{
    for (int ax = 0; ax < 3; ++ax) {
        const double g0 = acc6[ax];
        const double g1 = acc6[3 + ax];
        const double gd = -(g0 + g1);
        if (atom_k0 >= 0) gpu_atomic_add_f64(d_grad + 3 * atom_k0 + ax, g0);
        if (atom_k1 >= 0) gpu_atomic_add_f64(d_grad + 3 * atom_k1 + ax, g1);
        if (atom_dr >= 0) gpu_atomic_add_f64(d_grad + 3 * atom_dr + ax, gd);
    }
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

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_hess_same_center_atomic_device(
    int atom,
    std::size_t ncoords,
    const double (&h6)[6],
    double* __restrict__ d_hess) noexcept
{
    if (atom < 0) return;
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            const double val = h6[uv];
            const std::size_t i1 = static_cast<std::size_t>(3 * atom + i);
            const std::size_t i2 = static_cast<std::size_t>(3 * atom + j);
            gpu_atomic_add_f64(d_hess + i1 * ncoords + i2, val);
            if (i != j) {
                gpu_atomic_add_f64(d_hess + i2 * ncoords + i1, val);
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_hess_cross_center_atomic_device(
    int atom_a,
    int atom_b,
    std::size_t ncoords,
    const double (&h9)[9],
    double* __restrict__ d_hess) noexcept
{
    if (atom_a < 0 || atom_b < 0) return;
    for (int i = 0; i < 3; ++i) {
        const std::size_t i1 = static_cast<std::size_t>(3 * atom_a + i);
        for (int j = 0; j < 3; ++j) {
            const std::size_t i2 = static_cast<std::size_t>(3 * atom_b + j);
            const double val = h9[3 * i + j];
            gpu_atomic_add_f64(d_hess + i1 * ncoords + i2, val);
            gpu_atomic_add_f64(d_hess + i2 * ncoords + i1, val);
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_df3c_d2_contracted_hess_atomic_device(
    int atom_k0,
    int atom_k1,
    int atom_dr,
    std::size_t ncoords,
    const double (&acc21)[21],
    double* __restrict__ d_hess) noexcept
{
    double hxx[6];
    double hyy[6];
    double hxy[9];
    for (int k = 0; k < 6; ++k) {
        hxx[k] = acc21[k];
        hyy[k] = acc21[6 + k];
    }
    for (int k = 0; k < 9; ++k) {
        hxy[k] = acc21[12 + k];
    }

    auto sym3 = [](const double (&h6)[6], int i, int j) noexcept -> double {
        const int lo = (i < j) ? i : j;
        const int hi = (i < j) ? j : i;
        return h6[gpu_tri_index(3, lo, hi)];
    };

    double hxz[9];
    double hyz[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            hxz[3 * i + j] = -(sym3(hxx, i, j) + hxy[3 * i + j]);
            hyz[3 * i + j] = -(hxy[3 * j + i] + sym3(hyy, i, j));
        }
    }
    double hzz[6];
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            hzz[uv] = -(hxz[3 * i + j] + hyz[3 * i + j]);
        }
    }

    scatter_df3c_hess_same_center_atomic_device(atom_k0, ncoords, hxx, d_hess);
    scatter_df3c_hess_same_center_atomic_device(atom_k1, ncoords, hyy, d_hess);
    scatter_df3c_hess_same_center_atomic_device(atom_dr, ncoords, hzz, d_hess);

    scatter_df3c_hess_cross_center_atomic_device(atom_k0, atom_k1, ncoords, hxy, d_hess);
    scatter_df3c_hess_cross_center_atomic_device(atom_k0, atom_dr, ncoords, hxz, d_hess);
    scatter_df3c_hess_cross_center_atomic_device(atom_k1, atom_dr, ncoords, hyz, d_hess);
}

// ---------------------------------------------------------------------------
// Serial host/device 3c DF `d1` & `d2` contractions (`l_aux <= 6/5, l_obs <= 5/4`)
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_d1_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    double c_buf0[28];
    double c_buf1[28];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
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
                    const double ca = c_cart[ia];
                    if (ca == 0.0) continue;
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const double w = ca * w_obs_cart[ib_c * n_lo + ic];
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

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_d2_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    double c_buf0[21];
    double c_buf1[21];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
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

    double t2_arr[16];
    double prefW_arr[16];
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
                    const double ca = c_cart[ia];
                    if (ca == 0.0) continue;
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const double w = ca * w_obs_cart[ib_c * n_lo + ic];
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

}  // namespace libaoint::gpu::detail
