// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for whole-basis 3-centre 1-electron
// overlap (`ThreeCenterOverlapEngine`, `<P mu nu>`, `d0..d2`) direct contractions:
//   - `contract_overlap_3c_to_aux_serial_device`   (`d0`, `l <= 7`)
//   - `contract_overlap_3c_from_aux_serial_device` (`d0`, `l <= 7`)
//   - `contract_overlap_3c_deriv1_serial_device`   (`d1`, `l <= 6`)
//   - `contract_overlap_3c_deriv2_serial_device`   (`d2`, `l <= 5`)
//
// Exploits `<P mu nu> == <P nu mu>` over canonical orbital shell pairs `(i >= j)`
// and the separability `(T_p^T c_p)_a * (prescale * T_i^T W_obs T_j)_{b,c}` so
// 3D Cartesian intermediate tensors (`21 * 36^3` doubles) are never materialized.

#pragma once

#include "df_contraction_kernels.cuh"
#include "overlap_3c_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Folded canonical OBS shell-pair (`obs_i >= obs_j`) weight loader + 2-axis
// transpose transformation `[dim_i, dim_j]` -> `[ncart(li), ncart(lj)]`
// (`li, lj <= 7`). Returns nullptr if the transformed Cartesian tile is
// identically zero.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_ovlp3c_obs_pair_weight_serial_device(
    int obs_i,
    int obs_j,
    const GpuOneBodyShell& si,
    const GpuOneBodyShell& sj,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_i = si.dim_out;
    const int dim_j = sj.dim_out;
    const auto bf_i = static_cast<std::size_t>(si.bf_offset);
    const auto bf_j = static_cast<std::size_t>(sj.bf_offset);

    bool any_in = false;
    if (obs_i == obs_j) {
        for (int a = 0; a < dim_i; ++a) {
            for (int b = 0; b < dim_j; ++b) {
                const double v =
                    d_D[(bf_i + static_cast<std::size_t>(a)) * nbf +
                        (bf_j + static_cast<std::size_t>(b))];
                w_buf0[a * dim_j + b] = v;
                if (v != 0.0) any_in = true;
            }
        }
    } else {
        for (int a = 0; a < dim_i; ++a) {
            const std::size_t mu = bf_i + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_j; ++b) {
                const std::size_t nu = bf_j + static_cast<std::size_t>(b);
                const double v = d_D[mu * nbf + nu] + d_D[nu * nbf + mu];
                w_buf0[a * dim_j + b] = v;
                if (v != 0.0) any_in = true;
            }
        }
    }
    if (!any_in) return nullptr;

    const double* w_cart = transform_2c_weight_transpose_serial_device(
        si.l, sj.l,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        prescale, ftab, w_buf0, w_buf1);

    const int ncart_ij = gpu_ncart(si.l) * gpu_ncart(sj.l);
    for (int k = 0; k < ncart_ij; ++k) {
        if (w_cart[k] != 0.0) return w_cart;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 1-axis auxiliary shell vector loader + transpose transformation
// `[dim_p]` -> `[ncart(lp)]` (`lp <= 7`, `c_buf1` receives transformed vector).
// Returns nullptr if identically zero.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_ovlp3c_aux_weight_serial_device(
    const GpuOneBodyShell& sp,
    const double* __restrict__ d_c_aux,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ c_buf0,
    double* __restrict__ c_buf1) noexcept
{
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    bool any_in = false;
    for (int a = 0; a < sp.dim_out; ++a) {
        const double v = d_c_aux[bf_p + static_cast<std::size_t>(a)];
        c_buf0[a] = v;
        if (v != 0.0) any_in = true;
    }
    if (!any_in) return nullptr;

    transform_xl_axis_transpose_serial_device(
        sp.l, static_cast<GpuAxisMode>(sp.axis_mode),
        1, 1, scale, ftab, c_buf0, c_buf1);

    const int np = gpu_ncart(sp.l);
    for (int k = 0; k < np; ++k) {
        if (c_buf1[k] != 0.0) return c_buf1;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Chooses the center `Z in {0, 1, 2}` with largest angular momentum to omit
// by 3-centre translational invariance (`X < Y` are the two kept centers).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void choose_ovlp3c_omitted_center_device(
    int la,
    int lb,
    int lc,
    int& Z_out,
    int& X_out,
    int& Y_out) noexcept
{
    int Z = 0;
    if (lb > la && lb >= lc) Z = 1;
    else if (lc > la && lc > lb) Z = 2;
    Z_out = Z;
    X_out = (Z == 0) ? 1 : 0;
    Y_out = (Z == 2) ? 1 : 2;
}

// ---------------------------------------------------------------------------
// Evaluates the 6 active `d1` scalars `[gX_x..z, gY_x..z]` for one Cartesian
// triplet `(ca, cb, cc)` from 1D Obara-Saika tables `(s_x, s_y, s_z)`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_ovlp3c_d1_6_from_1d_device(
    const GpuCcaComp& ca,
    const GpuCcaComp& cb,
    const GpuCcaComp& cc,
    int si_raw,
    int sj_raw,
    int X,
    int stepX,
    double two_aX,
    int Y,
    int stepY,
    double two_aY,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    double (&d6_out)[6]) noexcept
{
    const int ox = ca.lx * si_raw + cb.lx * sj_raw + cc.lx;
    const int oy = ca.ly * si_raw + cb.ly * sj_raw + cc.ly;
    const int oz = ca.lz * si_raw + cb.lz * sj_raw + cc.lz;

    const double sx = s_x[ox];
    const double sy = s_y[oy];
    const double sz = s_z[oz];

    const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
    const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
    const int pw_z[3] = {ca.lz, cb.lz, cc.lz};

    const double gx0 = deriv1_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX);
    const double gx1 = deriv1_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX);
    const double gx2 = deriv1_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX);
    const double gy0 = deriv1_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY);
    const double gy1 = deriv1_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY);
    const double gy2 = deriv1_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY);

    const double syz = sy * sz;
    const double sxz = sx * sz;
    const double sxy = sx * sy;

    d6_out[0] = gx0 * syz;
    d6_out[1] = gx1 * sxz;
    d6_out[2] = gx2 * sxy;
    d6_out[3] = gy0 * syz;
    d6_out[4] = gy1 * sxz;
    d6_out[5] = gy2 * sxy;
}

// ---------------------------------------------------------------------------
// Evaluates the 21 active `d2` scalars `[hXX(6), hYY(6), hXY(9)]` for one
// Cartesian triplet `(ca, cb, cc)` from 1D Obara-Saika tables `(s_x, s_y, s_z)`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_ovlp3c_d2_21_from_1d_device(
    const GpuCcaComp& ca,
    const GpuCcaComp& cb,
    const GpuCcaComp& cc,
    int si_raw,
    int sj_raw,
    int X,
    int stepX,
    double two_aX,
    int Y,
    int stepY,
    double two_aY,
    const double* __restrict__ s_x,
    const double* __restrict__ s_y,
    const double* __restrict__ s_z,
    double (&d21_out)[21]) noexcept
{
    const int ox = ca.lx * si_raw + cb.lx * sj_raw + cc.lx;
    const int oy = ca.ly * si_raw + cb.ly * sj_raw + cc.ly;
    const int oz = ca.lz * si_raw + cb.lz * sj_raw + cc.lz;

    const double sx = s_x[ox];
    const double sy = s_y[oy];
    const double sz = s_z[oz];

    const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
    const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
    const int pw_z[3] = {ca.lz, cb.lz, cc.lz};

    const double gx0 = deriv1_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX);
    const double gx1 = deriv1_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX);
    const double gx2 = deriv1_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX);
    const double gy0 = deriv1_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY);
    const double gy1 = deriv1_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY);
    const double gy2 = deriv1_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY);

    const double four_aX2 = two_aX * two_aX;
    const double four_aY2 = two_aY * two_aY;
    const double four_aXY = two_aX * two_aY;

    const double d2xx0 = deriv2_same_1d_at_device(s_x + ox, stepX, pw_x[X], two_aX, four_aX2);
    const double d2xx1 = deriv2_same_1d_at_device(s_y + oy, stepX, pw_y[X], two_aX, four_aX2);
    const double d2xx2 = deriv2_same_1d_at_device(s_z + oz, stepX, pw_z[X], two_aX, four_aX2);

    const double d2yy0 = deriv2_same_1d_at_device(s_x + ox, stepY, pw_x[Y], two_aY, four_aY2);
    const double d2yy1 = deriv2_same_1d_at_device(s_y + oy, stepY, pw_y[Y], two_aY, four_aY2);
    const double d2yy2 = deriv2_same_1d_at_device(s_z + oz, stepY, pw_z[Y], two_aY, four_aY2);

    const double d2xy0 = deriv2_cross_1d_at_device(
        s_x + ox, stepX, pw_x[X], two_aX, stepY, pw_x[Y], two_aY, four_aXY);
    const double d2xy1 = deriv2_cross_1d_at_device(
        s_y + oy, stepX, pw_y[X], two_aX, stepY, pw_y[Y], two_aY, four_aXY);
    const double d2xy2 = deriv2_cross_1d_at_device(
        s_z + oz, stepX, pw_z[X], two_aX, stepY, pw_z[Y], two_aY, four_aXY);

    const double syz = sy * sz;
    const double sxz = sx * sz;
    const double sxy = sx * sy;

    d21_out[0]  = d2xx0 * syz;
    d21_out[1]  = gx0 * gx1 * sz;
    d21_out[2]  = gx0 * sy * gx2;
    d21_out[3]  = d2xx1 * sxz;
    d21_out[4]  = sx * gx1 * gx2;
    d21_out[5]  = d2xx2 * sxy;

    d21_out[6]  = d2yy0 * syz;
    d21_out[7]  = gy0 * gy1 * sz;
    d21_out[8]  = gy0 * sy * gy2;
    d21_out[9]  = d2yy1 * sxz;
    d21_out[10] = sx * gy1 * gy2;
    d21_out[11] = d2yy2 * sxy;

    d21_out[12] = d2xy0 * syz;
    d21_out[13] = gx0 * gy1 * sz;
    d21_out[14] = gx0 * sy * gy2;
    d21_out[15] = gy0 * gx1 * sz;
    d21_out[16] = d2xy1 * sxz;
    d21_out[17] = sx * gx1 * gy2;
    d21_out[18] = gy0 * sy * gx2;
    d21_out[19] = sx * gy1 * gx2;
    d21_out[20] = d2xy2 * sxy;
}

// ---------------------------------------------------------------------------
// 1. `d0` projection `s_P += sum_{mu in i, nu in j} <P mu nu> W_{mu,nu}`
//    Serial host/device evaluator (`lp, li, lj <= 7`).
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_to_aux_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_s_aux) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const double* w_cart = load_ovlp3c_obs_pair_weight_serial_device(
        task.obs_i, task.obs_j, sb, sc, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);
    if (w_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int sj_raw = lc + 1;
    const int si_raw = (lb + 1) * sj_raw;

    double u_cart[36];
    double u_out[36];
    for (int ia = 0; ia < na; ++ia) u_cart[ia] = 0.0;

    const double ba[3] = {
        sb.center[0] - sa.center[0],
        sb.center[1] - sa.center[1],
        sb.center[2] - sa.center[2],
    };
    const double ca_d[3] = {
        sc.center[0] - sa.center[0],
        sc.center[1] - sa.center[1],
        sc.center[2] - sa.center[2],
    };
    const double cb_d[3] = {
        sc.center[0] - sb.center[0],
        sc.center[1] - sb.center[1],
        sc.center[2] - sb.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    const GpuOneBodyPrim* pa_list = aux_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = obs_prims + sb.prim_offset;
    const GpuOneBodyPrim* pc_list = obs_prims + sc.prim_offset;

    double s_1d[3][Cap1D];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca_p = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cb_p = pb_list[ipb].coeff;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
            const double kab = (ca_p * cb_p) * exp_ab;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            for (int ipc = 0; ipc < sc.nprims; ++ipc) {
                const double gamma = pc_list[ipc].alpha;
                const double cc_p = pc_list[ipc].coeff;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, 0);
                    const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, 0);
                    const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, 0);
                    const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       std::exp(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                const double kabc = kab * cc_p * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_eta = kGpuPi * inv_eta;
                const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                const double sigma = 0.5 * inv_eta;

                for (int ax = 0; ax < 3; ++ax) {
                    const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                    const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                    const double gc = (lc > 0) ? (num_gc[ax] * inv_eta) : 0.0;
                    const double seed = (ax == 0) ? pref : 1.0;
                    compute_overlap_3c_1d_device(
                        la, lb, lc, seed, sigma, ga, gb, gc, s_1d[ax]);
                }

                for (int ib_c = 0; ib_c < nb; ++ib_c) {
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                    for (int ic_c = 0; ic_c < nc; ++ic_c) {
                        const double w = w_cart[ib_c * nc + ic_c];
                        if (w == 0.0) continue;
                        const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                        const int base_x = cb_c.lx * sj_raw + cc_c.lx;
                        const int base_y = cb_c.ly * sj_raw + cc_c.ly;
                        const int base_z = cb_c.lz * sj_raw + cc_c.lz;
                        for (int ia_c = 0; ia_c < na; ++ia_c) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                            const double val =
                                s_1d[0][ca_c.lx * si_raw + base_x] *
                                s_1d[1][ca_c.ly * si_raw + base_y] *
                                s_1d[2][ca_c.lz * si_raw + base_z];
                            u_cart[ia_c] = std::fma(w, val, u_cart[ia_c]);
                        }
                    }
                }
            }
        }
    }

    transform_xl_axis_serial_device(
        la, static_cast<GpuAxisMode>(sa.axis_mode),
        1, 1, 1.0, *tables.fused_xform, u_cart, u_out);

    const auto bf_p = static_cast<std::size_t>(sa.bf_offset);
    for (int a = 0; a < sa.dim_out; ++a) {
        gpu_atomic_add_f64(d_s_aux + bf_p + static_cast<std::size_t>(a), u_out[a]);
    }
}

// ---------------------------------------------------------------------------
// 2. `d0` matrix assembly `V_{mu,nu} += sum_{P in p} c_P <P mu nu>`
//    Serial host/device evaluator (`lp, li, lj <= 7`).
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_from_aux_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ v_buf0,
    double* __restrict__ v_buf1,
    double* __restrict__ d_V_out) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    double c_buf0[36];
    double c_buf1[36];
    const double* c_cart = load_ovlp3c_aux_weight_serial_device(
        sa, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    if (c_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int ncart_obs = nb * nc;
    for (int bc = 0; bc < ncart_obs; ++bc) v_buf0[bc] = 0.0;

    const int sj_raw = lc + 1;
    const int si_raw = (lb + 1) * sj_raw;

    const double ba[3] = {
        sb.center[0] - sa.center[0],
        sb.center[1] - sa.center[1],
        sb.center[2] - sa.center[2],
    };
    const double ca_d[3] = {
        sc.center[0] - sa.center[0],
        sc.center[1] - sa.center[1],
        sc.center[2] - sa.center[2],
    };
    const double cb_d[3] = {
        sc.center[0] - sb.center[0],
        sc.center[1] - sb.center[1],
        sc.center[2] - sb.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    const GpuOneBodyPrim* pa_list = aux_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = obs_prims + sb.prim_offset;
    const GpuOneBodyPrim* pc_list = obs_prims + sc.prim_offset;

    double s_1d[3][Cap1D];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca_p = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cb_p = pb_list[ipb].coeff;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
            const double kab = (ca_p * cb_p) * exp_ab;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            for (int ipc = 0; ipc < sc.nprims; ++ipc) {
                const double gamma = pc_list[ipc].alpha;
                const double cc_p = pc_list[ipc].coeff;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, 0);
                    const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, 0);
                    const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, 0);
                    const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       std::exp(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                const double kabc = kab * cc_p * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_eta = kGpuPi * inv_eta;
                const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                const double sigma = 0.5 * inv_eta;

                for (int ax = 0; ax < 3; ++ax) {
                    const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                    const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                    const double gc = (lc > 0) ? (num_gc[ax] * inv_eta) : 0.0;
                    const double seed = (ax == 0) ? pref : 1.0;
                    compute_overlap_3c_1d_device(
                        la, lb, lc, seed, sigma, ga, gb, gc, s_1d[ax]);
                }

                for (int ia_c = 0; ia_c < na; ++ia_c) {
                    const double ca_w = c_cart[ia_c];
                    if (ca_w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                    const int ax_off = ca_c.lx * si_raw;
                    const int ay_off = ca_c.ly * si_raw;
                    const int az_off = ca_c.lz * si_raw;
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                        const int bx_off = ax_off + cb_c.lx * sj_raw;
                        const int by_off = ay_off + cb_c.ly * sj_raw;
                        const int bz_off = az_off + cb_c.lz * sj_raw;
                        for (int ic_c = 0; ic_c < nc; ++ic_c) {
                            const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                            const double val =
                                s_1d[0][bx_off + cc_c.lx] *
                                s_1d[1][by_off + cc_c.ly] *
                                s_1d[2][bz_off + cc_c.lz];
                            v_buf0[ib_c * nc + ic_c] =
                                std::fma(ca_w, val, v_buf0[ib_c * nc + ic_c]);
                        }
                    }
                }
            }
        }
    }

    const double* v_blk = transform_2c_axes_serial_device(
        lb, lc,
        static_cast<GpuAxisMode>(sb.axis_mode),
        static_cast<GpuAxisMode>(sc.axis_mode),
        prescale, *tables.fused_xform, v_buf0, v_buf1);

    const int dim_b = sb.dim_out;
    const int dim_c = sc.dim_out;
    const auto bf_b = static_cast<std::size_t>(sb.bf_offset);
    const auto bf_c = static_cast<std::size_t>(sc.bf_offset);
    const bool same_obs = (task.obs_i == task.obs_j);

    for (int a = 0; a < dim_b; ++a) {
        const std::size_t mu = bf_b + static_cast<std::size_t>(a);
        for (int b = 0; b < dim_c; ++b) {
            const std::size_t nu = bf_c + static_cast<std::size_t>(b);
            const double val = v_blk[a * dim_c + b];
            gpu_atomic_add_f64(d_V_out + mu * nbf + nu, val);
            if (!same_obs) {
                gpu_atomic_add_f64(d_V_out + nu * nbf + mu, val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. `d1` nuclear gradient contraction (`lp, li, lj <= 6`)
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_deriv1_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const int atoms_c[3] = {sa.atom, sb.atom, sc.atom};
    if ((atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) ||
        (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2])) {
        return;
    }

    double c_buf0[28];
    double c_buf1[28];
    const double* c_cart = load_ovlp3c_aux_weight_serial_device(
        sa, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    if (c_cart == nullptr) return;

    const double* w_cart = load_ovlp3c_obs_pair_weight_serial_device(
        task.obs_i, task.obs_j, sb, sc, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);
    if (w_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    int Z = 0, X = 1, Y = 2;
    choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

    const int imax = la + (Z != 0 ? 1 : 0);
    const int jmax = lb + (Z != 1 ? 1 : 0);
    const int kmax = lc + (Z != 2 ? 1 : 0);
    const int sj_raw = kmax + 1;
    const int si_raw = (jmax + 1) * sj_raw;
    const int steps[3] = {si_raw, sj_raw, 1};
    const int stepX = steps[X];
    const int stepY = steps[Y];

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);

    const double ba[3] = {
        sb.center[0] - sa.center[0],
        sb.center[1] - sa.center[1],
        sb.center[2] - sa.center[2],
    };
    const double ca_d[3] = {
        sc.center[0] - sa.center[0],
        sc.center[1] - sa.center[1],
        sc.center[2] - sa.center[2],
    };
    const double cb_d[3] = {
        sc.center[0] - sb.center[0],
        sc.center[1] - sb.center[1],
        sc.center[2] - sb.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    const GpuOneBodyPrim* pa_list = aux_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = obs_prims + sb.prim_offset;
    const GpuOneBodyPrim* pc_list = obs_prims + sc.prim_offset;

    double s_1d[3][Cap1D];
    double acc6[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca_p = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cb_p = pb_list[ipb].coeff;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
            const double kab = (ca_p * cb_p) * exp_ab;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            for (int ipc = 0; ipc < sc.nprims; ++ipc) {
                const double gamma = pc_list[ipc].alpha;
                const double cc_p = pc_list[ipc].coeff;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, 1);
                    const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, 1);
                    const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, 1);
                    const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       std::exp(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                const double kabc = kab * cc_p * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_eta = kGpuPi * inv_eta;
                const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double two_exps[3] = {2.0 * alpha, 2.0 * beta, 2.0 * gamma};
                const double two_aX = two_exps[X];
                const double two_aY = two_exps[Y];

                for (int ax = 0; ax < 3; ++ax) {
                    const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                    const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                    const double gc = (kmax > 0) ? (num_gc[ax] * inv_eta) : 0.0;
                    const double seed = (ax == 0) ? pref : 1.0;
                    compute_overlap_3c_1d_device(
                        imax, jmax, kmax, seed, sigma, ga, gb, gc, s_1d[ax]);
                }

                for (int ia_c = 0; ia_c < na; ++ia_c) {
                    const double ca_w = c_cart[ia_c];
                    if (ca_w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                        for (int ic_c = 0; ic_c < nc; ++ic_c) {
                            const double w = ca_w * w_cart[ib_c * nc + ic_c];
                            if (w == 0.0) continue;
                            const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                            double d6[6];
                            eval_ovlp3c_d1_6_from_1d_device(
                                ca_c, cb_c, cc_c, si_raw, sj_raw,
                                X, stepX, two_aX, Y, stepY, two_aY,
                                s_1d[0], s_1d[1], s_1d[2], d6);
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
        atoms_c[X], atoms_c[Y], atoms_c[Z], acc6, d_grad);
}

// ---------------------------------------------------------------------------
// 4. `d2` nuclear Hessian contraction (`lp, li, lj <= 5`)
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_deriv2_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const int atoms_c[3] = {sa.atom, sb.atom, sc.atom};
    if ((atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) ||
        (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2])) {
        return;
    }

    double c_buf0[21];
    double c_buf1[21];
    const double* c_cart = load_ovlp3c_aux_weight_serial_device(
        sa, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    if (c_cart == nullptr) return;

    const double* w_cart = load_ovlp3c_obs_pair_weight_serial_device(
        task.obs_i, task.obs_j, sb, sc, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);
    if (w_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    int Z = 0, X = 1, Y = 2;
    choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

    const int imax = la + (Z != 0 ? 2 : 0);
    const int jmax = lb + (Z != 1 ? 2 : 0);
    const int kmax = lc + (Z != 2 ? 2 : 0);
    const int sj_raw = kmax + 1;
    const int si_raw = (jmax + 1) * sj_raw;
    const int steps[3] = {si_raw, sj_raw, 1};
    const int stepX = steps[X];
    const int stepY = steps[Y];

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);

    const double ba[3] = {
        sb.center[0] - sa.center[0],
        sb.center[1] - sa.center[1],
        sb.center[2] - sa.center[2],
    };
    const double ca_d[3] = {
        sc.center[0] - sa.center[0],
        sc.center[1] - sa.center[1],
        sc.center[2] - sa.center[2],
    };
    const double cb_d[3] = {
        sc.center[0] - sb.center[0],
        sc.center[1] - sb.center[1],
        sc.center[2] - sb.center[2],
    };
    const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
    const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
    const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

    const GpuOneBodyPrim* pa_list = aux_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = obs_prims + sb.prim_offset;
    const GpuOneBodyPrim* pc_list = obs_prims + sc.prim_offset;

    double s_1d[3][Cap1D];
    double acc21[21]{};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca_p = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cb_p = pb_list[ipb].coeff;
            const double p = alpha + beta;
            const double inv_p = 1.0 / p;
            const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
            const double kab = (ca_p * cb_p) * exp_ab;
            if (kab == 0.0) continue;

            const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
            const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
            const double num_gc[3] = {
                -(alpha * ca_d[0] + beta * cb_d[0]),
                -(alpha * ca_d[1] + beta * cb_d[1]),
                -(alpha * ca_d[2] + beta * cb_d[2]),
            };
            const double pc0 = num_gc[0] * inv_p;
            const double pc1 = num_gc[1] * inv_p;
            const double pc2_z = num_gc[2] * inv_p;
            const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

            for (int ipc = 0; ipc < sc.nprims; ++ipc) {
                const double gamma = pc_list[ipc].alpha;
                const double cc_p = pc_list[ipc].coeff;
                const double inv_eta = 1.0 / (p + gamma);
                const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                    const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, 2);
                    const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, 2);
                    const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, 2);
                    const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                       (inv_eta * std::sqrt(inv_eta)) *
                                       std::exp(-0.9375 * (arg_ab + arg_pc));
                    if (bnd < 1.0e-19) continue;
                }
                const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                const double kabc = kab * cc_p * exp_pc;
                if (kabc == 0.0) continue;

                const double pi_eta = kGpuPi * inv_eta;
                const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                const double sigma = 0.5 * inv_eta;
                const double two_exps[3] = {2.0 * alpha, 2.0 * beta, 2.0 * gamma};
                const double two_aX = two_exps[X];
                const double two_aY = two_exps[Y];

                for (int ax = 0; ax < 3; ++ax) {
                    const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                    const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                    const double gc = (kmax > 0) ? (num_gc[ax] * inv_eta) : 0.0;
                    const double seed = (ax == 0) ? pref : 1.0;
                    compute_overlap_3c_1d_device(
                        imax, jmax, kmax, seed, sigma, ga, gb, gc, s_1d[ax]);
                }

                for (int ia_c = 0; ia_c < na; ++ia_c) {
                    const double ca_w = c_cart[ia_c];
                    if (ca_w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                        for (int ic_c = 0; ic_c < nc; ++ic_c) {
                            const double w = ca_w * w_cart[ib_c * nc + ic_c];
                            if (w == 0.0) continue;
                            const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                            double d21[21];
                            eval_ovlp3c_d2_21_from_1d_device(
                                ca_c, cb_c, cc_c, si_raw, sj_raw,
                                X, stepX, two_aX, Y, stepY, two_aY,
                                s_1d[0], s_1d[1], s_1d[2], d21);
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
        atoms_c[X], atoms_c[Y], atoms_c[Z], ncoords, acc21, d_hess);
}

}  // namespace libaoint::gpu::detail
