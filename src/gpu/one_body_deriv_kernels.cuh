// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical evaluators and Hermite-projection helpers for
// 1-electron nuclear-coordinate gradient (`d1`) and Hessian (`d2`) direct
// density-matrix contractions (`BraKet::x_x`):
//   - Family A-1: `overlap` and `kinetic` (`d1`: `min(la,lb) <= 5`,
//                 `d2`: `min(la,lb) <= 4`)
//   - Family A-2: `emultipole1..3` and `sphemultipole` (`d1`: `l <= 5`,
//                 `d2`: `l <= 4`, fixed expansion origin)
//   - Family B:   `nuclear`, `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear`
//                 (`d1`: `l <= 5`, `d2`: `l <= 4`, point & finite Gaussian
//                 charges via `O(1)`-memory Hermite density projection)
//   - Family C:   relativistic 4-component `opVop` (`d1`: `l <= 4`,
//                 `d2`: `l <= 3`, including exact distributional Poisson cusp
//                 for `d2` coincident `(s|s)` + bare point charge).

#pragma once

#include "one_body_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// 2-axis transposed weight transform `[dim_a, dim_b]` -> `[na, nb]`
// (`W_cart = prescale * (T_a^T * W * T_b)`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_1e_weight_transpose_serial_device(
    int la,
    int lb,
    GpuAxisMode ma,
    GpuAxisMode mb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int dim_a = gpu_axis_output_dim(la, ma);
    const int nb = gpu_ncart(lb);
    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = buf0;
    double* nxt = buf1;
    int cur_b = gpu_axis_output_dim(lb, mb);
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_transpose_serial_device(
            lb, mb, dim_a, 1, prescale, ftab, cur, nxt);
        cur_b = nb;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_transpose_serial_device(
            la, ma, 1, cur_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = gpu_ncart(la) * nb;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

LIBAOINT_GPU_HOST_DEVICE inline void load_1e_pair_weight_component_device(
    int sh_i,
    int sh_j,
    int bf_a,
    int dim_a,
    int bf_b,
    int dim_b,
    bool antisym_offdiag,
    const double* __restrict__ d_D_comp,
    std::size_t nbf,
    double* __restrict__ dst) noexcept
{
    const auto a0 = static_cast<std::size_t>(bf_a);
    const auto b0 = static_cast<std::size_t>(bf_b);
    if (sh_i == sh_j) {
        for (int a = 0; a < dim_a; ++a) {
            for (int b = 0; b < dim_b; ++b) {
                dst[a * dim_b + b] =
                    d_D_comp[(a0 + static_cast<std::size_t>(a)) * nbf +
                             (b0 + static_cast<std::size_t>(b))];
            }
        }
    } else if (!antisym_offdiag) {
        for (int a = 0; a < dim_a; ++a) {
            for (int b = 0; b < dim_b; ++b) {
                const std::size_t r = a0 + static_cast<std::size_t>(a);
                const std::size_t c = b0 + static_cast<std::size_t>(b);
                dst[a * dim_b + b] = d_D_comp[r * nbf + c] + d_D_comp[c * nbf + r];
            }
        }
    } else {
        for (int a = 0; a < dim_a; ++a) {
            for (int b = 0; b < dim_b; ++b) {
                const std::size_t r = a0 + static_cast<std::size_t>(a);
                const std::size_t c = b0 + static_cast<std::size_t>(b);
                dst[a * dim_b + b] = d_D_comp[r * nbf + c] - d_D_comp[c * nbf + r];
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_1e_grad_pair_atomic_device(
    int atom_a,
    int atom_b,
    const double (&ga)[3],
    const double (&gb)[3],
    double* __restrict__ d_grad) noexcept
{
    for (int ax = 0; ax < 3; ++ax) {
        if (atom_a >= 0) gpu_atomic_add_f64(d_grad + 3 * atom_a + ax, ga[ax]);
        if (atom_b >= 0) gpu_atomic_add_f64(d_grad + 3 * atom_b + ax, gb[ax]);
    }
}

// Scatters upper-triangle `h_xx[6]` (`gpu_tri_index(3, i, j)`) onto symmetric
// `3x3` diagonal block `(atom, atom)` of `d_hess`.
LIBAOINT_GPU_HOST_DEVICE inline void scatter_1e_hess_same_center_atomic_device(
    int atom,
    std::size_t ncoords,
    const double (&h_xx)[6],
    double* __restrict__ d_hess) noexcept
{
    if (atom < 0) return;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const int lo = (i < j) ? i : j;
            const int hi = (i < j) ? j : i;
            const double val = h_xx[gpu_tri_index(3, lo, hi)];
            gpu_atomic_add_f64(
                d_hess + static_cast<std::size_t>(3 * atom + i) * ncoords +
                    static_cast<std::size_t>(3 * atom + j),
                val);
        }
    }
}

// Scatters full `3x3` cross-center block `h_xy[3*i + j]` onto `(atom_x, atom_y)`
// and its transpose `(atom_y, atom_x)` of `d_hess` (safe even when `atom_x == atom_y`).
LIBAOINT_GPU_HOST_DEVICE inline void scatter_1e_hess_cross_center_atomic_device(
    int atom_x,
    int atom_y,
    std::size_t ncoords,
    const double (&h_xy)[9],
    double* __restrict__ d_hess) noexcept
{
    if (atom_x < 0 || atom_y < 0) return;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double val = h_xy[3 * i + j];
            const std::size_t rx = static_cast<std::size_t>(3 * atom_x + i);
            const std::size_t cy = static_cast<std::size_t>(3 * atom_y + j);
            gpu_atomic_add_f64(d_hess + rx * ncoords + cy, val);
            gpu_atomic_add_f64(d_hess + cy * ncoords + rx, val);
        }
    }
}

// ---------------------------------------------------------------------------
// Family A-1: `overlap` and `kinetic` `d1` & `d2` direct pair contractions
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_ovlp_kin_deriv1_pair_serial_device(
    int sh_i,
    int sh_j,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double (&grad_a_out)[3]) noexcept
{
    grad_a_out[0] = 0.0;
    grad_a_out[1] = 0.0;
    grad_a_out[2] = 0.0;

    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sa.atom == sb.atom) return;

    const int la = sa.l;
    const int lb = sb.l;
    load_1e_pair_weight_component_device(
        sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
        /*antisym_offdiag=*/false, d_D, nbf, w_buf0);
    const double* w_cart = transform_1e_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int X = (la <= lb) ? 0 : 1;
    const int kin_extra = is_kinetic ? 1 : 0;
    const int imax = la + (X == 0 ? 1 : 0);
    const int jmax = lb + (X == 1 ? 1 : 0);
    const int imax_s = imax + kin_extra;
    const int jmax_s = jmax + kin_extra;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if (!is_kinetic && la == 0 && lb == 0 && ab2 == 0.0) return;

    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double s_ov[9][9];
    double d_raw[8][8];
    double S0[3][7][7];
    double S1[3][7][7];
    double D0[3][7][7];
    double D1[3][7][7];
    double acc_x[3] = {0.0, 0.0, 0.0};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double x = kGpuPi * inv_z;
            const double pref = (is_kinetic ? 0.5 : 1.0) * (x * std::sqrt(x)) * scale;
            const double sigma = 0.5 * inv_z;
            const double mu = alpha * beta * inv_z;
            const double two_a = 2.0 * alpha;
            const double two_b = 2.0 * beta;
            const double four_ab = two_a * two_b;
            const double two_aX = (X == 0) ? two_a : two_b;
            const double wb_neg = -beta * inv_z;
            const double wa_pos = alpha * inv_z;

            for (int ax = 0; ax < 3; ++ax) {
                const double xpa = wb_neg * ab[ax];
                const double xpb = wa_pos * ab[ax];
                compute_overlap_1d_device<9>(imax_s, jmax_s, sigma, xpa, xpb, s_ov);

                for (int i = 0; i <= la; ++i) {
                    for (int j = 0; j <= lb; ++j) {
                        S0[ax][i][j] = s_ov[i][j];
                        if (X == 0) {
                            double v1 = two_aX * s_ov[i + 1][j];
                            if (i > 0) v1 -= static_cast<double>(i) * s_ov[i - 1][j];
                            S1[ax][i][j] = v1;
                        } else {
                            double v1 = two_aX * s_ov[i][j + 1];
                            if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                            S1[ax][i][j] = v1;
                        }
                    }
                }

                if (is_kinetic) {
                    for (int i = 0; i <= imax; ++i) {
                        for (int j = 0; j <= jmax; ++j) {
                            double dv = four_ab * s_ov[i + 1][j + 1];
                            if (i > 0) dv -= two_b * static_cast<double>(i) * s_ov[i - 1][j + 1];
                            if (j > 0) dv -= two_a * static_cast<double>(j) * s_ov[i + 1][j - 1];
                            if (i > 0 && j > 0) {
                                dv += static_cast<double>(i * j) * s_ov[i - 1][j - 1];
                            }
                            d_raw[i][j] = dv;
                        }
                    }
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            D0[ax][i][j] = d_raw[i][j];
                            if (X == 0) {
                                double v1 = two_aX * d_raw[i + 1][j];
                                if (i > 0) v1 -= static_cast<double>(i) * d_raw[i - 1][j];
                                D1[ax][i][j] = v1;
                            } else {
                                double v1 = two_aX * d_raw[i][j + 1];
                                if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                                D1[ax][i][j] = v1;
                            }
                        }
                    }
                    const double g = (X == 0) ? (two_a * xpa) : (two_b * xpb);
                    const double g2 = g * g;
                    D0[ax][0][0] = 2.0 * mu - g2;
                    D1[ax][0][0] = g * (6.0 * mu - g2);
                }
            }

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                const int ix = ca_c.lx, iy = ca_c.ly, iz = ca_c.lz;
                for (int ib = 0; ib < nb; ++ib) {
                    const double w = pref * w_cart[ia * nb + ib];
                    if (w == 0.0) continue;
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const int jx = cb_c.lx, jy = cb_c.ly, jz = cb_c.lz;
                    const double sx0 = S0[0][ix][jx], sy0 = S0[1][iy][jy], sz0 = S0[2][iz][jz];
                    const double sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];

                    if (!is_kinetic) {
                        acc_x[0] = std::fma(w, sx1 * sy0 * sz0, acc_x[0]);
                        acc_x[1] = std::fma(w, sx0 * sy1 * sz0, acc_x[1]);
                        acc_x[2] = std::fma(w, sx0 * sy0 * sz1, acc_x[2]);
                    } else {
                        const double dx0 = D0[0][ix][jx], dy0 = D0[1][iy][jy], dz0 = D0[2][iz][jz];
                        const double dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                        acc_x[0] = std::fma(w, dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0), acc_x[0]);
                        acc_x[1] = std::fma(w, dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0), acc_x[1]);
                        acc_x[2] = std::fma(w, dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0), acc_x[2]);
                    }
                }
            }
        }
    }

    const double sign_a = (X == 0) ? 1.0 : -1.0;
    grad_a_out[0] = sign_a * acc_x[0];
    grad_a_out[1] = sign_a * acc_x[1];
    grad_a_out[2] = sign_a * acc_x[2];
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_ovlp_kin_deriv2_pair_serial_device(
    int sh_i,
    int sh_j,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double (&hess6_out)[6]) noexcept
{
    for (int uv = 0; uv < 6; ++uv) hess6_out[uv] = 0.0;

    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sa.atom == sb.atom) return;

    const int la = sa.l;
    const int lb = sb.l;
    load_1e_pair_weight_component_device(
        sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
        /*antisym_offdiag=*/false, d_D, nbf, w_buf0);
    const double* w_cart = transform_1e_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int X = (la <= lb) ? 0 : 1;
    const int kin_extra = is_kinetic ? 1 : 0;
    const int imax = la + (X == 0 ? 2 : 0);
    const int jmax = lb + (X == 1 ? 2 : 0);
    const int imax_s = imax + kin_extra;
    const int jmax_s = jmax + kin_extra;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double s_ov[10][10];
    double d_raw[9][9];
    double S0[3][7][7];
    double S1[3][7][7];
    double S2[3][7][7];
    double D0[3][7][7];
    double D1[3][7][7];
    double D2[3][7][7];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double x = kGpuPi * inv_z;
            const double pref = (is_kinetic ? 0.5 : 1.0) * (x * std::sqrt(x)) * scale;
            const double sigma = 0.5 * inv_z;
            const double mu = alpha * beta * inv_z;
            const double two_a = 2.0 * alpha;
            const double two_b = 2.0 * beta;
            const double four_ab = two_a * two_b;
            const double two_aX = (X == 0) ? two_a : two_b;
            const double four_aX2 = two_aX * two_aX;
            const double wb_neg = -beta * inv_z;
            const double wa_pos = alpha * inv_z;

            for (int ax = 0; ax < 3; ++ax) {
                const double xpa = wb_neg * ab[ax];
                const double xpb = wa_pos * ab[ax];
                const double g = (X == 0) ? (two_a * xpa) : (two_b * xpb);
                const double g2 = g * g;
                compute_overlap_1d_device<10>(imax_s, jmax_s, sigma, xpa, xpb, s_ov);

                for (int i = 0; i <= la; ++i) {
                    for (int j = 0; j <= lb; ++j) {
                        S0[ax][i][j] = s_ov[i][j];
                        if (X == 0) {
                            double v1 = two_aX * s_ov[i + 1][j];
                            if (i > 0) v1 -= static_cast<double>(i) * s_ov[i - 1][j];
                            S1[ax][i][j] = v1;
                            double v2 = four_aX2 * s_ov[i + 2][j] -
                                        two_aX * static_cast<double>(2 * i + 1) * s_ov[i][j];
                            if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * s_ov[i - 2][j];
                            S2[ax][i][j] = v2;
                        } else {
                            double v1 = two_aX * s_ov[i][j + 1];
                            if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                            S1[ax][i][j] = v1;
                            double v2 = four_aX2 * s_ov[i][j + 2] -
                                        two_aX * static_cast<double>(2 * j + 1) * s_ov[i][j];
                            if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * s_ov[i][j - 2];
                            S2[ax][i][j] = v2;
                        }
                    }
                }
                S2[ax][0][0] = g2 - 2.0 * mu;

                if (is_kinetic) {
                    for (int i = 0; i <= imax; ++i) {
                        for (int j = 0; j <= jmax; ++j) {
                            double dv = four_ab * s_ov[i + 1][j + 1];
                            if (i > 0) dv -= two_b * static_cast<double>(i) * s_ov[i - 1][j + 1];
                            if (j > 0) dv -= two_a * static_cast<double>(j) * s_ov[i + 1][j - 1];
                            if (i > 0 && j > 0) {
                                dv += static_cast<double>(i * j) * s_ov[i - 1][j - 1];
                            }
                            d_raw[i][j] = dv;
                        }
                    }
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            D0[ax][i][j] = d_raw[i][j];
                            if (X == 0) {
                                double v1 = two_aX * d_raw[i + 1][j];
                                if (i > 0) v1 -= static_cast<double>(i) * d_raw[i - 1][j];
                                D1[ax][i][j] = v1;
                                double v2 = four_aX2 * d_raw[i + 2][j] -
                                            two_aX * static_cast<double>(2 * i + 1) * d_raw[i][j];
                                if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * d_raw[i - 2][j];
                                D2[ax][i][j] = v2;
                            } else {
                                double v1 = two_aX * d_raw[i][j + 1];
                                if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                                D1[ax][i][j] = v1;
                                double v2 = four_aX2 * d_raw[i][j + 2] -
                                            two_aX * static_cast<double>(2 * j + 1) * d_raw[i][j];
                                if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * d_raw[i][j - 2];
                                D2[ax][i][j] = v2;
                            }
                        }
                    }
                    D0[ax][0][0] = 2.0 * mu - g2;
                    D1[ax][0][0] = g * (6.0 * mu - g2);
                    D2[ax][0][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
                }
            }

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                const int ix = ca_c.lx, iy = ca_c.ly, iz = ca_c.lz;
                for (int ib = 0; ib < nb; ++ib) {
                    const double w = pref * w_cart[ia * nb + ib];
                    if (w == 0.0) continue;
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const int jx = cb_c.lx, jy = cb_c.ly, jz = cb_c.lz;
                    const double sx0 = S0[0][ix][jx], sy0 = S0[1][iy][jy], sz0 = S0[2][iz][jz];
                    const double sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                    const double sx2 = S2[0][ix][jx], sy2 = S2[1][iy][jy], sz2 = S2[2][iz][jz];

                    if (!is_kinetic) {
                        hess6_out[0] = std::fma(w, sx2 * sy0 * sz0, hess6_out[0]);
                        hess6_out[1] = std::fma(w, sx1 * sy1 * sz0, hess6_out[1]);
                        hess6_out[2] = std::fma(w, sx1 * sy0 * sz1, hess6_out[2]);
                        hess6_out[3] = std::fma(w, sx0 * sy2 * sz0, hess6_out[3]);
                        hess6_out[4] = std::fma(w, sx0 * sy1 * sz1, hess6_out[4]);
                        hess6_out[5] = std::fma(w, sx0 * sy0 * sz2, hess6_out[5]);
                    } else {
                        const double dx0 = D0[0][ix][jx], dy0 = D0[1][iy][jy], dz0 = D0[2][iz][jz];
                        const double dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                        const double dx2 = D2[0][ix][jx], dy2 = D2[1][iy][jy], dz2 = D2[2][iz][jz];
                        hess6_out[0] = std::fma(w, dx2 * sy0 * sz0 + sx2 * (dy0 * sz0 + sy0 * dz0), hess6_out[0]);
                        hess6_out[1] = std::fma(w, dx1 * sy1 * sz0 + sx1 * dy1 * sz0 + sx1 * sy1 * dz0, hess6_out[1]);
                        hess6_out[2] = std::fma(w, dx1 * sy0 * sz1 + sx1 * dy0 * sz1 + sx1 * sy0 * dz1, hess6_out[2]);
                        hess6_out[3] = std::fma(w, dy2 * sx0 * sz0 + sy2 * (dx0 * sz0 + sx0 * dz0), hess6_out[3]);
                        hess6_out[4] = std::fma(w, dx0 * sy1 * sz1 + sx0 * dy1 * sz1 + sx0 * sy1 * dz1, hess6_out[4]);
                        hess6_out[5] = std::fma(w, dz2 * sx0 * sy0 + sz2 * (dx0 * sy0 + sx0 * dy0), hess6_out[5]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Family A-2: `emultipole1..3` & `sphemultipole` `d1` & `d2` pair contractions
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void prepare_multipole_weight_cart_serial_device(
    int sh_i,
    int sh_j,
    int order,
    bool is_spherical,
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ w_mom_out) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;
    const std::size_t mat_stride = nbf * nbf;

    if (is_spherical) {
        for (int idx = 0; idx < nmom * cart_sz; ++idx) w_mom_out[idx] = 0.0;
    }

    for (int op = 0; op < ncomp; ++op) {
        load_1e_pair_weight_component_device(
            sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
            /*antisym_offdiag=*/false, d_D + static_cast<std::size_t>(op) * mat_stride,
            nbf, w_buf0);
        const double* w_cart = transform_1e_weight_transpose_serial_device(
            la, lb,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        if (!is_spherical) {
            double* dst = w_mom_out + op * cart_sz;
            for (int k = 0; k < cart_sz; ++k) dst[k] = w_cart[k];
        } else {
            const auto& csr = *tables.sphe_multipole_csr;
            const int p0 = csr.row_ptr[static_cast<std::size_t>(op)];
            const int p1 = csr.row_ptr[static_cast<std::size_t>(op + 1)];
            for (int p = p0; p < p1; ++p) {
                const int m_idx = csr.moment[static_cast<std::size_t>(p)];
                const double cf = csr.coef[static_cast<std::size_t>(p)];
                double* dst = w_mom_out + m_idx * cart_sz;
                for (int k = 0; k < cart_sz; ++k) {
                    dst[k] = std::fma(cf, w_cart[k], dst[k]);
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline double eval_multipole_1d_deriv_device(
    const double (&M)[5][7][11],
    int n,
    int ia,
    int ib,
    int da,
    int db,
    double two_a,
    double two_b) noexcept
{
    auto m_da = [&](int j) noexcept -> double {
        if (da == 0) return M[n][ia][j];
        if (da == 1) {
            double v = two_a * M[n][ia + 1][j];
            if (ia > 0) v -= static_cast<double>(ia) * M[n][ia - 1][j];
            return v;
        }
        double v = (two_a * two_a) * M[n][ia + 2][j] -
                   two_a * static_cast<double>(2 * ia + 1) * M[n][ia][j];
        if (ia >= 2) v += static_cast<double>(ia * (ia - 1)) * M[n][ia - 2][j];
        return v;
    };

    if (db == 0) return m_da(ib);
    if (db == 1) {
        double v = two_b * m_da(ib + 1);
        if (ib > 0) v -= static_cast<double>(ib) * m_da(ib - 1);
        return v;
    }
    double v = (two_b * two_b) * m_da(ib + 2) -
               two_b * static_cast<double>(2 * ib + 1) * m_da(ib);
    if (ib >= 2) v += static_cast<double>(ib * (ib - 1)) * m_da(ib - 2);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_multipole_deriv1_pair_serial_device(
    int sh_i,
    int sh_j,
    int order,
    bool is_spherical,
    const double origin[3],
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ w_mom,
    double (&ga_out)[3],
    double (&gb_out)[3]) noexcept
{
    for (int ax = 0; ax < 3; ++ax) {
        ga_out[ax] = 0.0;
        gb_out[ax] = 0.0;
    }

    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) return;

    prepare_multipole_weight_cart_serial_device(
        sh_i, sh_j, order, is_spherical, sa, sb, d_D, nbf, prescale, tables,
        w_buf0, w_buf1, w_mom);

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int nmom = gpu_num_multipoles(order);
    const int imax = la + 1;
    const int jmax = lb + 1 + order;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double bo[3] = {
        sb.center[0] - origin[0],
        sb.center[1] - origin[1],
        sb.center[2] - origin[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double M[3][5][7][11];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double x = kGpuPi * inv_z;
            const double pref = (x * std::sqrt(x)) * scale;
            const double sigma = 0.5 * inv_z;
            const double wb_neg = -beta * inv_z;
            const double wa_pos = alpha * inv_z;
            const double two_a = 2.0 * alpha;
            const double two_b = 2.0 * beta;

            for (int ax = 0; ax < 3; ++ax) {
                compute_overlap_1d_device<11>(
                    imax, jmax, sigma, wb_neg * ab[ax], wa_pos * ab[ax], M[ax][0]);
                const double vbo = bo[ax];
                for (int n = 1; n <= order; ++n) {
                    const int jlim = jmax - n;
                    for (int i = 0; i <= imax; ++i) {
                        for (int j = 0; j <= jlim; ++j) {
                            M[ax][n][i][j] = std::fma(vbo, M[ax][n - 1][i][j], M[ax][n - 1][i][j + 1]);
                        }
                    }
                }
            }

            for (int m = 0; m < nmom; ++m) {
                const GpuMultipoleTriple1e mt = kGpuMultipoleTriples1e[static_cast<std::size_t>(m)];
                const double* wm = w_mom + m * cart_sz;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const double w = pref * wm[ia * nb + ib];
                        if (w == 0.0) continue;
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);

                        const double mx0 = M[0][mt.kx][ca_c.lx][cb_c.lx];
                        const double my0 = M[1][mt.ky][ca_c.ly][cb_c.ly];
                        const double mz0 = M[2][mt.kz][ca_c.lz][cb_c.lz];

                        const double mAx = eval_multipole_1d_deriv_device(
                            M[0], mt.kx, ca_c.lx, cb_c.lx, 1, 0, two_a, two_b);
                        const double mAy = eval_multipole_1d_deriv_device(
                            M[1], mt.ky, ca_c.ly, cb_c.ly, 1, 0, two_a, two_b);
                        const double mAz = eval_multipole_1d_deriv_device(
                            M[2], mt.kz, ca_c.lz, cb_c.lz, 1, 0, two_a, two_b);

                        const double mBx = eval_multipole_1d_deriv_device(
                            M[0], mt.kx, ca_c.lx, cb_c.lx, 0, 1, two_a, two_b);
                        const double mBy = eval_multipole_1d_deriv_device(
                            M[1], mt.ky, ca_c.ly, cb_c.ly, 0, 1, two_a, two_b);
                        const double mBz = eval_multipole_1d_deriv_device(
                            M[2], mt.kz, ca_c.lz, cb_c.lz, 0, 1, two_a, two_b);

                        ga_out[0] = std::fma(w, mAx * my0 * mz0, ga_out[0]);
                        ga_out[1] = std::fma(w, mx0 * mAy * mz0, ga_out[1]);
                        ga_out[2] = std::fma(w, mx0 * my0 * mAz, ga_out[2]);

                        gb_out[0] = std::fma(w, mBx * my0 * mz0, gb_out[0]);
                        gb_out[1] = std::fma(w, mx0 * mBy * mz0, gb_out[1]);
                        gb_out[2] = std::fma(w, mx0 * my0 * mBz, gb_out[2]);
                    }
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_multipole_deriv2_pair_serial_device(
    int sh_i,
    int sh_j,
    int order,
    bool is_spherical,
    const double origin[3],
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ w_mom,
    double (&h_aa)[6],
    double (&h_ab)[9],
    double (&h_bb)[6]) noexcept
{
    for (int i = 0; i < 6; ++i) {
        h_aa[i] = 0.0;
        h_bb[i] = 0.0;
    }
    for (int i = 0; i < 9; ++i) h_ab[i] = 0.0;

    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) return;

    prepare_multipole_weight_cart_serial_device(
        sh_i, sh_j, order, is_spherical, sa, sb, d_D, nbf, prescale, tables,
        w_buf0, w_buf1, w_mom);

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int nmom = gpu_num_multipoles(order);
    const int imax = la + 2;
    const int jmax = lb + 2 + order;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double bo[3] = {
        sb.center[0] - origin[0],
        sb.center[1] - origin[1],
        sb.center[2] - origin[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double M[3][5][7][11];
    double acc21[21]{};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double x = kGpuPi * inv_z;
            const double pref = (x * std::sqrt(x)) * scale;
            const double sigma = 0.5 * inv_z;
            const double wb_neg = -beta * inv_z;
            const double wa_pos = alpha * inv_z;
            const double two_a = 2.0 * alpha;
            const double two_b = 2.0 * beta;

            for (int ax = 0; ax < 3; ++ax) {
                compute_overlap_1d_device<11>(
                    imax, jmax, sigma, wb_neg * ab[ax], wa_pos * ab[ax], M[ax][0]);
                const double vbo = bo[ax];
                for (int n = 1; n <= order; ++n) {
                    const int jlim = jmax - n;
                    for (int i = 0; i <= imax; ++i) {
                        for (int j = 0; j <= jlim; ++j) {
                            M[ax][n][i][j] = std::fma(vbo, M[ax][n - 1][i][j], M[ax][n - 1][i][j + 1]);
                        }
                    }
                }
            }

            for (int m = 0; m < nmom; ++m) {
                const GpuMultipoleTriple1e mt = kGpuMultipoleTriples1e[static_cast<std::size_t>(m)];
                const int k_arr[3] = {mt.kx, mt.ky, mt.kz};
                const double* wm = w_mom + m * cart_sz;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const int ia_arr[3] = {ca_c.lx, ca_c.ly, ca_c.lz};
                    for (int ib = 0; ib < nb; ++ib) {
                        const double w = pref * wm[ia * nb + ib];
                        if (w == 0.0) continue;
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const int ib_arr[3] = {cb_c.lx, cb_c.ly, cb_c.lz};

                        int s = 0;
                        for (int c1 = 0; c1 < 6; ++c1) {
                            for (int c2 = c1; c2 < 6; ++c2, ++s) {
                                int da[3] = {0, 0, 0};
                                int db[3] = {0, 0, 0};
                                if (c1 < 3) ++da[c1]; else ++db[c1 - 3];
                                if (c2 < 3) ++da[c2]; else ++db[c2 - 3];
                                const double fx = eval_multipole_1d_deriv_device(
                                    M[0], k_arr[0], ia_arr[0], ib_arr[0], da[0], db[0], two_a, two_b);
                                const double fy = eval_multipole_1d_deriv_device(
                                    M[1], k_arr[1], ia_arr[1], ib_arr[1], da[1], db[1], two_a, two_b);
                                const double fz = eval_multipole_1d_deriv_device(
                                    M[2], k_arr[2], ia_arr[2], ib_arr[2], da[2], db[2], two_a, two_b);
                                acc21[s] = std::fma(w, fx * fy * fz, acc21[s]);
                            }
                        }
                    }
                }
            }
        }
    }

    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            h_aa[uv] = acc21[gpu_tri_index(6, i, j)];
            h_bb[uv] = acc21[gpu_tri_index(6, 3 + i, 3 + j)];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            h_ab[3 * i + j] = acc21[gpu_tri_index(6, i, 3 + j)];
        }
    }
}

// ---------------------------------------------------------------------------
// Family B & C: `nuclear`-family and relativistic 4-comp `opVop`
// Hermite density projection helpers (`d1` & `d2`).
// ---------------------------------------------------------------------------
struct GpuNuclearDerivAxis1e {
    int X = 0;
    int jmax_e = 0;
    int stride_t = 1;
    int stride_i = 1;
    double two_aX = 0.0;
    double four_aX2 = 0.0;
    double de2_00_t0 = 0.0;  // cancellation-free `g_X^2 - 2*mu`
};

LIBAOINT_GPU_HOST_DEVICE inline GpuNuclearDerivAxis1e make_nuclear_deriv_axis_device(
    int lb,
    int X,
    int deriv_order,
    int stride_t,
    double alpha,
    double beta,
    double sigma,
    double xpa,
    double xpb) noexcept
{
    GpuNuclearDerivAxis1e p{};
    p.X = X;
    p.jmax_e = lb + (X == 1 ? deriv_order : 0);
    p.stride_t = stride_t;
    p.stride_i = (p.jmax_e + 1) * stride_t;
    const double alpha_X = (X == 0) ? alpha : beta;
    p.two_aX = 2.0 * alpha_X;
    p.four_aX2 = p.two_aX * p.two_aX;
    const double two_mu = 4.0 * alpha * beta * sigma;
    const double g_X = (X == 0) ? (2.0 * alpha * xpa) : (2.0 * beta * xpb);
    p.de2_00_t0 = g_X * g_X - two_mu;
    return p;
}

LIBAOINT_GPU_HOST_DEVICE inline double nuclear_e_deriv_at_device(
    const double* __restrict__ E_axis,
    const GpuNuclearDerivAxis1e& p,
    int d_ord,
    int ia,
    int ib,
    int t) noexcept
{
    const int deg0 = ia + ib;
    if (t < 0 || t > deg0 + d_ord) return 0.0;
    const int base = ia * p.stride_i + ib * p.stride_t;
    if (d_ord == 0) return E_axis[base + t];

    const int step = (p.X == 0) ? p.stride_i : p.stride_t;
    const int pwr = (p.X == 0) ? ia : ib;
    if (d_ord == 1) {
        double v1 = p.two_aX * E_axis[base + step + t];
        if (pwr > 0 && t <= deg0 - 1) {
            v1 -= static_cast<double>(pwr) * E_axis[base - step + t];
        }
        return v1;
    }

    if (ia == 0 && ib == 0 && t == 0) return p.de2_00_t0;
    double v2 = p.four_aX2 * E_axis[base + 2 * step + t];
    if (t <= deg0) {
        v2 -= (p.two_aX * static_cast<double>(2 * pwr + 1)) * E_axis[base + t];
    }
    if (pwr >= 2 && t <= deg0 - 2) {
        v2 += static_cast<double>(pwr * (pwr - 1)) * E_axis[base - 2 * step + t];
    }
    return v2;
}

LIBAOINT_GPU_HOST_DEVICE inline void accumulate_nuclear_hermite_phi_elem_device(
    int lb,
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    int dx_ord,
    int dy_ord,
    int dz_ord,
    double weight,
    const double* __restrict__ Ex,
    const GpuNuclearDerivAxis1e& px,
    const double* __restrict__ Ey,
    const GpuNuclearDerivAxis1e& py,
    const double* __restrict__ Ez,
    const GpuNuclearDerivAxis1e& pz,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double* __restrict__ phi_out) noexcept
{
    (void)lb;
    if (weight == 0.0) return;
    const int ix = ca_c.lx, jx = cb_c.lx;
    const int iy = ca_c.ly, jy = cb_c.ly;
    const int iz = ca_c.lz, jz = cb_c.lz;
    const int tmax = ix + jx + dx_ord;
    const int umax = iy + jy + dy_ord;
    const int vmax = iz + jz + dz_ord;

    double ex_v[12], ey_v[12], ez_v[12];
    for (int t = 0; t <= tmax; ++t) {
        ex_v[t] = nuclear_e_deriv_at_device(Ex, px, dx_ord, ix, jx, t);
    }
    for (int u = 0; u <= umax; ++u) {
        ey_v[u] = nuclear_e_deriv_at_device(Ey, py, dy_ord, iy, jy, u);
    }
    for (int v = 0; v <= vmax; ++v) {
        ez_v[v] = nuclear_e_deriv_at_device(Ez, pz, dz_ord, iz, jz, v);
    }

    for (int t = 0; t <= tmax; ++t) {
        const double wx = weight * ex_v[t];
        if (wx == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double wxy = wx * ey_v[u];
            if (wxy == 0.0) continue;
            const short* idx_z = H.index[t][u];
            for (int v = 0; v <= vmax; ++v) {
                gpu_atomic_add_f64(phi_out + idx_z[v], wxy * ez_v[v]);
            }
        }
    }
}

struct GpuOpVopDerivAxis1e {
    int X = 0;
    int jmax_e = 1;
    int stride_t = 1;
    int stride_i = 1;
    double two_a = 0.0;
    double two_b = 0.0;
    double two_aX = 0.0;
    double four_aX2 = 0.0;
    double f0_3_00[3]{};
    double df1_00[4][4]{};
    double df2_00[4][5]{};
};

LIBAOINT_GPU_HOST_DEVICE inline GpuOpVopDerivAxis1e make_opvop_deriv_axis_device(
    int lb,
    int X,
    int deriv_order,
    int stride_t,
    double alpha,
    double beta,
    double sigma,
    double xpa,
    double xpb) noexcept
{
    GpuOpVopDerivAxis1e p{};
    p.X = X;
    const int dB = (deriv_order > 0 && X == 1) ? deriv_order : 0;
    p.jmax_e = lb + 1 + dB;
    p.stride_t = stride_t;
    p.stride_i = (p.jmax_e + 1) * stride_t;
    p.two_a = 2.0 * alpha;
    p.two_b = 2.0 * beta;
    p.two_aX = (X == 0) ? p.two_a : p.two_b;
    p.four_aX2 = p.two_aX * p.two_aX;

    const double mu = 2.0 * alpha * beta * sigma;
    const double two_mu = 2.0 * mu;
    const double h_a = p.two_a * sigma;
    const double h_b = p.two_b * sigma;
    const double g_a = p.two_a * xpa;
    const double g_b = p.two_b * xpb;
    const double g_X = (X == 0) ? g_a : g_b;
    const double g2 = g_X * g_X;
    const double h_X = (X == 0) ? h_a : h_b;
    const double h_Y = (X == 0) ? h_b : h_a;

    p.f0_3_00[0] = two_mu - g2;
    p.f0_3_00[1] = g_a * (h_b - h_a);
    p.f0_3_00[2] = h_a * h_b;

    const int kX = (X == 0) ? 1 : 2;
    const int kY = (X == 0) ? 2 : 1;
    const double hX2 = h_X * h_X;
    p.df1_00[0][0] = g_X;
    p.df1_00[0][1] = h_X;
    p.df1_00[kX][0] = g2 - two_mu;
    p.df1_00[kX][1] = 2.0 * h_X * g_X;
    p.df1_00[kX][2] = hX2;
    p.df1_00[kY][0] = two_mu - g2;
    p.df1_00[kY][1] = g_X * (h_Y - h_X);
    p.df1_00[kY][2] = h_X * h_Y;
    p.df1_00[3][0] = g_X * (6.0 * mu - g2);
    p.df1_00[3][1] = (two_mu - g2) * (2.0 * h_X - h_Y);
    p.df1_00[3][2] = h_X * g_X * (2.0 * h_Y - h_X);
    p.df1_00[3][3] = hX2 * h_Y;

    const double hX3 = hX2 * h_X;
    p.df2_00[0][0] = g2 - two_mu;
    p.df2_00[0][1] = 2.0 * h_X * g_X;
    p.df2_00[0][2] = hX2;
    p.df2_00[kX][0] = g_X * (g2 - 6.0 * mu);
    p.df2_00[kX][1] = 3.0 * h_X * (g2 - two_mu);
    p.df2_00[kX][2] = 3.0 * hX2 * g_X;
    p.df2_00[kX][3] = hX3;
    for (int t = 0; t < 4; ++t) p.df2_00[kY][t] = p.df1_00[3][t];
    p.df2_00[3][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
    p.df2_00[3][1] = g_X * (6.0 * mu - g2) * (3.0 * h_X - h_Y);
    p.df2_00[3][2] = 3.0 * h_X * (h_X - h_Y) * (two_mu - g2);
    p.df2_00[3][3] = hX2 * g_X * (3.0 * h_Y - h_X);
    p.df2_00[3][4] = hX3 * h_Y;
    return p;
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_raw_f0_at_device(
    const double* __restrict__ E_axis,
    const GpuOpVopDerivAxis1e& p,
    int k,
    int ia,
    int ib,
    int t) noexcept
{
    auto e_at = [&](int i, int j, int tv) noexcept -> double {
        return (tv >= 0 && tv <= i + j)
                   ? E_axis[i * p.stride_i + j * p.stride_t + tv]
                   : 0.0;
    };
    auto f10_at = [&](int i, int j, int tv) noexcept -> double {
        double v = p.two_a * e_at(i + 1, j, tv);
        if (i > 0) v -= static_cast<double>(i) * e_at(i - 1, j, tv);
        return v;
    };

    if (k == 0) return e_at(ia, ib, t);
    if (k == 1) return f10_at(ia, ib, t);
    if (k == 2) {
        double v = p.two_b * e_at(ia, ib + 1, t);
        if (ib > 0) v -= static_cast<double>(ib) * e_at(ia, ib - 1, t);
        return v;
    }
    if (ia == 0 && ib == 0) {
        return (t >= 0 && t <= 2) ? p.f0_3_00[t] : 0.0;
    }
    double v = p.two_b * f10_at(ia, ib + 1, t);
    if (ib > 0 && t <= ia + ib) {
        v -= static_cast<double>(ib) * f10_at(ia, ib - 1, t);
    }
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_deriv_f_at_device(
    const double* __restrict__ E_axis,
    const GpuOpVopDerivAxis1e& p,
    int d_ord,
    int k,
    int ia,
    int ib,
    int t) noexcept
{
    const int dk = (k == 0) ? 0 : ((k == 3) ? 2 : 1);
    const int deg0 = ia + ib + dk;
    if (t < 0 || t > deg0 + d_ord) return 0.0;
    if (d_ord == 0) return opvop_raw_f0_at_device(E_axis, p, k, ia, ib, t);

    if (ia == 0 && ib == 0) {
        if (d_ord == 1) return (t <= 3) ? p.df1_00[k][t] : 0.0;
        return (t <= 4) ? p.df2_00[k][t] : 0.0;
    }

    const int pwr = (p.X == 0) ? ia : ib;
    const int di = (p.X == 0) ? 1 : 0;
    const int dj = (p.X == 1) ? 1 : 0;
    if (d_ord == 1) {
        double v1 = p.two_aX * opvop_raw_f0_at_device(E_axis, p, k, ia + di, ib + dj, t);
        if (pwr > 0 && t <= deg0 - 1) {
            v1 -= static_cast<double>(pwr) *
                  opvop_raw_f0_at_device(E_axis, p, k, ia - di, ib - dj, t);
        }
        return v1;
    }

    double v2 = p.four_aX2 *
                opvop_raw_f0_at_device(E_axis, p, k, ia + 2 * di, ib + 2 * dj, t);
    if (t <= deg0) {
        v2 -= (p.two_aX * static_cast<double>(2 * pwr + 1)) *
              opvop_raw_f0_at_device(E_axis, p, k, ia, ib, t);
    }
    if (pwr >= 2 && t <= deg0 - 2) {
        v2 += static_cast<double>(pwr * (pwr - 1)) *
              opvop_raw_f0_at_device(E_axis, p, k, ia - 2 * di, ib - 2 * dj, t);
    }
    return v2;
}

LIBAOINT_GPU_HOST_DEVICE inline void accumulate_opvop_hermite_phi_elem_device(
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    int dx_ord,
    int dy_ord,
    int dz_ord,
    const double (&w4)[4],
    const double* __restrict__ Ex,
    const GpuOpVopDerivAxis1e& px,
    const double* __restrict__ Ey,
    const GpuOpVopDerivAxis1e& py,
    const double* __restrict__ Ez,
    const GpuOpVopDerivAxis1e& pz,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double* __restrict__ phi_out) noexcept
{
    if (w4[0] == 0.0 && w4[1] == 0.0 && w4[2] == 0.0 && w4[3] == 0.0) return;

    const int ix = ca_c.lx, jx = cb_c.lx;
    const int iy = ca_c.ly, jy = cb_c.ly;
    const int iz = ca_c.lz, jz = cb_c.lz;
    const int tx0 = ix + jx + dx_ord;
    const int ty0 = iy + jy + dy_ord;
    const int tz0 = iz + jz + dz_ord;

    double ax_t[4][12]{};
    double ay_u[4][12]{};
    double az_v[4][12]{};
    for (int k = 0; k < 4; ++k) {
        for (int t = 0; t <= tx0 + 2; ++t) {
            ax_t[k][t] = opvop_deriv_f_at_device(Ex, px, dx_ord, k, ix, jx, t);
        }
        for (int u = 0; u <= ty0 + 2; ++u) {
            ay_u[k][u] = opvop_deriv_f_at_device(Ey, py, dy_ord, k, iy, jy, u);
        }
        for (int v = 0; v <= tz0 + 2; ++v) {
            az_v[k][v] = opvop_deriv_f_at_device(Ez, pz, dz_ord, k, iz, jz, v);
        }
    }

    for (int t = 0; t <= tx0 + 2; ++t) {
        const int u_lim = (t <= tx0) ? (ty0 + 2) : ((t == tx0 + 1) ? (ty0 + 1) : ty0);
        for (int u = 0; u <= u_lim; ++u) {
            const int rem = (tx0 + ty0 + tz0 + 2) - t - u;
            const int v_lim = (rem < tz0 + 2) ? rem : (tz0 + 2);
            const short* idx_z = H.index[t][u];
            for (int v = 0; v <= v_lim; ++v) {
                const double c0 =
                    ax_t[3][t] * ay_u[0][u] * az_v[0][v] +
                    ax_t[0][t] * ay_u[3][u] * az_v[0][v] +
                    ax_t[0][t] * ay_u[0][u] * az_v[3][v];
                const double c1 =
                    ax_t[0][t] * (ay_u[1][u] * az_v[2][v] - ay_u[2][u] * az_v[1][v]);
                const double c2 =
                    (ax_t[2][t] * az_v[1][v] - ax_t[1][t] * az_v[2][v]) * ay_u[0][u];
                const double c3 =
                    (ax_t[1][t] * ay_u[2][u] - ax_t[2][t] * ay_u[1][u]) * az_v[0][v];
                const double val =
                    w4[0] * c0 + w4[1] * c1 + w4[2] * c2 + w4[3] * c3;
                if (val != 0.0) {
                    gpu_atomic_add_f64(phi_out + idx_z[v], val);
                }
            }
        }
    }
}

// Serial host/device `d1` contraction for `nuclear` / `opVop` on canonical pair `(sh_i >= sh_j)`.
LIBAOINT_GPU_HOST_DEVICE inline void contract_nuclear_opvop_deriv1_pair_serial_device(
    int sh_i,
    int sh_j,
    bool is_opvop,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const GpuCharge1e* __restrict__ charges,
    const int* __restrict__ charge_atoms,
    std::size_t ncharges,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ d_grad) noexcept
{
    if (ncharges == 0) return;
    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int ncomp = is_opvop ? 4 : 1;
    const std::size_t mat_stride = nbf * nbf;

    double w_cart[4 * 225];
    double w_tmp0[441];
    double w_tmp1[441];
    for (int m = 0; m < ncomp; ++m) {
        load_1e_pair_weight_component_device(
            sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
            /*antisym_offdiag=*/(is_opvop && m > 0),
            d_D + static_cast<std::size_t>(m) * mat_stride,
            nbf, w_tmp0);
        const double* wc = transform_1e_weight_transpose_serial_device(
            la, lb,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            prescale, *tables.fused_xform, w_tmp0, w_tmp1);
        double* dst = w_cart + m * cart_sz;
        for (int k = 0; k < cart_sz; ++k) dst[k] = wc[k];
    }

    const int X = (la <= lb) ? 0 : 1;
    const int L_0 = la + lb + (is_opvop ? 2 : 0);
    const int L_ext = L_0 + 1;
    const int nherm_0 = gpu_num_hermite(L_0);
    const int nherm_ext = gpu_num_hermite(L_ext);
    const int stride_t = L_ext + 1;
    const auto& H = *tables.hermite12;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    double E_raw[3][588];
    double Phi0[286];
    double PhiX[3][364];
    double R_sum[364];
    double r_a[364], r_b[364];

    double gX_tot[3] = {0.0, 0.0, 0.0};
    double gY_tot[3] = {0.0, 0.0, 0.0};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double zeta = alpha + beta;
            const double inv_z = 1.0 / zeta;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double sigma = 0.5 * inv_z;
            const double pref = (4.0 * kGpuPi * sigma) * scale;
            const double wa_pos = alpha * inv_z;
            const double wb_pos = beta * inv_z;
            const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? 1 : 0);
            const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? 1 : 0);

            for (int ax = 0; ax < 3; ++ax) {
                compute_e_coeffs_1d_device(
                    imax_e, jmax_e, stride_t, sigma,
                    -wb_pos * ab[ax], wa_pos * ab[ax], E_raw[ax]);
            }

            for (int h = 0; h < nherm_0; ++h) Phi0[h] = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                for (int h = 0; h < nherm_ext; ++h) PhiX[ax][h] = 0.0;
            }

            if (!is_opvop) {
                const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const double w = pref * w_cart[ia * nb + ib];
                        if (w == 0.0) continue;
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 1, 0, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 1, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 1, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                    }
                }
            } else {
                const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                    lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const int elem = ia * nb + ib;
                        const double w4[4] = {
                            pref * w_cart[0 * cart_sz + elem],
                            pref * w_cart[1 * cart_sz + elem],
                            pref * w_cart[2 * cart_sz + elem],
                            pref * w_cart[3 * cart_sz + elem],
                        };
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 1, 0, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 1, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 1, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                    }
                }
            }

            for (int h = 0; h < nherm_ext; ++h) R_sum[h] = 0.0;
            double gC_sum[3] = {0.0, 0.0, 0.0};

            for (std::size_t c = 0; c < ncharges; ++c) {
                const GpuCharge1e ch = charges[c];
                const double* R = eval_coulomb_1e_charge_r_device(
                    L_ext, zeta, wa_pos, wb_pos,
                    sa.center, sb.center, ch.center,
                    ch.mq, ch.zeta, ch.is_gauss != 0u,
                    rsh, tables, r_a, r_b);
                for (int h = 0; h < nherm_ext; ++h) R_sum[h] += R[h];

                double gC[3] = {0.0, 0.0, 0.0};
                for (int h = 0; h < nherm_0; ++h) {
                    const double phi = Phi0[h];
                    gC[0] -= phi * R[H.shift1[0][h]];
                    gC[1] -= phi * R[H.shift1[1][h]];
                    gC[2] -= phi * R[H.shift1[2][h]];
                }
                gC_sum[0] += gC[0];
                gC_sum[1] += gC[1];
                gC_sum[2] += gC[2];

                const int ac = charge_atoms[c];
                if (ac >= 0) {
                    for (int ax = 0; ax < 3; ++ax) {
                        gpu_atomic_add_f64(d_grad + 3 * ac + ax, gC[ax]);
                    }
                }
            }

            for (int ax = 0; ax < 3; ++ax) {
                double gx = 0.0;
                for (int h = 0; h < nherm_ext; ++h) {
                    gx = std::fma(PhiX[ax][h], R_sum[h], gx);
                }
                gX_tot[ax] += gx;
                gY_tot[ax] += -(gx + gC_sum[ax]);
            }
        }
    }

    const int atom_x = (X == 0) ? sa.atom : sb.atom;
    const int atom_y = (X == 0) ? sb.atom : sa.atom;
    scatter_1e_grad_pair_atomic_device(atom_x, atom_y, gX_tot, gY_tot, d_grad);
}

// Serial host/device `d2` contraction for `nuclear` / `opVop` on canonical pair `(sh_i >= sh_j)`.
LIBAOINT_GPU_HOST_DEVICE inline void contract_nuclear_opvop_deriv2_pair_serial_device(
    int sh_i,
    int sh_j,
    bool is_opvop,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const GpuCharge1e* __restrict__ charges,
    const int* __restrict__ charge_atoms,
    std::size_t ncharges,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ d_hess) noexcept
{
    if (ncharges == 0) return;
    const GpuOneBodyShell sa = shells[sh_i];
    const GpuOneBodyShell sb = shells[sh_j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int ncomp = is_opvop ? 4 : 1;
    const std::size_t mat_stride = nbf * nbf;

    double w_cart[4 * 100 + 225];  // max(4*100 for opVop l<=3, 225 for nuclear l<=4)
    double w_tmp0[225];
    double w_tmp1[225];
    for (int m = 0; m < ncomp; ++m) {
        load_1e_pair_weight_component_device(
            sh_i, sh_j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
            /*antisym_offdiag=*/(is_opvop && m > 0),
            d_D + static_cast<std::size_t>(m) * mat_stride,
            nbf, w_tmp0);
        const double* wc = transform_1e_weight_transpose_serial_device(
            la, lb,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            prescale, *tables.fused_xform, w_tmp0, w_tmp1);
        double* dst = w_cart + m * cart_sz;
        for (int k = 0; k < cart_sz; ++k) dst[k] = wc[k];
    }

    const int X = (la <= lb) ? 0 : 1;
    const int L_0 = la + lb + (is_opvop ? 2 : 0);
    const int L_1 = L_0 + 1;
    const int L_ext = L_0 + 2;
    const int nherm_0 = gpu_num_hermite(L_0);
    const int nherm_1 = gpu_num_hermite(L_1);
    const int nherm_ext = gpu_num_hermite(L_ext);
    const int stride_t = L_ext + 1;
    const auto& H = *tables.hermite12;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

    const bool check_opvop_cusp =
        is_opvop && la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr;
    bool coin_same_shell = (sh_i == sh_j);
    if (check_opvop_cusp && !coin_same_shell && sa.nprims == sb.nprims) {
        coin_same_shell = true;
        for (int p = 0; p < sa.nprims; ++p) {
            if (pa_list[p].alpha != pb_list[p].alpha ||
                pa_list[p].coeff != pb_list[p].coeff) {
                coin_same_shell = false;
                break;
            }
        }
    }

    double E_raw[3][588];
    double Phi0[165];
    double PhiX[3][220];
    double PhiXX[6][286];
    double R_sum[286];
    double r_a[286], r_b[286];

    double hXX_tot[6]{};
    double hXY_tot[9]{};
    double hYY_tot[6]{};

    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double zeta = alpha + beta;
            const double inv_z = 1.0 / zeta;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double sigma = 0.5 * inv_z;
            const double pref = (4.0 * kGpuPi * sigma) * scale;
            const double wa_pos = alpha * inv_z;
            const double wb_pos = beta * inv_z;
            const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? 2 : 0);
            const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? 2 : 0);

            for (int ax = 0; ax < 3; ++ax) {
                compute_e_coeffs_1d_device(
                    imax_e, jmax_e, stride_t, sigma,
                    -wb_pos * ab[ax], wa_pos * ab[ax], E_raw[ax]);
            }

            for (int h = 0; h < nherm_0; ++h) Phi0[h] = 0.0;
            for (int ax = 0; ax < 3; ++ax) {
                for (int h = 0; h < nherm_1; ++h) PhiX[ax][h] = 0.0;
            }
            for (int uv = 0; uv < 6; ++uv) {
                for (int h = 0; h < nherm_ext; ++h) PhiXX[uv][h] = 0.0;
            }

            if (!is_opvop) {
                const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const double w = pref * w_cart[ia * nb + ib];
                        if (w == 0.0) continue;
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 1, 0, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 1, 0, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 1, w,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                        for (int uv = 0; uv < 6; ++uv) {
                            accumulate_nuclear_hermite_phi_elem_device(
                                lb, ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiXX[uv]);
                        }
                    }
                }
            } else {
                const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                    lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const int elem = ia * nb + ib;
                        const double w4[4] = {
                            pref * w_cart[0 * cart_sz + elem],
                            pref * w_cart[1 * cart_sz + elem],
                            pref * w_cart[2 * cart_sz + elem],
                            pref * w_cart[3 * cart_sz + elem],
                        };
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, Phi0);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 1, 0, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[0]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 1, 0, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[1]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 1, w4,
                            E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiX[2]);
                        for (int uv = 0; uv < 6; ++uv) {
                            accumulate_opvop_hermite_phi_elem_device(
                                ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w4,
                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, H, PhiXX[uv]);
                        }
                    }
                }
            }

            for (int h = 0; h < nherm_ext; ++h) R_sum[h] = 0.0;
            double hXC_sum[9]{};
            double hYC_sum[9]{};
            double hXX_pair[6]{};

            const double alpha_X = (X == 0) ? alpha : beta;
            const double alpha_Y = (X == 0) ? beta : alpha;
            const double mu = alpha * beta * inv_z;
            const double c_xc_diag =
                coin_same_shell ? 0.0 : (4.0 / 3.0) * pref * mu * (alpha_Y - alpha_X);
            const double c_xx_diag =
                (8.0 / 3.0) * pref * mu * alpha_X * (alpha_X + 5.0 * alpha_Y) * inv_z;
            const double c_tau =
                ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * pref * alpha * beta;

            const int atom_x = (X == 0) ? sa.atom : sb.atom;
            const int atom_y = (X == 0) ? sb.atom : sa.atom;

            for (std::size_t c = 0; c < ncharges; ++c) {
                const GpuCharge1e ch = charges[c];
                const bool is_cusp_charge =
                    check_opvop_cusp && (ch.is_gauss == 0u) &&
                    ch.center[0] == sa.center[0] &&
                    ch.center[1] == sa.center[1] &&
                    ch.center[2] == sa.center[2];

                double hCC[6]{};
                double hXC[9]{};
                double hYC[9]{};

                if (is_cusp_charge) {
                    const double z_eff = rsh.full_scale * (-ch.mq);
                    const double xc_d = z_eff * c_xc_diag;
                    const double tau = z_eff * c_tau;
                    const double xx_d = w_cart[0] * (z_eff * c_xx_diag);
                    hXX_pair[0] += xx_d;
                    hXX_pair[3] += xx_d;
                    hXX_pair[5] += xx_d;

                    hXC[0] = w_cart[0] * xc_d;
                    hXC[4] = w_cart[0] * xc_d;
                    hXC[8] = w_cart[0] * xc_d;
                    hXC[1] = w_cart[3] * tau;
                    hXC[3] = -w_cart[3] * tau;
                    hXC[5] = w_cart[1] * tau;
                    hXC[7] = -w_cart[1] * tau;
                    hXC[6] = w_cart[2] * tau;
                    hXC[2] = -w_cart[2] * tau;
                } else {
                    const double* R = eval_coulomb_1e_charge_r_device(
                        L_ext, zeta, wa_pos, wb_pos,
                        sa.center, sb.center, ch.center,
                        ch.mq, ch.zeta, ch.is_gauss != 0u,
                        rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm_ext; ++h) R_sum[h] += R[h];

                    for (int h = 0; h < nherm_0; ++h) {
                        const double phi = Phi0[h];
                        for (int uv = 0; uv < 6; ++uv) {
                            hCC[uv] = std::fma(phi, R[H.shift2[uv][h]], hCC[uv]);
                        }
                    }
                    for (int h = 0; h < nherm_1; ++h) {
                        const double r0 = R[H.shift1[0][h]];
                        const double r1 = R[H.shift1[1][h]];
                        const double r2 = R[H.shift1[2][h]];
                        for (int i = 0; i < 3; ++i) {
                            const double px = PhiX[i][h];
                            hXC[3 * i + 0] -= px * r0;
                            hXC[3 * i + 1] -= px * r1;
                            hXC[3 * i + 2] -= px * r2;
                        }
                    }
                }

                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const int lo = (i < j) ? i : j;
                        const int hi = (i < j) ? j : i;
                        hYC[3 * i + j] = -hXC[3 * i + j] - hCC[gpu_tri_index(3, lo, hi)];
                        hXC_sum[3 * i + j] += hXC[3 * i + j];
                        hYC_sum[3 * i + j] += hYC[3 * i + j];
                    }
                }

                const int ac = charge_atoms[c];
                if (ac >= 0) {
                    scatter_1e_hess_same_center_atomic_device(ac, ncoords, hCC, d_hess);
                    scatter_1e_hess_cross_center_atomic_device(atom_x, ac, ncoords, hXC, d_hess);
                    scatter_1e_hess_cross_center_atomic_device(atom_y, ac, ncoords, hYC, d_hess);
                }
            }

            for (int uv = 0; uv < 6; ++uv) {
                double s = hXX_pair[uv];
                for (int h = 0; h < nherm_ext; ++h) {
                    s = std::fma(PhiXX[uv][h], R_sum[h], s);
                }
                hXX_pair[uv] = s;
                hXX_tot[uv] += s;
            }

            double hXY_pair[9];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const int lo = (i < j) ? i : j;
                    const int hi = (i < j) ? j : i;
                    hXY_pair[3 * i + j] =
                        -hXX_pair[gpu_tri_index(3, lo, hi)] - hXC_sum[3 * i + j];
                    hXY_tot[3 * i + j] += hXY_pair[3 * i + j];
                }
            }

            int uv = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j, ++uv) {
                    hYY_tot[uv] += -hXY_pair[3 * j + i] - hYC_sum[3 * i + j];
                }
            }
        }
    }

    const int atom_x = (X == 0) ? sa.atom : sb.atom;
    const int atom_y = (X == 0) ? sb.atom : sa.atom;
    scatter_1e_hess_same_center_atomic_device(atom_x, ncoords, hXX_tot, d_hess);
    scatter_1e_hess_same_center_atomic_device(atom_y, ncoords, hYY_tot, d_hess);
    scatter_1e_hess_cross_center_atomic_device(atom_x, atom_y, ncoords, hXY_tot, d_hess);
}

}  // namespace libaoint::gpu::detail
