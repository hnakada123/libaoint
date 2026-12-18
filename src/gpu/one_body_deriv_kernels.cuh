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

// ===========================================================================
// 1-electron `d1` & `d2` shell-pair block evaluators (`compute1e_block*`)
// Differentiates bra center `A` and ket center `B` as independent 3D parameters
// (plus every charge `c` in `0 .. ncharges - 1` for `nuclear`-family / `opVop`),
// matching `Evaluator::compute1` (`compact_only == false`) and
// `Evaluator::compute1_compact` (`compact_only == true`) across single & dual
// basis sets.
// ===========================================================================

LIBAOINT_GPU_HOST_DEVICE inline std::size_t map_1e_nuclear_d2_deriv_idx_device(
    std::size_t ncharges,
    std::size_t P,
    std::size_t Q,
    bool compact_only) noexcept
{
    if (!compact_only) {
        const std::size_t ncoord = 6u + 3u * ncharges;
        return P * ncoord - (P * (P - 1u)) / 2u + (Q - P);
    }
    if (Q < 6u) {
        return static_cast<std::size_t>(
            gpu_tri_index(6, static_cast<int>(P), static_cast<int>(Q)));
    }
    const std::size_t cq = (Q - 6u) / 3u;
    const std::size_t jj = (Q - 6u) % 3u;
    if (P < 6u) {
        return 21u + 24u * cq + 3u * P + jj;
    }
    const std::size_t ii = (P - 6u) % 3u;
    return 21u + 24u * cq + 18u +
           static_cast<std::size_t>(
               gpu_tri_index(3, static_cast<int>(ii), static_cast<int>(jj)));
}

LIBAOINT_GPU_HOST_DEVICE inline const double* transform_1e_pair_cart_to_ao_serial_device(
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1,
    double& out_remaining_scale) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const auto ma = static_cast<GpuAxisMode>(sa.axis_mode);
    const auto mb = static_cast<GpuAxisMode>(sb.axis_mode);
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
    int cur_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_serial_device(lb, mb, na, 1, scale, ftab, cur, nxt);
        cur_b = sb.dim_out;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_serial_device(
            la, ma, 1, cur_b, scaled ? 1.0 : scale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    out_remaining_scale = scaled ? 1.0 : scale;
    return cur;
}

LIBAOINT_GPU_HOST_DEVICE inline void store_1e_block_ao_subblock_serial_device(
    int row_off,
    int col_off,
    int dim_a,
    int dim_b,
    double scale,
    std::size_t nbf_sub_ket,
    const double* __restrict__ ao,
    double* __restrict__ d_plane) noexcept
{
    const auto r0 = static_cast<std::size_t>(row_off);
    const auto c0 = static_cast<std::size_t>(col_off);
    for (int a = 0; a < dim_a; ++a) {
        double* dst_row = d_plane + (r0 + static_cast<std::size_t>(a)) * nbf_sub_ket + c0;
        const double* src_row = ao + a * dim_b;
        for (int b = 0; b < dim_b; ++b) {
            dst_row[b] = scale * src_row[b];
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline double eval_nuclear_elem_shifted_r_device(
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    int dx_ord,
    int dy_ord,
    int dz_ord,
    int r_shift_mode,
    int r_shift_idx,
    const double* __restrict__ Ex,
    const GpuNuclearDerivAxis1e& px,
    const double* __restrict__ Ey,
    const GpuNuclearDerivAxis1e& py,
    const double* __restrict__ Ez,
    const GpuNuclearDerivAxis1e& pz,
    const double* __restrict__ R_vec,
    const ::libaoint::detail::GpuHermiteTables12& H) noexcept
{
    const int ix = ca_c.lx, jx = cb_c.lx;
    const int iy = ca_c.ly, jy = cb_c.ly;
    const int iz = ca_c.lz, jz = cb_c.lz;
    const int tmax = ix + jx + dx_ord;
    const int umax = iy + jy + dy_ord;
    const int vmax = iz + jz + dz_ord;

    double ex_v[12], ey_v[12], ez_v[12];
    for (int t = 0; t <= tmax; ++t) ex_v[t] = nuclear_e_deriv_at_device(Ex, px, dx_ord, ix, jx, t);
    for (int u = 0; u <= umax; ++u) ey_v[u] = nuclear_e_deriv_at_device(Ey, py, dy_ord, iy, jy, u);
    for (int v = 0; v <= vmax; ++v) ez_v[v] = nuclear_e_deriv_at_device(Ez, pz, dz_ord, iz, jz, v);

    double sum_x = 0.0;
    for (int t = 0; t <= tmax; ++t) {
        double sum_y = 0.0;
        for (int u = 0; u <= umax; ++u) {
            const short* idx_z = H.index[t][u];
            double sum_z = 0.0;
            if (r_shift_mode == 0) {
                for (int v = 0; v <= vmax; ++v) {
                    sum_z = std::fma(ez_v[v], R_vec[idx_z[v]], sum_z);
                }
            } else if (r_shift_mode == 1) {
                for (int v = 0; v <= vmax; ++v) {
                    sum_z = std::fma(-ez_v[v], R_vec[H.shift1[r_shift_idx][idx_z[v]]], sum_z);
                }
            } else {
                for (int v = 0; v <= vmax; ++v) {
                    sum_z = std::fma(ez_v[v], R_vec[H.shift2[r_shift_idx][idx_z[v]]], sum_z);
                }
            }
            sum_y = std::fma(ey_v[u], sum_z, sum_y);
        }
        sum_x = std::fma(ex_v[t], sum_y, sum_x);
    }
    return sum_x;
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_opvop_elem4_shifted_r_device(
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    int dx_ord,
    int dy_ord,
    int dz_ord,
    int r_shift_mode,
    int r_shift_idx,
    double weight,
    const double* __restrict__ Ex,
    const GpuOpVopDerivAxis1e& px,
    const double* __restrict__ Ey,
    const GpuOpVopDerivAxis1e& py,
    const double* __restrict__ Ez,
    const GpuOpVopDerivAxis1e& pz,
    const double* __restrict__ R_vec,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double (&out4)[4]) noexcept
{
    out4[0] = 0.0;
    out4[1] = 0.0;
    out4[2] = 0.0;
    out4[3] = 0.0;
    if (weight == 0.0) return;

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

    double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
    for (int t = 0; t <= tx0 + 2; ++t) {
        const int u_lim = (t <= tx0) ? (ty0 + 2) : ((t == tx0 + 1) ? (ty0 + 1) : ty0);
        for (int u = 0; u <= u_lim; ++u) {
            const int rem = (tx0 + ty0 + tz0 + 2) - t - u;
            const int v_lim = (rem < tz0 + 2) ? rem : (tz0 + 2);
            const short* idx_z = H.index[t][u];
            for (int v = 0; v <= v_lim; ++v) {
                const int h = idx_z[v];
                double rv = 0.0;
                if (r_shift_mode == 0) {
                    rv = R_vec[h];
                } else if (r_shift_mode == 1) {
                    rv = -R_vec[H.shift1[r_shift_idx][h]];
                } else {
                    rv = R_vec[H.shift2[r_shift_idx][h]];
                }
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
                o0 = std::fma(c0, rv, o0);
                o1 = std::fma(c1, rv, o1);
                o2 = std::fma(c2, rv, o2);
                o3 = std::fma(c3, rv, o3);
            }
        }
    }

    out4[0] = weight * o0;
    out4[1] = weight * o1;
    out4[2] = weight * o2;
    out4[3] = weight * o3;
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_1e_block_ovlp_kin_pair_serial_device(
    int deriv_order,
    bool is_kinetic,
    const OneBodyPairTask& task,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out) noexcept
{
    const GpuOneBodyShell sa = bra_shells[task.i];
    const GpuOneBodyShell sb = ket_shells[task.j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int X = (la <= lb) ? 0 : 1;
    const int kin_extra = is_kinetic ? 1 : 0;
    const int imax = la + (X == 0 ? deriv_order : 0);
    const int jmax = lb + (X == 1 ? deriv_order : 0);
    const int imax_s = imax + kin_extra;
    const int jmax_s = jmax + kin_extra;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if (deriv_order == 1 && !is_kinetic && la == 0 && lb == 0 && ab2 == 0.0) return;

    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

    const int nprimary = (deriv_order == 1) ? 3 : 6;
    double cart_acc[6][588];
    for (int b = 0; b < nprimary; ++b) {
        for (int k = 0; k < cart_sz; ++k) cart_acc[b][k] = 0.0;
    }

    double s_ov[10][10];
    double d_raw[9][9];
    double S0[3][7][7];
    double S1[3][7][7];
    double S2[3][7][7];
    double D0[3][7][7];
    double D1[3][7][7];
    double D2[3][7][7];

    const double sign_a = (X == 0) ? 1.0 : -1.0;

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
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
                            if (deriv_order == 2) {
                                double v2 = four_aX2 * s_ov[i + 2][j] -
                                            two_aX * static_cast<double>(2 * i + 1) * s_ov[i][j];
                                if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * s_ov[i - 2][j];
                                S2[ax][i][j] = v2;
                            }
                        } else {
                            double v1 = two_aX * s_ov[i][j + 1];
                            if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                            S1[ax][i][j] = v1;
                            if (deriv_order == 2) {
                                double v2 = four_aX2 * s_ov[i][j + 2] -
                                            two_aX * static_cast<double>(2 * j + 1) * s_ov[i][j];
                                if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * s_ov[i][j - 2];
                                S2[ax][i][j] = v2;
                            }
                        }
                    }
                }
                if (deriv_order == 2) {
                    S2[ax][0][0] = g2 - 2.0 * mu;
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
                                if (deriv_order == 2) {
                                    double v2 = four_aX2 * d_raw[i + 2][j] -
                                                two_aX * static_cast<double>(2 * i + 1) * d_raw[i][j];
                                    if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * d_raw[i - 2][j];
                                    D2[ax][i][j] = v2;
                                }
                            } else {
                                double v1 = two_aX * d_raw[i][j + 1];
                                if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                                D1[ax][i][j] = v1;
                                if (deriv_order == 2) {
                                    double v2 = four_aX2 * d_raw[i][j + 2] -
                                                two_aX * static_cast<double>(2 * j + 1) * d_raw[i][j];
                                    if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * d_raw[i][j - 2];
                                    D2[ax][i][j] = v2;
                                }
                            }
                        }
                    }
                    D0[ax][0][0] = 2.0 * mu - g2;
                    D1[ax][0][0] = g * (6.0 * mu - g2);
                    if (deriv_order == 2) {
                        D2[ax][0][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
                    }
                }
            }

            if (deriv_order == 1) {
                const double sp = sign_a * pref;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const int ix = ca_c.lx, iy = ca_c.ly, iz = ca_c.lz;
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const int jx = cb_c.lx, jy = cb_c.ly, jz = cb_c.lz;
                        const double sx0 = S0[0][ix][jx], sy0 = S0[1][iy][jy], sz0 = S0[2][iz][jz];
                        const double sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                        const int elem = ia * nb + ib;
                        if (!is_kinetic) {
                            cart_acc[0][elem] = std::fma(sp, sx1 * sy0 * sz0, cart_acc[0][elem]);
                            cart_acc[1][elem] = std::fma(sp, sx0 * sy1 * sz0, cart_acc[1][elem]);
                            cart_acc[2][elem] = std::fma(sp, sx0 * sy0 * sz1, cart_acc[2][elem]);
                        } else {
                            const double dx0 = D0[0][ix][jx], dy0 = D0[1][iy][jy], dz0 = D0[2][iz][jz];
                            const double dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                            cart_acc[0][elem] = std::fma(sp, dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0), cart_acc[0][elem]);
                            cart_acc[1][elem] = std::fma(sp, dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0), cart_acc[1][elem]);
                            cart_acc[2][elem] = std::fma(sp, dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0), cart_acc[2][elem]);
                        }
                    }
                }
            } else {
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const int ix = ca_c.lx, iy = ca_c.ly, iz = ca_c.lz;
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const int jx = cb_c.lx, jy = cb_c.ly, jz = cb_c.lz;
                        const double sx0 = S0[0][ix][jx], sy0 = S0[1][iy][jy], sz0 = S0[2][iz][jz];
                        const double sx1 = S1[0][ix][jx], sy1 = S1[1][iy][jy], sz1 = S1[2][iz][jz];
                        const double sx2 = S2[0][ix][jx], sy2 = S2[1][iy][jy], sz2 = S2[2][iz][jz];
                        const int elem = ia * nb + ib;
                        if (!is_kinetic) {
                            cart_acc[0][elem] = std::fma(pref, sx2 * sy0 * sz0, cart_acc[0][elem]);
                            cart_acc[1][elem] = std::fma(pref, sx1 * sy1 * sz0, cart_acc[1][elem]);
                            cart_acc[2][elem] = std::fma(pref, sx1 * sy0 * sz1, cart_acc[2][elem]);
                            cart_acc[3][elem] = std::fma(pref, sx0 * sy2 * sz0, cart_acc[3][elem]);
                            cart_acc[4][elem] = std::fma(pref, sx0 * sy1 * sz1, cart_acc[4][elem]);
                            cart_acc[5][elem] = std::fma(pref, sx0 * sy0 * sz2, cart_acc[5][elem]);
                        } else {
                            const double dx0 = D0[0][ix][jx], dy0 = D0[1][iy][jy], dz0 = D0[2][iz][jz];
                            const double dx1 = D1[0][ix][jx], dy1 = D1[1][iy][jy], dz1 = D1[2][iz][jz];
                            const double dx2 = D2[0][ix][jx], dy2 = D2[1][iy][jy], dz2 = D2[2][iz][jz];
                            cart_acc[0][elem] = std::fma(pref, dx2 * sy0 * sz0 + sx2 * (dy0 * sz0 + sy0 * dz0), cart_acc[0][elem]);
                            cart_acc[1][elem] = std::fma(pref, dx1 * sy1 * sz0 + sx1 * dy1 * sz0 + sx1 * sy1 * dz0, cart_acc[1][elem]);
                            cart_acc[2][elem] = std::fma(pref, dx1 * sy0 * sz1 + sx1 * dy0 * sz1 + sx1 * sy0 * dz1, cart_acc[2][elem]);
                            cart_acc[3][elem] = std::fma(pref, dy2 * sx0 * sz0 + sy2 * (dx0 * sz0 + sx0 * dz0), cart_acc[3][elem]);
                            cart_acc[4][elem] = std::fma(pref, dx0 * sy1 * sz1 + sx0 * dy1 * sz1 + sx0 * sy1 * dz1, cart_acc[4][elem]);
                            cart_acc[5][elem] = std::fma(pref, dz2 * sx0 * sy0 + sz2 * (dx0 * sy0 + sx0 * dy0), cart_acc[5][elem]);
                        }
                    }
                }
            }
        }
    }

    double xbuf0[588];
    double xbuf1[588];
    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            for (int k = 0; k < cart_sz; ++k) xbuf0[k] = cart_acc[ax][k];
            double rem = 1.0;
            const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
            store_1e_block_ao_subblock_serial_device(
                task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                rem, nbf_sub_ket, ao,
                d_out + static_cast<std::size_t>(ax) * chunk_plane_elems);
            store_1e_block_ao_subblock_serial_device(
                task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                -rem, nbf_sub_ket, ao,
                d_out + static_cast<std::size_t>(3 + ax) * chunk_plane_elems);
        }
    } else {
        int uv = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j, ++uv) {
                for (int k = 0; k < cart_sz; ++k) xbuf0[k] = cart_acc[uv][k];
                double rem = 1.0;
                const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                    sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                const auto p_aa = static_cast<std::size_t>(gpu_tri_index(6, i, j));
                const auto p_bb = static_cast<std::size_t>(gpu_tri_index(6, 3 + i, 3 + j));
                const auto p_ab = static_cast<std::size_t>(gpu_tri_index(6, i, 3 + j));
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    rem, nbf_sub_ket, ao, d_out + p_aa * chunk_plane_elems);
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    rem, nbf_sub_ket, ao, d_out + p_bb * chunk_plane_elems);
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    -rem, nbf_sub_ket, ao, d_out + p_ab * chunk_plane_elems);
                if (i != j) {
                    const auto p_ba = static_cast<std::size_t>(gpu_tri_index(6, j, 3 + i));
                    store_1e_block_ao_subblock_serial_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        -rem, nbf_sub_ket, ao, d_out + p_ba * chunk_plane_elems);
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void decode_1e_d2_21_orders_device(
    int d_idx,
    int (&da)[3],
    int (&db)[3]) noexcept
{
    da[0] = 0; da[1] = 0; da[2] = 0;
    db[0] = 0; db[1] = 0; db[2] = 0;
    int t = 0;
    for (int P = 0; P < 6; ++P) {
        for (int Q = P; Q < 6; ++Q, ++t) {
            if (t == d_idx) {
                if (P < 3) ++da[P]; else ++db[P - 3];
                if (Q < 3) ++da[Q]; else ++db[Q - 3];
                return;
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_1e_block_multipole_pair_serial_device(
    int deriv_order,
    int order,
    bool is_spherical,
    const double origin[3],
    const OneBodyPairTask& task,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out) noexcept
{
    const GpuOneBodyShell sa = bra_shells[task.i];
    const GpuOneBodyShell sb = ket_shells[task.j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;
    const int nderiv = (deriv_order == 1) ? 6 : 21;
    const int imax = la + deriv_order;
    const int jmax = lb + deriv_order + order;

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
    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;
    const auto* sphe_csr = tables.sphe_multipole_csr;

    // Max per-pass elements: `11 * 441 = 2646` (`d1`: 1 pass of 6, `d2`: 2 passes of <=11)
    double cart_pass[2646];
    double xbuf0[441];
    double xbuf1[441];
    double M[3][5][7][11];

    const int d_step = (deriv_order == 1) ? 6 : 11;
    for (int op = 0; op < ncomp; ++op) {
        const int p0 =
            is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op)] : op;
        const int p1 =
            is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op + 1)] : (op + 1);

        for (int d0 = 0; d0 < nderiv; d0 += d_step) {
            const int d_cnt = (d0 + d_step <= nderiv) ? d_step : (nderiv - d0);
            for (int idx = 0; idx < d_cnt * cart_sz; ++idx) cart_pass[idx] = 0.0;

            for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                const double alpha = pa_list[ipa].alpha;
                const double ca = pa_list[ipa].coeff;
                for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                    const double beta = pb_list[ipb].alpha;
                    const double cacb = ca * pb_list[ipb].coeff;
                    const double inv_z = 1.0 / (alpha + beta);
                    const double exp_ab =
                        (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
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
                                    M[ax][n][i][j] =
                                        std::fma(vbo, M[ax][n - 1][i][j], M[ax][n - 1][i][j + 1]);
                                }
                            }
                        }
                    }

                    for (int p = p0; p < p1; ++p) {
                        const int mom_idx =
                            is_spherical ? sphe_csr->moment[static_cast<std::size_t>(p)] : p;
                        const double w_pref =
                            pref * (is_spherical ? sphe_csr->coef[static_cast<std::size_t>(p)] : 1.0);
                        const GpuMultipoleTriple1e mt =
                            kGpuMultipoleTriples1e[static_cast<std::size_t>(mom_idx)];

                        for (int ia = 0; ia < na; ++ia) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                            for (int ib = 0; ib < nb; ++ib) {
                                const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                                const int elem = ia * nb + ib;

                                if (deriv_order == 1) {
                                    const double mx0 = M[0][mt.kx][ca_c.lx][cb_c.lx];
                                    const double my0 = M[1][mt.ky][ca_c.ly][cb_c.ly];
                                    const double mz0 = M[2][mt.kz][ca_c.lz][cb_c.lz];
                                    const double mAx = eval_multipole_1d_deriv_device(M[0], mt.kx, ca_c.lx, cb_c.lx, 1, 0, two_a, two_b);
                                    const double mAy = eval_multipole_1d_deriv_device(M[1], mt.ky, ca_c.ly, cb_c.ly, 1, 0, two_a, two_b);
                                    const double mAz = eval_multipole_1d_deriv_device(M[2], mt.kz, ca_c.lz, cb_c.lz, 1, 0, two_a, two_b);
                                    const double mBx = eval_multipole_1d_deriv_device(M[0], mt.kx, ca_c.lx, cb_c.lx, 0, 1, two_a, two_b);
                                    const double mBy = eval_multipole_1d_deriv_device(M[1], mt.ky, ca_c.ly, cb_c.ly, 0, 1, two_a, two_b);
                                    const double mBz = eval_multipole_1d_deriv_device(M[2], mt.kz, ca_c.lz, cb_c.lz, 0, 1, two_a, two_b);
                                    cart_pass[0 * cart_sz + elem] = std::fma(w_pref, mAx * my0 * mz0, cart_pass[0 * cart_sz + elem]);
                                    cart_pass[1 * cart_sz + elem] = std::fma(w_pref, mx0 * mAy * mz0, cart_pass[1 * cart_sz + elem]);
                                    cart_pass[2 * cart_sz + elem] = std::fma(w_pref, mx0 * my0 * mAz, cart_pass[2 * cart_sz + elem]);
                                    cart_pass[3 * cart_sz + elem] = std::fma(w_pref, mBx * my0 * mz0, cart_pass[3 * cart_sz + elem]);
                                    cart_pass[4 * cart_sz + elem] = std::fma(w_pref, mx0 * mBy * mz0, cart_pass[4 * cart_sz + elem]);
                                    cart_pass[5 * cart_sz + elem] = std::fma(w_pref, mx0 * my0 * mBz, cart_pass[5 * cart_sz + elem]);
                                } else {
                                    for (int dl = 0; dl < d_cnt; ++dl) {
                                        int da[3], db[3];
                                        decode_1e_d2_21_orders_device(d0 + dl, da, db);
                                        const double vx = eval_multipole_1d_deriv_device(
                                            M[0], mt.kx, ca_c.lx, cb_c.lx, da[0], db[0], two_a, two_b);
                                        const double vy = eval_multipole_1d_deriv_device(
                                            M[1], mt.ky, ca_c.ly, cb_c.ly, da[1], db[1], two_a, two_b);
                                        const double vz = eval_multipole_1d_deriv_device(
                                            M[2], mt.kz, ca_c.lz, cb_c.lz, da[2], db[2], two_a, two_b);
                                        double& dst_e = cart_pass[dl * cart_sz + elem];
                                        dst_e = std::fma(w_pref, vx * vy * vz, dst_e);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int dl = 0; dl < d_cnt; ++dl) {
                const double* src_d = cart_pass + dl * cart_sz;
                for (int k = 0; k < cart_sz; ++k) xbuf0[k] = src_d[k];
                double rem = 1.0;
                const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                    sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                const std::size_t plane_idx =
                    static_cast<std::size_t>(d0 + dl) * static_cast<std::size_t>(ncomp) +
                    static_cast<std::size_t>(op);
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    rem, nbf_sub_ket, ao,
                    d_out + plane_idx * chunk_plane_elems);
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_1e_block_nuclear_opvop_pair_serial_device(
    int deriv_order,
    bool is_opvop,
    bool compact_only,
    const OneBodyPairTask& task,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ all_charges,
    std::size_t ncharges,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out) noexcept
{
    if (ncharges == 0) return;
    const GpuOneBodyShell sa = bra_shells[task.i];
    const GpuOneBodyShell sb = ket_shells[task.j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int dim_a = sa.dim_out;
    const int dim_b = sb.dim_out;
    const int ncomp = is_opvop ? 4 : 1;
    const int X = (la <= lb) ? 0 : 1;
    const int Y = 1 - X;

    const int L_0 = la + lb + (is_opvop ? 2 : 0);
    const int L_ext = L_0 + deriv_order;
    const int nherm_ext = gpu_num_hermite(L_ext);
    const int stride_t = L_ext + 1;
    const auto& H = *tables.hermite12;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

    const bool check_opvop_cusp =
        (deriv_order == 2) && is_opvop && la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr;
    bool coin_same_shell = false;
    if (check_opvop_cusp && sa.nprims == sb.nprims) {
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
    double R_sum[364];
    double r_a[364], r_b[364];
    double acc_buf[2700];
    double xbuf0[441];
    double xbuf1[441];

    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    const int n_shell_sets = (deriv_order == 1) ? 3 : 6;
    for (int idx = 0; idx < n_shell_sets * ncomp * cart_sz; ++idx) acc_buf[idx] = 0.0;

    // Pass 1: evaluate primary center `X` (`d1`: 3 sets, `d2`: 6 `XX` sets) from `R_sum`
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
            const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? deriv_order : 0);
            const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? deriv_order : 0);

            for (int ax = 0; ax < 3; ++ax) {
                compute_e_coeffs_1d_device(
                    imax_e, jmax_e, stride_t, sigma,
                    -wb_pos * ab[ax], wa_pos * ab[ax], E_raw[ax]);
            }

            for (int h = 0; h < nherm_ext; ++h) R_sum[h] = 0.0;
            double z_cusp_tot = 0.0;
            bool any_non_cusp = false;
            for (std::size_t c = 0; c < ncharges; ++c) {
                const GpuCharge1e ch = all_charges[c];
                if (ch.mq == 0.0) continue;
                const bool is_cusp =
                    check_opvop_cusp && (ch.is_gauss == 0u) &&
                    ch.center[0] == sa.center[0] &&
                    ch.center[1] == sa.center[1] &&
                    ch.center[2] == sa.center[2];
                if (is_cusp) {
                    z_cusp_tot += rsh.full_scale * (-ch.mq);
                } else {
                    const double* R = eval_coulomb_1e_charge_r_device(
                        L_ext, zeta, wa_pos, wb_pos,
                        sa.center, sb.center, ch.center,
                        ch.mq, ch.zeta, ch.is_gauss != 0u,
                        rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm_ext; ++h) R_sum[h] += R[h];
                    any_non_cusp = true;
                }
            }

            if (check_opvop_cusp && z_cusp_tot != 0.0) {
                const double alpha_X = (X == 0) ? alpha : beta;
                const double alpha_Y = (X == 0) ? beta : alpha;
                const double mu = alpha * beta * inv_z;
                const double xx_d =
                    z_cusp_tot * (8.0 / 3.0) * pref * mu * alpha_X *
                    (alpha_X + 5.0 * alpha_Y) * inv_z;
                acc_buf[(0 * 4 + 0) * cart_sz] += xx_d;
                acc_buf[(3 * 4 + 0) * cart_sz] += xx_d;
                acc_buf[(5 * 4 + 0) * cart_sz] += xx_d;
            }
            if (!any_non_cusp) continue;

            if (!is_opvop) {
                const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const int elem = ia * nb + ib;
                        if (deriv_order == 1) {
                            for (int ax = 0; ax < 3; ++ax) {
                                const double v = eval_nuclear_elem_shifted_r_device(
                                    ca_c, cb_c, ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                                    0, 0, E_raw[0], px, E_raw[1], py, E_raw[2], pz, R_sum, H);
                                acc_buf[ax * cart_sz + elem] =
                                    std::fma(pref, v, acc_buf[ax * cart_sz + elem]);
                            }
                        } else {
                            for (int uv = 0; uv < 6; ++uv) {
                                const double v = eval_nuclear_elem_shifted_r_device(
                                    ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                    0, 0, E_raw[0], px, E_raw[1], py, E_raw[2], pz, R_sum, H);
                                acc_buf[uv * cart_sz + elem] =
                                    std::fma(pref, v, acc_buf[uv * cart_sz + elem]);
                            }
                        }
                    }
                }
            } else {
                const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                    lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const int elem = ia * nb + ib;
                        double v4[4];
                        if (deriv_order == 1) {
                            for (int ax = 0; ax < 3; ++ax) {
                                eval_opvop_elem4_shifted_r_device(
                                    ca_c, cb_c, ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                                    0, 0, pref, E_raw[0], px, E_raw[1], py, E_raw[2], pz, R_sum, H, v4);
                                for (int m = 0; m < 4; ++m) {
                                    acc_buf[(ax * 4 + m) * cart_sz + elem] += v4[m];
                                }
                            }
                        } else {
                            for (int uv = 0; uv < 6; ++uv) {
                                eval_opvop_elem4_shifted_r_device(
                                    ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                    0, 0, pref, E_raw[0], px, E_raw[1], py, E_raw[2], pz, R_sum, H, v4);
                                for (int m = 0; m < 4; ++m) {
                                    acc_buf[(uv * 4 + m) * cart_sz + elem] += v4[m];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    auto d2_plane = [&](std::size_t P, std::size_t Q, int m) noexcept -> double* {
        const std::size_t idx =
            map_1e_nuclear_d2_deriv_idx_device(ncharges, P, Q, compact_only) *
                static_cast<std::size_t>(ncomp) +
            static_cast<std::size_t>(m);
        return d_out + idx * chunk_plane_elems;
    };
    auto d2_ab_plane = [&](int ix, int jy, int m) noexcept -> double* {
        return (X == 0)
            ? d2_plane(static_cast<std::size_t>(ix), static_cast<std::size_t>(3 + jy), m)
            : d2_plane(static_cast<std::size_t>(jy), static_cast<std::size_t>(3 + ix), m);
    };

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            for (int m = 0; m < ncomp; ++m) {
                const double* src = acc_buf + (ax * ncomp + m) * cart_sz;
                for (int k = 0; k < cart_sz; ++k) xbuf0[k] = src[k];
                double rem = 1.0;
                const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                    sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                const auto pX = static_cast<std::size_t>((3 * X + ax) * ncomp + m);
                const auto pY = static_cast<std::size_t>((3 * Y + ax) * ncomp + m);
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, dim_a, dim_b,
                    rem, nbf_sub_ket, ao, d_out + pX * chunk_plane_elems);
                store_1e_block_ao_subblock_serial_device(
                    task.row_off, task.col_off, dim_a, dim_b,
                    -rem, nbf_sub_ket, ao, d_out + pY * chunk_plane_elems);
            }
        }
    } else {
        int uv = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j, ++uv) {
                for (int m = 0; m < ncomp; ++m) {
                    const double* src = acc_buf + (uv * ncomp + m) * cart_sz;
                    for (int k = 0; k < cart_sz; ++k) xbuf0[k] = src[k];
                    double rem = 1.0;
                    const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                        sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                    store_1e_block_ao_subblock_serial_device(
                        task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, ao,
                        d2_plane(static_cast<std::size_t>(3 * X + i),
                                 static_cast<std::size_t>(3 * X + j), m));
                    store_1e_block_ao_subblock_serial_device(
                        task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, ao,
                        d2_plane(static_cast<std::size_t>(3 * Y + i),
                                 static_cast<std::size_t>(3 * Y + j), m));
                    store_1e_block_ao_subblock_serial_device(
                        task.row_off, task.col_off, dim_a, dim_b, -rem, nbf_sub_ket, ao,
                        d2_ab_plane(i, j, m));
                    if (i != j) {
                        store_1e_block_ao_subblock_serial_device(
                            task.row_off, task.col_off, dim_a, dim_b, -rem, nbf_sub_ket, ao,
                            d2_ab_plane(j, i, m));
                    }
                }
            }
        }
    }

    // Pass 2: per-charge `dC` (`d1`) or `CC + XC` -> `YC, AB, YY` (`d2`)
    for (std::size_t c = 0; c < ncharges; ++c) {
        const GpuCharge1e ch = all_charges[c];
        if (ch.mq == 0.0) continue;

        if (deriv_order == 1) {
            for (int idx = 0; idx < 3 * ncomp * cart_sz; ++idx) acc_buf[idx] = 0.0;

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
                    const int imax_e = la + (is_opvop ? 1 : 0);
                    const int jmax_e = lb + (is_opvop ? 1 : 0);
                    for (int ax = 0; ax < 3; ++ax) {
                        compute_e_coeffs_1d_device(
                            imax_e, jmax_e, stride_t, sigma,
                            -wb_pos * ab[ax], wa_pos * ab[ax], E_raw[ax]);
                    }
                    const double* R = eval_coulomb_1e_charge_r_device(
                        L_ext, zeta, wa_pos, wb_pos,
                        sa.center, sb.center, ch.center,
                        ch.mq, ch.zeta, ch.is_gauss != 0u,
                        rsh, tables, r_a, r_b);

                    if (!is_opvop) {
                        const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int ia = 0; ia < na; ++ia) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                            for (int ib = 0; ib < nb; ++ib) {
                                const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                                const int elem = ia * nb + ib;
                                for (int ax = 0; ax < 3; ++ax) {
                                    const double v = eval_nuclear_elem_shifted_r_device(
                                        ca_c, cb_c, 0, 0, 0, 1, ax,
                                        E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H);
                                    acc_buf[ax * cart_sz + elem] =
                                        std::fma(pref, v, acc_buf[ax * cart_sz + elem]);
                                }
                            }
                        }
                    } else {
                        const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                            lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int ia = 0; ia < na; ++ia) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                            for (int ib = 0; ib < nb; ++ib) {
                                const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                                const int elem = ia * nb + ib;
                                double v4[4];
                                for (int ax = 0; ax < 3; ++ax) {
                                    eval_opvop_elem4_shifted_r_device(
                                        ca_c, cb_c, 0, 0, 0, 1, ax, pref,
                                        E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H, v4);
                                    for (int m = 0; m < 4; ++m) {
                                        acc_buf[(ax * 4 + m) * cart_sz + elem] += v4[m];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            for (int ax = 0; ax < 3; ++ax) {
                for (int m = 0; m < ncomp; ++m) {
                    const double* src = acc_buf + (ax * ncomp + m) * cart_sz;
                    for (int k = 0; k < cart_sz; ++k) xbuf0[k] = src[k];
                    double rem = 1.0;
                    const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                        sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                    const std::size_t pC =
                        (6u + 3u * c + static_cast<std::size_t>(ax)) *
                            static_cast<std::size_t>(ncomp) +
                        static_cast<std::size_t>(m);
                    const std::size_t pY =
                        static_cast<std::size_t>((3 * Y + ax) * ncomp + m);
                    double* dst_C = d_out + pC * chunk_plane_elems;
                    double* dst_Y = d_out + pY * chunk_plane_elems;
                    for (int a = 0; a < dim_a; ++a) {
                        const std::size_t roff =
                            (static_cast<std::size_t>(task.row_off) + static_cast<std::size_t>(a)) *
                                nbf_sub_ket +
                            static_cast<std::size_t>(task.col_off);
                        for (int b = 0; b < dim_b; ++b) {
                            const double val = rem * ao[a * dim_b + b];
                            dst_C[roff + static_cast<std::size_t>(b)] = val;
                            dst_Y[roff + static_cast<std::size_t>(b)] -= val;
                        }
                    }
                }
            }
            continue;
        }

        // `deriv_order == 2`
        const bool is_cusp =
            check_opvop_cusp && (ch.is_gauss == 0u) &&
            ch.center[0] == sa.center[0] &&
            ch.center[1] == sa.center[1] &&
            ch.center[2] == sa.center[2];
        if (is_cusp) {
            const double z_eff = rsh.full_scale * (-ch.mq);
            double xc_d_sum = 0.0;
            double tau_sum = 0.0;
            for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                const double alpha = pa_list[ipa].alpha;
                const double ca = pa_list[ipa].coeff;
                for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                    const double beta = pb_list[ipb].alpha;
                    const double cacb = ca * pb_list[ipb].coeff;
                    if (cacb == 0.0) continue;
                    const double zeta = alpha + beta;
                    const double inv_z = 1.0 / zeta;
                    const double pref = (2.0 * kGpuPi * inv_z) * cacb;
                    const double alpha_X = (X == 0) ? alpha : beta;
                    const double alpha_Y = (X == 0) ? beta : alpha;
                    const double mu = alpha * beta * inv_z;
                    if (!coin_same_shell) {
                        xc_d_sum += (4.0 / 3.0) * pref * mu * (alpha_Y - alpha_X);
                    }
                    tau_sum += ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * pref * alpha * beta;
                }
            }
            xc_d_sum *= prescale * z_eff;
            tau_sum *= prescale * z_eff;
            const std::size_t eoff =
                static_cast<std::size_t>(task.row_off) * nbf_sub_ket +
                static_cast<std::size_t>(task.col_off);
            const std::size_t c_base = 6u + 3u * c;
            d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 0u, 0)[eoff] = xc_d_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 1u, 0)[eoff] = xc_d_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 2u, 0)[eoff] = xc_d_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 1u, 3)[eoff] = tau_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 0u, 3)[eoff] = -tau_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 2u, 1)[eoff] = tau_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 1u, 1)[eoff] = -tau_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 0u, 2)[eoff] = tau_sum;
            d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 2u, 2)[eoff] = -tau_sum;
        } else {
            const int blk_stride = ncomp * cart_sz;
            const int max_blks = 2700 / blk_stride;
            for (int blk0 = 0; blk0 < 15; blk0 += max_blks) {
                const int blk_cnt = (blk0 + max_blks <= 15) ? max_blks : (15 - blk0);
                for (int idx = 0; idx < blk_cnt * blk_stride; ++idx) acc_buf[idx] = 0.0;
                const bool need_dx1 = (blk0 + blk_cnt > 6);
                const int d_ord_max = need_dx1 ? 1 : 0;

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
                        const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? d_ord_max : 0);
                        const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? d_ord_max : 0);
                        for (int ax = 0; ax < 3; ++ax) {
                            compute_e_coeffs_1d_device(
                                imax_e, jmax_e, stride_t, sigma,
                                -wb_pos * ab[ax], wa_pos * ab[ax], E_raw[ax]);
                        }
                        const double* R = eval_coulomb_1e_charge_r_device(
                            L_ext, zeta, wa_pos, wb_pos,
                            sa.center, sb.center, ch.center,
                            ch.mq, ch.zeta, ch.is_gauss != 0u,
                            rsh, tables, r_a, r_b);

                        if (!is_opvop) {
                            const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                            const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                            const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                            for (int ia = 0; ia < na; ++ia) {
                                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                                for (int ib = 0; ib < nb; ++ib) {
                                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                                    const int elem = ia * nb + ib;
                                    for (int bl = 0; bl < blk_cnt; ++bl) {
                                        const int b_id = blk0 + bl;
                                        double v = 0.0;
                                        if (b_id < 6) {
                                            v = eval_nuclear_elem_shifted_r_device(
                                                ca_c, cb_c, 0, 0, 0, 2, b_id,
                                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            v = eval_nuclear_elem_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d,
                                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H);
                                        }
                                        acc_buf[bl * cart_sz + elem] =
                                            std::fma(pref, v, acc_buf[bl * cart_sz + elem]);
                                    }
                                }
                            }
                        } else {
                            const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                            const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                            const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                                lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                            for (int ia = 0; ia < na; ++ia) {
                                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                                for (int ib = 0; ib < nb; ++ib) {
                                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                                    const int elem = ia * nb + ib;
                                    double v4[4];
                                    for (int bl = 0; bl < blk_cnt; ++bl) {
                                        const int b_id = blk0 + bl;
                                        if (b_id < 6) {
                                            eval_opvop_elem4_shifted_r_device(
                                                ca_c, cb_c, 0, 0, 0, 2, b_id, pref,
                                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H, v4);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            eval_opvop_elem4_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d, pref,
                                                E_raw[0], px, E_raw[1], py, E_raw[2], pz, R, H, v4);
                                        }
                                        for (int m = 0; m < 4; ++m) {
                                            acc_buf[(bl * 4 + m) * cart_sz + elem] += v4[m];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                const std::size_t c_base = 6u + 3u * c;
                for (int bl = 0; bl < blk_cnt; ++bl) {
                    const int b_id = blk0 + bl;
                    std::size_t P = 0, Q = 0;
                    if (b_id < 6) {
                        int uv_k = 0;
                        for (int ii = 0; ii < 3; ++ii) {
                            for (int jj = ii; jj < 3; ++jj, ++uv_k) {
                                if (uv_k == b_id) {
                                    P = c_base + static_cast<std::size_t>(ii);
                                    Q = c_base + static_cast<std::size_t>(jj);
                                }
                            }
                        }
                    } else {
                        const int ij = b_id - 6;
                        P = static_cast<std::size_t>(3 * X + ij / 3);
                        Q = c_base + static_cast<std::size_t>(ij % 3);
                    }
                    for (int m = 0; m < ncomp; ++m) {
                        const double* src = acc_buf + (bl * ncomp + m) * cart_sz;
                        for (int k = 0; k < cart_sz; ++k) xbuf0[k] = src[k];
                        double rem = 1.0;
                        const double* ao = transform_1e_pair_cart_to_ao_serial_device(
                            sa, sb, prescale, *tables.fused_xform, xbuf0, xbuf1, rem);
                        store_1e_block_ao_subblock_serial_device(
                            task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, ao,
                            d2_plane(P, Q, m));
                    }
                }
            }
        }

        // Linear AO-plane translational combination for `YC`, `AB`, `YY`
        const std::size_t c_base = 6u + 3u * c;
        for (int m = 0; m < ncomp; ++m) {
            for (int a = 0; a < dim_a; ++a) {
                const std::size_t roff =
                    (static_cast<std::size_t>(task.row_off) + static_cast<std::size_t>(a)) *
                        nbf_sub_ket +
                    static_cast<std::size_t>(task.col_off);
                for (int b = 0; b < dim_b; ++b) {
                    const std::size_t eoff = roff + static_cast<std::size_t>(b);
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            const double xc_ij =
                                d2_plane(static_cast<std::size_t>(3 * X + i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            const double cc_ij =
                                d2_plane(c_base + static_cast<std::size_t>(lo),
                                         c_base + static_cast<std::size_t>(hi), m)[eoff];
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     c_base + static_cast<std::size_t>(j), m)[eoff] =
                                -xc_ij - cc_ij;
                            d2_ab_plane(i, j, m)[eoff] -= xc_ij;
                        }
                    }
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j) {
                            const double xc_ij =
                                d2_plane(static_cast<std::size_t>(3 * X + i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            const double xc_ji =
                                d2_plane(static_cast<std::size_t>(3 * X + j),
                                         c_base + static_cast<std::size_t>(i), m)[eoff];
                            const double cc_ij =
                                d2_plane(c_base + static_cast<std::size_t>(i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     static_cast<std::size_t>(3 * Y + j), m)[eoff] +=
                                (xc_ij + xc_ji) + cc_ij;
                        }
                    }
                }
            }
        }
    }
}

void compute_one_body_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    bool compact_only,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

}  // namespace libaoint::gpu::detail
