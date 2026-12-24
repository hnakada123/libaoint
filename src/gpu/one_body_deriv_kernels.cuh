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
// Family A-1: shared 1D overlap & kinetic derivative axis builder (`d1` / `d2`)
// ---------------------------------------------------------------------------
template <int DerivOrder>
LIBAOINT_GPU_HOST_DEVICE inline void build_ovlp_kin_1d_axis_deriv_device(
    int la,
    int lb,
    int X,
    bool is_kinetic,
    double alpha,
    double beta,
    double inv_z,
    double ab_ax,
    double (&S0_ax)[7][7],
    double (&S1_ax)[7][7],
    double (*S2_ax)[7],
    double (&D0_ax)[7][7],
    double (&D1_ax)[7][7],
    double (*D2_ax)[7]) noexcept
{
    static_assert(DerivOrder == 1 || DerivOrder == 2, "DerivOrder must be 1 or 2");
    constexpr int kSovDim = (DerivOrder == 1) ? 9 : 10;
    constexpr int kDrawDim = (DerivOrder == 1) ? 8 : 9;

    const int kin_extra = is_kinetic ? 1 : 0;
    const int imax = la + (X == 0 ? DerivOrder : 0);
    const int jmax = lb + (X == 1 ? DerivOrder : 0);
    const int imax_s = imax + kin_extra;
    const int jmax_s = jmax + kin_extra;

    const double sigma = 0.5 * inv_z;
    const double mu = alpha * beta * inv_z;
    const double two_a = 2.0 * alpha;
    const double two_b = 2.0 * beta;
    const double four_ab = two_a * two_b;
    const double two_aX = (X == 0) ? two_a : two_b;
    const double four_aX2 = two_aX * two_aX;
    const double xpa = (-beta * inv_z) * ab_ax;
    const double xpb = (alpha * inv_z) * ab_ax;
    const double g = (X == 0) ? (two_a * xpa) : (two_b * xpb);
    const double g2 = g * g;

    double s_ov[kSovDim][kSovDim];
    compute_overlap_1d_device<kSovDim>(imax_s, jmax_s, sigma, xpa, xpb, s_ov);

    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            S0_ax[i][j] = s_ov[i][j];
            if (X == 0) {
                double v1 = two_aX * s_ov[i + 1][j];
                if (i > 0) v1 -= static_cast<double>(i) * s_ov[i - 1][j];
                S1_ax[i][j] = v1;
                if constexpr (DerivOrder == 2) {
                    double v2 = four_aX2 * s_ov[i + 2][j] -
                                two_aX * static_cast<double>(2 * i + 1) * s_ov[i][j];
                    if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * s_ov[i - 2][j];
                    S2_ax[i][j] = v2;
                }
            } else {
                double v1 = two_aX * s_ov[i][j + 1];
                if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                S1_ax[i][j] = v1;
                if constexpr (DerivOrder == 2) {
                    double v2 = four_aX2 * s_ov[i][j + 2] -
                                two_aX * static_cast<double>(2 * j + 1) * s_ov[i][j];
                    if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * s_ov[i][j - 2];
                    S2_ax[i][j] = v2;
                }
            }
        }
    }
    if constexpr (DerivOrder == 2) {
        S2_ax[0][0] = g2 - 2.0 * mu;
    }

    if (is_kinetic) {
        double d_raw[kDrawDim][kDrawDim];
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
                D0_ax[i][j] = d_raw[i][j];
                if (X == 0) {
                    double v1 = two_aX * d_raw[i + 1][j];
                    if (i > 0) v1 -= static_cast<double>(i) * d_raw[i - 1][j];
                    D1_ax[i][j] = v1;
                    if constexpr (DerivOrder == 2) {
                        double v2 = four_aX2 * d_raw[i + 2][j] -
                                    two_aX * static_cast<double>(2 * i + 1) * d_raw[i][j];
                        if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * d_raw[i - 2][j];
                        D2_ax[i][j] = v2;
                    }
                } else {
                    double v1 = two_aX * d_raw[i][j + 1];
                    if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                    D1_ax[i][j] = v1;
                    if constexpr (DerivOrder == 2) {
                        double v2 = four_aX2 * d_raw[i][j + 2] -
                                    two_aX * static_cast<double>(2 * j + 1) * d_raw[i][j];
                        if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * d_raw[i][j - 2];
                        D2_ax[i][j] = v2;
                    }
                }
            }
        }
        D0_ax[0][0] = 2.0 * mu - g2;
        D1_ax[0][0] = g * (6.0 * mu - g2);
        if constexpr (DerivOrder == 2) {
            D2_ax[0][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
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
    const double* w_cart = transform_2axis_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int X = (la <= lb) ? 0 : 1;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if (!is_kinetic && la == 0 && lb == 0 && ab2 == 0.0) return;

    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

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

            for (int ax = 0; ax < 3; ++ax) {
                build_ovlp_kin_1d_axis_deriv_device<1>(
                    la, lb, X, is_kinetic, alpha, beta, inv_z, ab[ax],
                    S0[ax], S1[ax], nullptr, D0[ax], D1[ax], nullptr);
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
    const double* w_cart = transform_2axis_weight_transpose_serial_device(
        la, lb,
        static_cast<GpuAxisMode>(sa.axis_mode),
        static_cast<GpuAxisMode>(sb.axis_mode),
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int X = (la <= lb) ? 0 : 1;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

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

            for (int ax = 0; ax < 3; ++ax) {
                build_ovlp_kin_1d_axis_deriv_device<2>(
                    la, lb, X, is_kinetic, alpha, beta, inv_z, ab[ax],
                    S0[ax], S1[ax], S2[ax], D0[ax], D1[ax], D2[ax]);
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
        const double* w_cart = transform_2axis_weight_transpose_serial_device(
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

template <bool Atomic>
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_hermite_phi_elem_device(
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
    if (weight == 0.0) return;
    const int ix = ca_c.lx, jx = cb_c.lx;
    const int iy = ca_c.ly, jy = cb_c.ly;
    const int iz = ca_c.lz, jz = cb_c.lz;
    const int tmax = ix + jx + dx_ord;
    const int umax = iy + jy + dy_ord;
    const int vmax = iz + jz + dz_ord;

    double ex_v[13], ey_v[13], ez_v[13];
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
                if constexpr (Atomic) {
                    gpu_atomic_add_f64(phi_out + idx_z[v], wxy * ez_v[v]);
                } else {
                    const int h = idx_z[v];
                    phi_out[h] = std::fma(wxy, ez_v[v], phi_out[h]);
                }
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

    double ex_v[13], ey_v[13], ez_v[13];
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

// Exact distributional Poisson cusp terms for `d2` coincident `(s|s)` `opVop`
// with a bare point charge at `sa.center == sb.center`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_opvop_d2_cusp_prim_terms_device(
    int X,
    bool coin_same_shell,
    double alpha,
    double beta,
    double inv_z,
    double pref,
    double& c_xc_diag,
    double& c_xx_diag,
    double& c_tau) noexcept
{
    const double alpha_X = (X == 0) ? alpha : beta;
    const double alpha_Y = (X == 0) ? beta : alpha;
    const double mu = alpha * beta * inv_z;
    c_xc_diag = coin_same_shell ? 0.0 : (4.0 / 3.0) * pref * mu * (alpha_Y - alpha_X);
    c_xx_diag = (8.0 / 3.0) * pref * mu * alpha_X * (alpha_X + 5.0 * alpha_Y) * inv_z;
    c_tau = ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * pref * alpha * beta;
}

#if defined(__CUDACC__) || defined(__CUDA__)
__device__ inline void store_1e_deriv1_pair_ao_block_device(
    int sh_i,
    int sh_j,
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    double scale,
    bool antisym_offdiag,
    std::size_t nbf,
    const double* __restrict__ s_ao,
    double* __restrict__ d_plane) noexcept
{
    const int dim_a = sa.dim_out;
    const int dim_b = sb.dim_out;
    const int total_out = dim_a * dim_b;
    const auto row0 = static_cast<std::size_t>(sa.bf_offset);
    const auto col0 = static_cast<std::size_t>(sb.bf_offset);
    const double mirror_sign = antisym_offdiag ? -1.0 : 1.0;

    for (int idx = static_cast<int>(threadIdx.x);
         idx < total_out;
         idx += kOneBodyBlockThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        const double val = scale * s_ao[idx];
        const std::size_t r = row0 + static_cast<std::size_t>(a);
        const std::size_t c = col0 + static_cast<std::size_t>(b);
        d_plane[r * nbf + c] = val;
        if (sh_i != sh_j) {
            d_plane[c * nbf + r] = mirror_sign * val;
        }
    }
}
#endif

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
