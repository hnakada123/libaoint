// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical evaluators and tile transformation / scatter helpers
// for 1-electron integral matrix assembly (`BraKet::x_x`, `deriv_order == 0`):
//   - Family A-1: `overlap` and `kinetic` (`l <= 6`)
//   - Family A-2: `emultipole1..3` and `sphemultipole` (`l <= 6`, Racah order <= 4)
//   - Family B:   `nuclear`, `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear`
//                 (`l <= 6`, point & finite Gaussian nuclear charges)
//   - Family C:   relativistic 4-component `opVop` (`p.Vp` and `p x Vp`, `l <= 5`).

#pragma once

#include "libaoint/evaluator.h"

#include "device_tables.cuh"
#include "fock_types.cuh"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kGpuMaxMultipoleOrder = 4;
inline constexpr int kOneBodyBlockThreads = 128;
inline constexpr int kFastMultipoleBufDoubles = 2240;  // 35 * 64 (17.5 KB)
inline constexpr int kFastOpVopCartLimit = 225;        // up to (g|g)=225, (h|f)=210

struct GpuMultipoleTriple1e {
    std::uint8_t kx;
    std::uint8_t ky;
    std::uint8_t kz;
};

inline constexpr std::array<GpuMultipoleTriple1e, 35> kGpuMultipoleTriples1e = []() constexpr {
    std::array<GpuMultipoleTriple1e, 35> arr{};
    int m = 0;
    for (int n = 0; n <= kGpuMaxMultipoleOrder; ++n) {
        for (int kx = n; kx >= 0; --kx) {
            for (int ky = n - kx; ky >= 0; --ky) {
                arr[static_cast<std::size_t>(m++)] = {
                    static_cast<std::uint8_t>(kx),
                    static_cast<std::uint8_t>(ky),
                    static_cast<std::uint8_t>(n - kx - ky),
                };
            }
        }
    }
    return arr;
}();

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_num_multipoles(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

// ---------------------------------------------------------------------------
// 1D Obara-Saika overlap & Hermite E^{ij}_t recurrences (`LIBAOINT_GPU_HOST_DEVICE`)
// ---------------------------------------------------------------------------
template <int ColStride>
LIBAOINT_GPU_HOST_DEVICE inline void compute_overlap_1d_device(
    int imax,
    int jmax,
    double sigma,
    double xpa,
    double xpb,
    double (* __restrict__ s)[ColStride]) noexcept
{
    s[0][0] = 1.0;
    for (int i = 0; i < imax; ++i) {
        double val = xpa * s[i][0];
        if (i > 0) val = std::fma(sigma * static_cast<double>(i), s[i - 1][0], val);
        s[i + 1][0] = val;
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            double val = xpb * s[i][j];
            if (i > 0) val = std::fma(sigma * static_cast<double>(i), s[i - 1][j], val);
            if (j > 0) val = std::fma(sigma * static_cast<double>(j), s[i][j - 1], val);
            s[i][j + 1] = val;
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void compute_e_coeffs_1d_device(
    int imax,
    int jmax,
    int stride_t,
    double sigma,
    double xpa,
    double xpb,
    double* __restrict__ E) noexcept
{
    const int stride_i = (jmax + 1) * stride_t;
    auto idx = [stride_i, stride_t](int i, int j, int t) noexcept {
        return i * stride_i + j * stride_t + t;
    };

    E[idx(0, 0, 0)] = 1.0;
    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double val = 0.0;
            if (t > 0) val += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) val += xpa * E[idx(i, 0, t)];
            if (t + 1 <= i) val += static_cast<double>(t + 1) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = val;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            for (int t = 0; t <= i + j + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += sigma * E[idx(i, j, t - 1)];
                if (t <= i + j) val += xpb * E[idx(i, j, t)];
                if (t + 1 <= i + j) val += static_cast<double>(t + 1) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2-axis `xl_cartesian` -> `(mode_a, mode_b)` transform + matrix plane scatter
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void transform_and_scatter_1e_serial_device(
    const OneBodyPairTask& task,
    int la,
    GpuAxisMode ma,
    int dim_a,
    int lb,
    GpuAxisMode mb,
    int dim_b,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    std::size_t nbf_sub_ket,
    double* __restrict__ buf0,
    double* __restrict__ buf1,
    double* __restrict__ d_plane) noexcept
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
    int cur_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_serial_device(lb, mb, na, 1, prescale, ftab, cur, nxt);
        cur_b = dim_b;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_serial_device(
            la, ma, 1, cur_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    const double final_scale = scaled ? 1.0 : prescale;
    const auto row0 = static_cast<std::size_t>(task.row_off);
    const auto col0 = static_cast<std::size_t>(task.col_off);

    for (int a = 0; a < dim_a; ++a) {
        for (int b = 0; b < dim_b; ++b) {
            const double val = final_scale * cur[a * dim_b + b];
            d_plane[(row0 + static_cast<std::size_t>(a)) * nbf_sub_ket +
                    (col0 + static_cast<std::size_t>(b))] = val;
            if (task.mirror_row_off >= 0) {
                d_plane[(static_cast<std::size_t>(task.mirror_row_off + b)) * nbf_sub_ket +
                        static_cast<std::size_t>(task.mirror_col_off + a)] = val;
            }
        }
    }
}

#if defined(__CUDACC__) || defined(__CUDA__)
__device__ inline void transform_1e_axis_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_in * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total;
                     idx += kOneBodyBlockThreads) {
                    dst[idx] = src[idx];
                }
            }
        } else {
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < total;
                 idx += kOneBodyBlockThreads) {
                dst[idx] = scale * src[idx];
            }
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_in * inner;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < total;
             idx += kOneBodyBlockThreads) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int total_out = outer * dim_out * inner;
    for (int idx = static_cast<int>(threadIdx.x);
         idx < total_out;
         idx += kOneBodyBlockThreads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
        }
        dst[idx] = scale * sum;
    }
}

__device__ inline void transform_and_scatter_1e_block_device(
    const OneBodyPairTask& task,
    int la,
    GpuAxisMode ma,
    int dim_a,
    int lb,
    GpuAxisMode mb,
    int dim_b,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    std::size_t nbf_sub_ket,
    double* __restrict__ s_buf0,
    double* __restrict__ s_buf1,
    double* __restrict__ d_plane) noexcept
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);

    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = s_buf0;
    double* nxt = s_buf1;
    int cur_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_1e_axis_block_device(lb, mb, na, 1, prescale, ftab, cur, nxt);
        __syncthreads();
        cur_b = dim_b;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_1e_axis_block_device(
            la, ma, 1, cur_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    const int total_out = dim_a * dim_b;
    const double final_scale = scaled ? 1.0 : prescale;
    const auto row0 = static_cast<std::size_t>(task.row_off);
    const auto col0 = static_cast<std::size_t>(task.col_off);

    for (int idx = static_cast<int>(threadIdx.x);
         idx < total_out;
         idx += kOneBodyBlockThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        const double val = final_scale * cur[idx];
        d_plane[(row0 + static_cast<std::size_t>(a)) * nbf_sub_ket +
                (col0 + static_cast<std::size_t>(b))] = val;
        if (task.mirror_row_off >= 0) {
            d_plane[(static_cast<std::size_t>(task.mirror_row_off + b)) * nbf_sub_ket +
                    static_cast<std::size_t>(task.mirror_col_off + a)] = val;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Family A-1: Serial / Tier-1 `overlap` & `kinetic` (`la + lb <= 6`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_ovlp_kin_pair_serial_device(
    bool is_kinetic,
    const GpuOneBodyShell& sa,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell& sb,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double* __restrict__ cart_out) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    for (int idx = 0; idx < cart_sz; ++idx) cart_out[idx] = 0.0;
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

    if (la == 0 && lb == 0) {
        double sum = 0.0;
        for (int ia = 0; ia < sa.nprims; ++ia) {
            const double alpha = pa_list[ia].alpha;
            const double ca = pa_list[ia].coeff;
            for (int ib = 0; ib < sb.nprims; ++ib) {
                const double beta = pb_list[ib].alpha;
                const double cacb = ca * pb_list[ib].coeff;
                const double inv_z = 1.0 / (alpha + beta);
                const double mu = alpha * beta * inv_z;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-mu * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;
                const double x = kGpuPi * inv_z;
                double val = (x * std::sqrt(x)) * scale;
                if (is_kinetic) {
                    val *= mu * (3.0 - 2.0 * mu * ab2);
                }
                sum += val;
            }
        }
        cart_out[0] = sum;
        return;
    }

    const int kin_extra = is_kinetic ? 1 : 0;
    const int imax_s = la + kin_extra;
    const int jmax_s = lb + kin_extra;
    const double kin_scale = is_kinetic ? 0.5 : 1.0;

    double s_1d[3][8][8];
    double d_1d[3][7][7];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        const double two_a = 2.0 * alpha;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double inv_z = 1.0 / (alpha + beta);
            const double mu = alpha * beta * inv_z;
            const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-mu * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double x = kGpuPi * inv_z;
            const double pref = kin_scale * (x * std::sqrt(x)) * scale;
            const double sigma = 0.5 * inv_z;
            const double wb_neg = -beta * inv_z;
            const double wa_pos = alpha * inv_z;
            const double two_b = 2.0 * beta;
            const double four_ab = two_a * two_b;

            for (int ax = 0; ax < 3; ++ax) {
                const double xpa = wb_neg * ab[ax];
                const double xpb = wa_pos * ab[ax];
                compute_overlap_1d_device<8>(imax_s, jmax_s, sigma, xpa, xpb, s_1d[ax]);
                if (is_kinetic) {
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            double dv = four_ab * s_1d[ax][i + 1][j + 1];
                            if (i > 0) dv -= two_b * static_cast<double>(i) * s_1d[ax][i - 1][j + 1];
                            if (j > 0) dv -= two_a * static_cast<double>(j) * s_1d[ax][i + 1][j - 1];
                            if (i > 0 && j > 0) {
                                dv += static_cast<double>(i * j) * s_1d[ax][i - 1][j - 1];
                            }
                            d_1d[ax][i][j] = dv;
                        }
                    }
                    const double g = two_a * xpa;
                    d_1d[ax][0][0] = 2.0 * mu - g * g;
                }
            }

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                for (int ib = 0; ib < nb; ++ib) {
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double sx = s_1d[0][ca_c.lx][cb_c.lx];
                    const double sy = s_1d[1][ca_c.ly][cb_c.ly];
                    const double sz = s_1d[2][ca_c.lz][cb_c.lz];
                    if (!is_kinetic) {
                        cart_out[ia * nb + ib] = std::fma(pref, sx * sy * sz, cart_out[ia * nb + ib]);
                    } else {
                        const double dx = d_1d[0][ca_c.lx][cb_c.lx];
                        const double dy = d_1d[1][ca_c.ly][cb_c.ly];
                        const double dz = d_1d[2][ca_c.lz][cb_c.lz];
                        const double v = dx * sy * sz + sx * dy * sz + sx * sy * dz;
                        cart_out[ia * nb + ib] = std::fma(pref, v, cart_out[ia * nb + ib]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Family A-2: Serial reference / host-device multipole evaluator (`order` 1..4)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_multipole_pair_serial_device(
    int order,
    bool is_spherical,
    const double origin[3],
    const GpuOneBodyShell& sa,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell& sb,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const ::libaoint::detail::GpuSpheMultipoleCsr* __restrict__ sphe_csr,
    double* __restrict__ mom_cart_buf,  // [nmom * na * nb]
    double* __restrict__ comp_out_buf) noexcept  // [ncomp * na * nb] (may alias mom_cart_buf if !is_spherical)
{
    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;

    for (int idx = 0; idx < nmom * cart_sz; ++idx) mom_cart_buf[idx] = 0.0;
    if (sa.nprims <= 0 || sb.nprims <= 0) {
        if (is_spherical && comp_out_buf != mom_cart_buf) {
            for (int idx = 0; idx < ncomp * cart_sz; ++idx) comp_out_buf[idx] = 0.0;
        }
        return;
    }

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const double bo[3] = {
        sb.center[0] - origin[0],
        sb.center[1] - origin[1],
        sb.center[2] - origin[2],
    };

    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;
    const int jmax = lb + order;

    double mom_1d[3][kGpuMaxMultipoleOrder + 1][7][11];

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

            for (int ax = 0; ax < 3; ++ax) {
                compute_overlap_1d_device<11>(
                    la, jmax, sigma, wb_neg * ab[ax], wa_pos * ab[ax], mom_1d[ax][0]);
                const double vbo = bo[ax];
                for (int n = 1; n <= order; ++n) {
                    const int jlim = jmax - n;
                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= jlim; ++j) {
                            mom_1d[ax][n][i][j] = std::fma(
                                vbo, mom_1d[ax][n - 1][i][j], mom_1d[ax][n - 1][i][j + 1]);
                        }
                    }
                }
            }

            for (int m = 0; m < nmom; ++m) {
                const GpuMultipoleTriple1e mt = kGpuMultipoleTriples1e[static_cast<std::size_t>(m)];
                double* dst_m = mom_cart_buf + m * cart_sz;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const double mx = mom_1d[0][mt.kx][ca_c.lx][cb_c.lx];
                        const double my = mom_1d[1][mt.ky][ca_c.ly][cb_c.ly];
                        const double mz = mom_1d[2][mt.kz][ca_c.lz][cb_c.lz];
                        dst_m[ia * nb + ib] = std::fma(pref, mx * my * mz, dst_m[ia * nb + ib]);
                    }
                }
            }
        }
    }

    if (is_spherical) {
        for (int op = 0; op < 25; ++op) {
            double* dst_op = comp_out_buf + op * cart_sz;
            const int p0 = sphe_csr->row_ptr[static_cast<std::size_t>(op)];
            const int p1 = sphe_csr->row_ptr[static_cast<std::size_t>(op + 1)];
            for (int elem = 0; elem < cart_sz; ++elem) {
                double sum = 0.0;
                for (int p = p0; p < p1; ++p) {
                    const int mom_idx = sphe_csr->moment[static_cast<std::size_t>(p)];
                    const double cf = sphe_csr->coef[static_cast<std::size_t>(p)];
                    sum = std::fma(cf, mom_cart_buf[mom_idx * cart_sz + elem], sum);
                }
                dst_op[elem] = sum;
            }
        }
    } else if (comp_out_buf != mom_cart_buf) {
        for (int idx = 0; idx < nmom * cart_sz; ++idx) {
            comp_out_buf[idx] = mom_cart_buf[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// Family B: Nuclear-attraction Hermite element contraction & serial Tier-1
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline double contract_nuclear_elem_from_r_device(
    int lb,
    int stride_t,
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    const double* __restrict__ Ex,
    const double* __restrict__ Ey,
    const double* __restrict__ Ez,
    const double* __restrict__ R_sum,
    const ::libaoint::detail::GpuHermiteTables12& H) noexcept
{
    const int stride_i = (lb + 1) * stride_t;
    const double* ex_row = Ex + ca_c.lx * stride_i + cb_c.lx * stride_t;
    const double* ey_row = Ey + ca_c.ly * stride_i + cb_c.ly * stride_t;
    const double* ez_row = Ez + ca_c.lz * stride_i + cb_c.lz * stride_t;

    const int tx_max = static_cast<int>(ca_c.lx + cb_c.lx);
    const int ty_max = static_cast<int>(ca_c.ly + cb_c.ly);
    const int tz_max = static_cast<int>(ca_c.lz + cb_c.lz);

    double sum_x = 0.0;
    for (int t = 0; t <= tx_max; ++t) {
        double sum_y = 0.0;
        for (int u = 0; u <= ty_max; ++u) {
            const short* idx_z = H.index[t][u];
            double sum_z = 0.0;
            for (int v = 0; v <= tz_max; ++v) {
                sum_z = std::fma(ez_row[v], R_sum[idx_z[v]], sum_z);
            }
            sum_y = std::fma(ey_row[u], sum_z, sum_y);
        }
        sum_x = std::fma(ex_row[t], sum_y, sum_x);
    }
    return sum_x;
}

// Tier-1 serial nuclear attraction (`la + lb <= 4`, `nherm <= 35`, `cart_sz <= 36`)
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_nuclear_pair_tier1_serial_device(
    const GpuOneBodyShell& sa,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell& sb,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ cart_out) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    for (int idx = 0; idx < cart_sz; ++idx) cart_out[idx] = 0.0;
    if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0) return;

    const int L_tot = la + lb;
    const int nherm = gpu_num_hermite(L_tot);
    const int stride_t = L_tot + 1;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

    double Ex[125];
    double Ey[125];
    double Ez[125];
    double r_sum[35];
    double r_a[35];
    double r_b[35];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double zeta = alpha + beta;
            const double inv_z = 1.0 / zeta;
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double sigma = 0.5 * inv_z;
            const double pref = (4.0 * kGpuPi * sigma) * scale;
            const double wa_pos = alpha * inv_z;
            const double wb_pos = beta * inv_z;

            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb_pos * ab[0], wa_pos * ab[0], Ex);
            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb_pos * ab[1], wa_pos * ab[1], Ey);
            compute_e_coeffs_1d_device(la, lb, stride_t, sigma, -wb_pos * ab[2], wa_pos * ab[2], Ez);

            for (int h = 0; h < nherm; ++h) r_sum[h] = 0.0;
            for (std::size_t c = 0; c < ncharges; ++c) {
                const GpuCharge1e ch = charges[c];
                const double* R = eval_coulomb_1e_charge_r_device(
                    L_tot, zeta, wa_pos, wb_pos,
                    sa.center, sb.center, ch.center,
                    ch.mq, ch.zeta, ch.is_gauss != 0u,
                    rsh, tables, r_a, r_b);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
            }

            for (int ia = 0; ia < na; ++ia) {
                const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                for (int ib = 0; ib < nb; ++ib) {
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double val = contract_nuclear_elem_from_r_device(
                        lb, stride_t, ca_c, cb_c, Ex, Ey, Ez, r_sum, *tables.hermite12);
                    cart_out[ia * nb + ib] = std::fma(pref, val, cart_out[ia * nb + ib]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Family C: Relativistic `opVop` 1D derivative Hermite accessor & 4-comp element
// ---------------------------------------------------------------------------
struct OpVopAxisParams1e {
    double two_a = 0.0;
    double two_b = 0.0;
    double f11_00[3]{};  // exact cancellation-free (ia=0, ib=0) t=0..2 coefficients
    int jmax_e = 1;
    int stride_t = 1;
    int stride_i = 1;
};

LIBAOINT_GPU_HOST_DEVICE inline OpVopAxisParams1e make_opvop_axis_params_device(
    int lb,
    int stride_t,
    double alpha,
    double beta,
    double sigma,
    double xpa) noexcept
{
    OpVopAxisParams1e p{};
    p.two_a = 2.0 * alpha;
    p.two_b = 2.0 * beta;
    const double two_mu = 4.0 * alpha * beta * sigma;
    const double h_a = p.two_a * sigma;
    const double h_b = p.two_b * sigma;
    const double g_a = p.two_a * xpa;
    p.f11_00[0] = two_mu - g_a * g_a;
    p.f11_00[1] = g_a * (h_b - h_a);
    p.f11_00[2] = h_a * h_b;
    p.jmax_e = lb + 1;
    p.stride_t = stride_t;
    p.stride_i = (p.jmax_e + 1) * stride_t;
    return p;
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_e_at_device(
    const double* __restrict__ E_axis,
    const OpVopAxisParams1e& p,
    int i,
    int j,
    int t) noexcept
{
    if (t < 0 || t > i + j) return 0.0;
    return E_axis[i * p.stride_i + j * p.stride_t + t];
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_f10_at_device(
    const double* __restrict__ E_axis,
    const OpVopAxisParams1e& p,
    int ia,
    int ib,
    int t) noexcept
{
    double v = p.two_a * opvop_e_at_device(E_axis, p, ia + 1, ib, t);
    if (ia > 0) v -= static_cast<double>(ia) * opvop_e_at_device(E_axis, p, ia - 1, ib, t);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_f01_at_device(
    const double* __restrict__ E_axis,
    const OpVopAxisParams1e& p,
    int ia,
    int ib,
    int t) noexcept
{
    double v = p.two_b * opvop_e_at_device(E_axis, p, ia, ib + 1, t);
    if (ib > 0) v -= static_cast<double>(ib) * opvop_e_at_device(E_axis, p, ia, ib - 1, t);
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline double opvop_f11_at_device(
    const double* __restrict__ E_axis,
    const OpVopAxisParams1e& p,
    int ia,
    int ib,
    int t) noexcept
{
    if (ia == 0 && ib == 0) {
        return (t >= 0 && t <= 2) ? p.f11_00[t] : 0.0;
    }
    double v = p.two_b * opvop_f10_at_device(E_axis, p, ia, ib + 1, t);
    if (ib > 0 && t <= ia + ib) {
        v -= static_cast<double>(ib) * opvop_f10_at_device(E_axis, p, ia, ib - 1, t);
    }
    return v;
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_opvop_elem4_from_r_device(
    const GpuCcaComp& ca_c,
    const GpuCcaComp& cb_c,
    const double* __restrict__ Ex,
    const OpVopAxisParams1e& px,
    const double* __restrict__ Ey,
    const OpVopAxisParams1e& py,
    const double* __restrict__ Ez,
    const OpVopAxisParams1e& pz,
    const double* __restrict__ R_sum,
    const ::libaoint::detail::GpuHermiteTables12& H,
    double& out0,
    double& out1,
    double& out2,
    double& out3) noexcept
{
    const int ix = static_cast<int>(ca_c.lx), jx = static_cast<int>(cb_c.lx);
    const int iy = static_cast<int>(ca_c.ly), jy = static_cast<int>(cb_c.ly);
    const int iz = static_cast<int>(ca_c.lz), jz = static_cast<int>(cb_c.lz);
    const int tx0 = ix + jx;
    const int ty0 = iy + jy;
    const int tz0 = iz + jz;

    double fz00[13], fz10[13], fz01[13], fz11[13];
    for (int v = 0; v <= tz0 + 2; ++v) {
        fz00[v] = (v <= tz0) ? opvop_e_at_device(Ez, pz, iz, jz, v) : 0.0;
        fz10[v] = (v <= tz0 + 1) ? opvop_f10_at_device(Ez, pz, iz, jz, v) : 0.0;
        fz01[v] = (v <= tz0 + 1) ? opvop_f01_at_device(Ez, pz, iz, jz, v) : 0.0;
        fz11[v] = opvop_f11_at_device(Ez, pz, iz, jz, v);
    }

    double fy00[13], fy10[13], fy01[13], fy11[13];
    for (int u = 0; u <= ty0 + 2; ++u) {
        fy00[u] = (u <= ty0) ? opvop_e_at_device(Ey, py, iy, jy, u) : 0.0;
        fy10[u] = (u <= ty0 + 1) ? opvop_f10_at_device(Ey, py, iy, jy, u) : 0.0;
        fy01[u] = (u <= ty0 + 1) ? opvop_f01_at_device(Ey, py, iy, jy, u) : 0.0;
        fy11[u] = opvop_f11_at_device(Ey, py, iy, jy, u);
    }

    double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;

    for (int t = 0; t <= tx0 + 2; ++t) {
        const double x11 = opvop_f11_at_device(Ex, px, ix, jx, t);
        const double x10 = (t <= tx0 + 1) ? opvop_f10_at_device(Ex, px, ix, jx, t) : 0.0;
        const double x01 = (t <= tx0 + 1) ? opvop_f01_at_device(Ex, px, ix, jx, t) : 0.0;
        const double x00 = (t <= tx0) ? opvop_e_at_device(Ex, px, ix, jx, t) : 0.0;

        const int u_lim = (t <= tx0) ? (ty0 + 2) : ((t == tx0 + 1) ? (ty0 + 1) : ty0);
        double u_00_00 = 0.0;
        double u_01_00 = 0.0, u_10_00 = 0.0, u_00_10 = 0.0, u_00_01 = 0.0;
        double u_11_00 = 0.0, u_00_11 = 0.0, u_10_01 = 0.0, u_01_10 = 0.0;

        for (int u = 0; u <= u_lim; ++u) {
            const short* idx_z = H.index[t][u];
            double r00 = 0.0;
            for (int v = 0; v <= tz0; ++v) {
                r00 = std::fma(fz00[v], R_sum[idx_z[v]], r00);
            }
            if (u <= ty0) {
                u_00_00 = std::fma(fy00[u], r00, u_00_00);
            }
            if (t <= tx0 + 1) {
                if (u <= ty0 + 1) {
                    u_01_00 = std::fma(fy01[u], r00, u_01_00);
                    u_10_00 = std::fma(fy10[u], r00, u_10_00);
                }
                if (u <= ty0 || (t <= tx0 && u <= ty0 + 1)) {
                    double r10 = 0.0, r01 = 0.0;
                    for (int v = 0; v <= tz0 + 1; ++v) {
                        const double rv = R_sum[idx_z[v]];
                        r10 = std::fma(fz10[v], rv, r10);
                        r01 = std::fma(fz01[v], rv, r01);
                    }
                    if (u <= ty0) {
                        u_00_10 = std::fma(fy00[u], r10, u_00_10);
                        u_00_01 = std::fma(fy00[u], r01, u_00_01);
                    }
                    if (t <= tx0 && u <= ty0 + 1) {
                        u_10_01 = std::fma(fy10[u], r01, u_10_01);
                        u_01_10 = std::fma(fy01[u], r10, u_01_10);
                    }
                }
            }
            if (t <= tx0) {
                u_11_00 = std::fma(fy11[u], r00, u_11_00);
                if (u <= ty0) {
                    double r11 = 0.0;
                    for (int v = 0; v <= tz0 + 2; ++v) {
                        r11 = std::fma(fz11[v], R_sum[idx_z[v]], r11);
                    }
                    u_00_11 = std::fma(fy00[u], r11, u_00_11);
                }
            }
        }

        o0 = std::fma(x11, u_00_00, o0);
        if (t <= tx0 + 1) {
            o2 += x01 * u_00_10 - x10 * u_00_01;
            o3 += x10 * u_01_00 - x01 * u_10_00;
        }
        if (t <= tx0) {
            o0 = std::fma(x00, u_11_00 + u_00_11, o0);
            o1 = std::fma(x00, u_10_01 - u_01_10, o1);
        }
    }

    out0 = o0;
    out1 = o1;
    out2 = o2;
    out3 = o3;
}

// Serial / host-emulation reference for full `L <= 6` nuclear and `L <= 5` `opVop`
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_nuclear_or_opvop_pair_serial_device(
    bool is_opvop,
    const GpuOneBodyShell& sa,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell& sb,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ cart_out) noexcept  // [cart_sz] for nuclear, [4 * cart_sz] for opVop
{
    const int la = sa.l;
    const int lb = sb.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int cart_sz = na * nb;
    const int ncomp = is_opvop ? 4 : 1;
    for (int idx = 0; idx < ncomp * cart_sz; ++idx) cart_out[idx] = 0.0;
    if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0) return;

    const int L_ext = is_opvop ? (la + lb + 2) : (la + lb);
    const int nherm = gpu_num_hermite(L_ext);
    const int imax_e = is_opvop ? (la + 1) : la;
    const int jmax_e = is_opvop ? (lb + 1) : lb;
    const int stride_t = L_ext + 1;

    const double ab[3] = {
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    };
    const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
    const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

    double Ex[7 * 7 * 13];
    double Ey[7 * 7 * 13];
    double Ez[7 * 7 * 13];
    double r_sum[455];
    double r_a[455];
    double r_b[455];

    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
        const double alpha = pa_list[ipa].alpha;
        const double ca = pa_list[ipa].coeff;
        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
            const double beta = pb_list[ipb].alpha;
            const double cacb = ca * pb_list[ipb].coeff;
            const double zeta = alpha + beta;
            const double inv_z = 1.0 / zeta;
            const double exp_ab =
                (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
            const double scale = cacb * exp_ab;
            if (scale == 0.0) continue;

            const double sigma = 0.5 * inv_z;
            const double pref = (4.0 * kGpuPi * sigma) * scale;
            const double wa_pos = alpha * inv_z;
            const double wb_pos = beta * inv_z;
            const double pa[3] = {-wb_pos * ab[0], -wb_pos * ab[1], -wb_pos * ab[2]};
            const double pb[3] = {wa_pos * ab[0], wa_pos * ab[1], wa_pos * ab[2]};

            compute_e_coeffs_1d_device(imax_e, jmax_e, stride_t, sigma, pa[0], pb[0], Ex);
            compute_e_coeffs_1d_device(imax_e, jmax_e, stride_t, sigma, pa[1], pb[1], Ey);
            compute_e_coeffs_1d_device(imax_e, jmax_e, stride_t, sigma, pa[2], pb[2], Ez);

            for (int h = 0; h < nherm; ++h) r_sum[h] = 0.0;
            for (std::size_t c = 0; c < ncharges; ++c) {
                const GpuCharge1e ch = charges[c];
                const double* R = eval_coulomb_1e_charge_r_device(
                    L_ext, zeta, wa_pos, wb_pos,
                    sa.center, sb.center, ch.center,
                    ch.mq, ch.zeta, ch.is_gauss != 0u,
                    rsh, tables, r_a, r_b);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
            }

            if (!is_opvop) {
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        const double val = contract_nuclear_elem_from_r_device(
                            lb, stride_t, ca_c, cb_c, Ex, Ey, Ez, r_sum, *tables.hermite12);
                        cart_out[ia * nb + ib] = std::fma(pref, val, cart_out[ia * nb + ib]);
                    }
                }
            } else {
                const OpVopAxisParams1e px =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[0]);
                const OpVopAxisParams1e py =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[1]);
                const OpVopAxisParams1e pz =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[2]);
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    for (int ib = 0; ib < nb; ++ib) {
                        const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                        double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
                        contract_opvop_elem4_from_r_device(
                            ca_c, cb_c, Ex, px, Ey, py, Ez, pz, r_sum, *tables.hermite12,
                            o0, o1, o2, o3);
                        const int elem = ia * nb + ib;
                        cart_out[0 * cart_sz + elem] =
                            std::fma(pref, o0, cart_out[0 * cart_sz + elem]);
                        cart_out[1 * cart_sz + elem] =
                            std::fma(pref, o1, cart_out[1 * cart_sz + elem]);
                        cart_out[2 * cart_sz + elem] =
                            std::fma(pref, o2, cart_out[2 * cart_sz + elem]);
                        cart_out[3 * cart_sz + elem] =
                            std::fma(pref, o3, cart_out[3 * cart_sz + elem]);
                    }
                }
            }
        }
    }
}

#if defined(__CUDACC__) || defined(__CUDA__)
// Warp-cooperative 3D tetrahedral Hermite R^0_{tuv} evaluation in shared memory
// (`lane` in 0..31, zero local-memory spill, zero double atomicAdd).
__device__ inline const double* eval_coulomb_1e_charge_r_warp_device(
    int L,
    int lane,
    double zeta,
    double wa,
    double wb,
    const double A[3],
    const double B[3],
    const GpuCharge1e& ch,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ s_r000_w,  // [13]
    double* __restrict__ s_pc_w,    // [3]
    double* __restrict__ s_buf_a,   // [>= gpu_num_hermite(L)]
    double* __restrict__ s_buf_b) noexcept
{
    if (lane == 0) {
        s_pc_w[0] = std::fma(wa, A[0] - ch.center[0], wb * (B[0] - ch.center[0]));
        s_pc_w[1] = std::fma(wa, A[1] - ch.center[1], wb * (B[1] - ch.center[1]));
        s_pc_w[2] = std::fma(wa, A[2] - ch.center[2], wb * (B[2] - ch.center[2]));
        eval_coulomb_1e_charge_r000_device(
            L, zeta, s_pc_w, ch.mq, ch.zeta, ch.is_gauss != 0u, rsh, tables, s_r000_w);
    }
    __syncwarp();

    if (L == 0) {
        if (lane == 0) s_buf_a[0] = s_r000_w[0];
        __syncwarp();
        return s_buf_a;
    }

    const auto& H = *tables.hermite12;
    const double pcx = s_pc_w[0];
    const double pcy = s_pc_w[1];
    const double pcz = s_pc_w[2];

    double* cur = s_buf_a;
    double* nxt = s_buf_b;
    if (lane == 0) cur[0] = s_r000_w[L];
    __syncwarp();

    for (int m = L - 1; m >= 0; --m) {
        if (lane == 0) nxt[0] = s_r000_w[m];
        const int n = gpu_num_hermite(L - m);
        for (int h = 1 + lane; h < n; h += 32) {
            const int ax = static_cast<int>(H.axis[h]);
            const double pq = (ax == 0) ? pcx : ((ax == 1) ? pcy : pcz);
            const double cf = H.coef[h];
            if (cf != 0.0) {
                nxt[h] = std::fma(pq, cur[H.lower1[h]], cf * cur[H.lower2[h]]);
            } else {
                nxt[h] = pq * cur[H.lower1[h]];
            }
        }
        __syncwarp();
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    return cur;
}

// Block-cooperative parallel charge reduction of `\sum_{c=0}^{ncharges-1} R^{(c)}_{tuv}`
// using 4 warps (`L <= 9`, `nherm <= 220`) or 2 warps (`L in 10..12`, `nherm <= 455`).
__device__ inline void accumulate_charges_hermite_r_block_device(
    int L,
    double zeta,
    double wa,
    double wb,
    const double A[3],
    const double B[3],
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ s_r_sum,           // [455]
    double* __restrict__ s_r_work,          // [1820]
    double (* __restrict__ s_r000)[13],     // [4][13]
    double (* __restrict__ s_pc)[3],        // [4][3]
    const double** __restrict__ s_r_res) noexcept  // [4]
{
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int nherm = gpu_num_hermite(L);

    for (int h = tid; h < nherm; h += kOneBodyBlockThreads) {
        s_r_sum[h] = 0.0;
    }
    __syncthreads();

    const int n_warps = (L <= 9) ? 4 : 2;
    const int w_stride = (L <= 9) ? 220 : 455;

    for (std::size_t c0 = 0; c0 < ncharges; c0 += static_cast<std::size_t>(n_warps)) {
        const std::size_t c_idx = c0 + static_cast<std::size_t>(warp_id);
        const bool active = (warp_id < n_warps) && (c_idx < ncharges);
        if (active) {
            double* w_a = s_r_work + (2 * warp_id + 0) * w_stride;
            double* w_b = s_r_work + (2 * warp_id + 1) * w_stride;
            const double* res = eval_coulomb_1e_charge_r_warp_device(
                L, lane, zeta, wa, wb, A, B, charges[c_idx], rsh, tables,
                s_r000[warp_id], s_pc[warp_id], w_a, w_b);
            if (lane == 0) s_r_res[warp_id] = res;
        }
        __syncthreads();

        const int valid_w = static_cast<int>(
            (ncharges - c0 < static_cast<std::size_t>(n_warps))
                ? (ncharges - c0)
                : static_cast<std::size_t>(n_warps));
        for (int h = tid; h < nherm; h += kOneBodyBlockThreads) {
            double acc = s_r_sum[h];
            for (int w = 0; w < valid_w; ++w) {
                acc += s_r_res[w][h];
            }
            s_r_sum[h] = acc;
        }
        __syncthreads();
    }
}
#endif

// Host entry point dispatched from `gpu::compute_matrix_block` when `ev.braket() == BraKet::x_x`.
void compute_one_body_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    bool out_is_device = false);

}  // namespace libaoint::gpu::detail
