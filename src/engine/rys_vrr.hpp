// SPDX-License-Identifier: Apache-2.0
//
// HRR-free 3-index, 4-index, and Pople-Hehre cylindrical y-axis Obara-Saika
// SIMD VRR builders for Direct Rys quadrature.

#pragma once

#include "engine_types.hpp"
#include "math_tables.hpp"
#include "simd.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace libaoint::engine::detail {

using Lxyz = CcaComponent;

inline constexpr Lxyz cart_component(int l, int idx) noexcept
{
    return cca_component(l, idx);
}

inline void hadd4_vec4_add(
    Vec4d s0, Vec4d s1, Vec4d s2, Vec4d s3, double* __restrict__ dst) noexcept
{
    (Vec4d::loadu(dst) + hsum4(s0, s1, s2, s3)).storeu(dst);
}

inline void hadd4_vec4_add(
    Vec8d s0, Vec8d s1, Vec8d s2, Vec8d s3, double* __restrict__ dst) noexcept
{
    (Vec4d::loadu(dst) +
     hsum4(s0.lo() + s0.hi(), s1.lo() + s1.hi(), s2.lo() + s2.hi(), s3.lo() + s3.hi()))
        .storeu(dst);
}

inline Simd rys_fmadd_exact(Simd a, Simd b, Simd c) noexcept
{
#if (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || defined(LIBAOINT_SIMD_NEON)
    return vec4_fmadd(a, b, c);
#else
    alignas(32) double av[4], bv[4], cv[4];
    a.store(av);
    b.store(bv);
    c.store(cv);
    return Simd::make(std::fma(av[0], bv[0], cv[0]),
                      std::fma(av[1], bv[1], cv[1]),
                      std::fma(av[2], bv[2], cv[2]),
                      std::fma(av[3], bv[3], cv[3]));
#endif
}

inline Simd rys_fnmadd_exact(Simd a, Simd b, Simd c) noexcept
{
#if (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || defined(LIBAOINT_SIMD_NEON)
    return vec4_fnmadd(a, b, c);
#else
    alignas(32) double av[4], bv[4], cv[4];
    a.store(av);
    b.store(bv);
    c.store(cv);
    return Simd::make(std::fma(-av[0], bv[0], cv[0]),
                      std::fma(-av[1], bv[1], cv[1]),
                      std::fma(-av[2], bv[2], cv[2]),
                      std::fma(-av[3], bv[3], cv[3]));
#endif
}

inline Vec8d rys_fmadd_exact(Vec8d a, Vec8d b, Vec8d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512) || \
    (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || \
    defined(LIBAOINT_SIMD_NEON)
    return vec8_fmadd(a, b, c);
#else
    return Vec8d::from_pair(rys_fmadd_exact(a.lo(), b.lo(), c.lo()),
                            rys_fmadd_exact(a.hi(), b.hi(), c.hi()));
#endif
}

inline Vec8d rys_fnmadd_exact(Vec8d a, Vec8d b, Vec8d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512) || \
    (defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)) || \
    defined(LIBAOINT_SIMD_NEON)
    return vec8_fnmadd(a, b, c);
#else
    return Vec8d::from_pair(rys_fnmadd_exact(a.lo(), b.lo(), c.lo()),
                            rys_fnmadd_exact(a.hi(), b.hi(), c.hi()));
#endif
}

// ---------------------------------------------------------------------------
// Templated 1D and 2D Bra VRR row helpers preserving exact FMA schedules.
// ---------------------------------------------------------------------------
template <bool HasK, bool HasL, typename VecT>
inline void vrr_1d_bra_row(
    int mmax,
    const VecT& v0,
    const VecT& cB,
    const VecT* __restrict__ mbp01,
    const VecT& fk_b00,
    const std::type_identity_t<VecT>* __restrict__ row_km1,
    const VecT& fl_b00,
    const std::type_identity_t<VecT>* __restrict__ row_lm1,
    VecT* __restrict__ row) noexcept
{
    VecT v_jm2 = v0;
    VecT v_jm1 = cB * v0;
    if constexpr (HasL) v_jm1 = rys_fmadd_exact(fl_b00, row_lm1[0], v_jm1);
    if constexpr (HasK) v_jm1 = rys_fmadd_exact(fk_b00, row_km1[0], v_jm1);
    row[1] = v_jm1;
    for (int j = 2; j <= mmax; ++j) {
        VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
        if constexpr (HasK) v = rys_fmadd_exact(fk_b00, row_km1[j - 1], v);
        if constexpr (HasL) v = rys_fmadd_exact(fl_b00, row_lm1[j - 1], v);
        row[j] = v;
        v_jm2 = v_jm1;
        v_jm1 = v;
    }
}

template <bool HasK, bool HasL, typename VecT>
inline void vrr_2d_bra_block(
    int la, int lb, int s_j, int s_k, int s_l,
    const VecT& v0,
    const VecT& cA, const VecT& cB,
    const VecT* __restrict__ mbp01,
    const VecT& fk_b00,
    const VecT& fl_b00,
    VecT* __restrict__ blk) noexcept
{
    {
        VecT v_im2 = v0;
        VecT v_im1 = cA * v0;
        if constexpr (HasL) v_im1 = rys_fmadd_exact(fl_b00, (blk - s_l)[0], v_im1);
        if constexpr (HasK) v_im1 = rys_fmadd_exact(fk_b00, (blk - s_k)[0], v_im1);
        blk[1] = v_im1;
        for (int i = 2; i <= la; ++i) {
            VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
            if constexpr (HasK) v = rys_fmadd_exact(fk_b00, (blk - s_k)[i - 1], v);
            if constexpr (HasL) v = rys_fmadd_exact(fl_b00, (blk - s_l)[i - 1], v);
            blk[i] = v;
            v_im2 = v_im1;
            v_im1 = v;
        }
    }

    for (int j = 1; j <= lb; ++j) {
        VecT* __restrict__ row = blk + j * s_j;
        const VecT* __restrict__ row_jm1 = row - s_j;
        const VecT fj_bp01 = mbp01[j];
        VecT vj0 = cB * row_jm1[0];
        if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
        if constexpr (HasK) vj0 = rys_fmadd_exact(fk_b00, (row_jm1 - s_k)[0], vj0);
        if constexpr (HasL) vj0 = rys_fmadd_exact(fl_b00, (row_jm1 - s_l)[0], vj0);
        row[0] = vj0;

        VecT v_im2 = vj0;
        VecT v_im1 = rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]);
        if constexpr (HasK) v_im1 = rys_fmadd_exact(fk_b00, (row - s_k)[0], v_im1);
        if constexpr (HasL) v_im1 = rys_fmadd_exact(fl_b00, (row - s_l)[0], v_im1);
        row[1] = v_im1;
        for (int i = 2; i <= la; ++i) {
            VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
            v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
            if constexpr (HasK) v = rys_fmadd_exact(fk_b00, (row - s_k)[i - 1], v);
            if constexpr (HasL) v = rys_fmadd_exact(fl_b00, (row - s_l)[i - 1], v);
            row[i] = v;
            v_im2 = v_im1;
            v_im1 = v;
        }
    }
}

// 3-index HRR-free Obara-Saika VRR when bra centres coincide along the axis (AB == 0 or la == 0).
template <typename VecT = Simd>
inline void build_direct_rys_axis_3idx_ket_vrr(
    int mmax, int lc, int ld,
    const VecT& seed,
    const VecT& cC, const VecT& cD, const VecT& cB,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    double cd_coord,
    VecT* __restrict__ out) noexcept
{
    constexpr int kMaxAxisL = kGeneralMaxL;
    constexpr int kMaxAxisSum = 2 * kMaxAxisL;

    const int stride = mmax + 1;
    const int s_l = (lc + 1) * stride;
    const VecT zero(0.0);

    if (cd_coord == 0.0 || lc == 0) {
        const int nmax = lc + ld;
        VecT V[(kMaxAxisSum + 1) * (kMaxAxisSum + 1)];
        VecT* __restrict__ target = (lc == 0) ? out : V;

        VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisSum + 1];
        mb10[0] = zero;
        mb00[0] = zero;
        for (int n = 1; n <= nmax; ++n) {
            mb10[n] = mb10[n - 1] + b10;
            mb00[n] = mb00[n - 1] + b00;
        }
        mbp01[0] = zero;
        for (int m = 1; m <= mmax; ++m) mbp01[m] = mbp01[m - 1] + bp01;

        target[0] = seed;
        if (mmax >= 1) {
            vrr_1d_bra_row<false, false>(
                mmax, seed, cB, mbp01, zero, nullptr, zero, nullptr, target);
        }
        for (int l = 1; l <= nmax; ++l) {
            VecT* __restrict__ row = target + l * stride;
            const VecT* __restrict__ row_lm1 = row - stride;
            VecT v0 = cD * row_lm1[0];
            if (l >= 2) v0 = rys_fmadd_exact(mb10[l - 1], (row - 2 * stride)[0], v0);
            row[0] = v0;
            if (mmax >= 1) {
                vrr_1d_bra_row<false, true>(
                    mmax, v0, cB, mbp01, zero, nullptr, mb00[l], row_lm1, row);
            }
        }
        if (lc > 0) {
            for (int l = 0; l <= ld; ++l) {
                for (int k = 0; k <= lc; ++k) {
                    const VecT* __restrict__ src = V + (l + k) * stride;
                    VecT* __restrict__ dst = out + l * s_l + k * stride;
                    for (int j = 0; j <= mmax; ++j) dst[j] = src[j];
                }
            }
        }
        return;
    }

    const int max_kl = std::max(lc, ld);
    VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisSum + 1];
    mb10[0] = zero;
    mb00[0] = zero;
    for (int n = 1; n <= max_kl; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = zero;
    for (int m = 1; m <= mmax; ++m) mbp01[m] = mbp01[m - 1] + bp01;

    for (int l = 0; l <= ld; ++l) {
        const VecT fl_b10 = mb10[l];
        const VecT fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            VecT* __restrict__ row = out + l * s_l + k * stride;
            VecT v0;
            if (k == 0) {
                if (l == 0) v0 = seed;
                else if (l == 1) v0 = cD * (row - s_l)[0];
                else v0 = rys_fmadd_exact(cD, (row - s_l)[0], mb10[l - 1] * (row - 2 * s_l)[0]);
            } else {
                v0 = cC * (row - stride)[0];
                if (k >= 2) v0 = rys_fmadd_exact(mb10[k - 1], (row - 2 * stride)[0], v0);
                if (l >= 1) v0 = rys_fmadd_exact(fl_b10, (row - s_l - stride)[0], v0);
            }
            row[0] = v0;
            if (mmax == 0) continue;

            if (k == 0 && l == 0) {
                vrr_1d_bra_row<false, false>(
                    mmax, v0, cB, mbp01, zero, nullptr, zero, nullptr, row);
            } else if (k == 0) {
                vrr_1d_bra_row<false, true>(
                    mmax, v0, cB, mbp01, zero, nullptr, fl_b00, row - s_l, row);
            } else if (l == 0) {
                vrr_1d_bra_row<true, false>(
                    mmax, v0, cB, mbp01, mb00[k], row - stride, zero, nullptr, row);
            } else {
                vrr_1d_bra_row<true, true>(
                    mmax, v0, cB, mbp01, mb00[k], row - stride, fl_b00, row - s_l, row);
            }
        }
    }
}

// 4-center HRR-free Obara-Saika VRR building I(l, k, j, i) directly into
// [ld + 1][lc + 1][lb + 1][la + 1] without horizontal-transfer subtraction.
template <typename VecT = Simd>
inline void build_direct_rys_axis_simd_seeded(
    int la, int lb, int lc, int ld,
    const VecT& seed,
    const VecT& cC, const VecT& cD,
    const VecT& cA, const VecT& cB,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    double xyzkl, double xyzij,
    VecT* __restrict__ buf) noexcept
{
    constexpr int kMaxAxisL = kGeneralMaxL;
    constexpr int kMaxAxisSum = 2 * kMaxAxisL;

    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;
    const bool zero_kl = (xyzkl == 0.0 || lc == 0);
    const bool zero_ij = (xyzij == 0.0 || la == 0);

    if (zero_ij) {
        const int mmax = la + lb;
        if (la == 0) {
            build_direct_rys_axis_3idx_ket_vrr(
                lb, lc, ld, seed, cC, cD, cB, b10, b00, bp01, xyzkl, buf);
            return;
        }
        VecT W[(kMaxAxisL + 1) * (kMaxAxisL + 1) * (kMaxAxisSum + 1)];
        const int w_stride = mmax + 1;
        build_direct_rys_axis_3idx_ket_vrr(
            mmax, lc, ld, seed, cC, cD, cB, b10, b00, bp01, xyzkl, W);
        for (int l = 0; l <= ld; ++l) {
            for (int k = 0; k <= lc; ++k) {
                const VecT* __restrict__ wrow = W + (l * (lc + 1) + k) * w_stride;
                VecT* __restrict__ db = buf + l * s_l + k * s_k;
                for (int j = 0; j <= lb; ++j) {
                    VecT* __restrict__ drow = db + j * s_j;
                    for (int i = 0; i <= la; ++i) drow[i] = wrow[j + i];
                }
            }
        }
        return;
    }

    const VecT zero(0.0);
    const int max_ab = std::max(la, lb);

    if (zero_kl) {
        const int nmax = lc + ld;
        VecT W[(kMaxAxisSum + 1) * (kMaxAxisL + 1) * (kMaxAxisL + 1)];
        VecT* __restrict__ target = (lc == 0) ? buf : W;
        const int w_sl = s_k;

        VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisL + 1];
        mb10[0] = zero;
        mb00[0] = zero;
        for (int n = 1; n <= nmax; ++n) {
            mb10[n] = mb10[n - 1] + b10;
            mb00[n] = mb00[n - 1] + b00;
        }
        mbp01[0] = zero;
        for (int m = 1; m <= max_ab; ++m) mbp01[m] = mbp01[m - 1] + bp01;

        for (int l = 0; l <= nmax; ++l) {
            VecT* __restrict__ blk = target + l * w_sl;
            VecT v0;
            if (l == 0) v0 = seed;
            else if (l == 1) v0 = cD * (blk - w_sl)[0];
            else v0 = rys_fmadd_exact(cD, (blk - w_sl)[0], mb10[l - 1] * (blk - 2 * w_sl)[0]);
            blk[0] = v0;

            if (l == 0) {
                vrr_2d_bra_block<false, false>(
                    la, lb, s_j, 0, w_sl, v0, cA, cB, mbp01, zero, zero, blk);
            } else {
                vrr_2d_bra_block<false, true>(
                    la, lb, s_j, 0, w_sl, v0, cA, cB, mbp01, zero, mb00[l], blk);
            }
        }

        if (lc > 0) {
            for (int l = 0; l <= ld; ++l) {
                for (int k = 0; k <= lc; ++k) {
                    const VecT* __restrict__ src = W + (l + k) * w_sl;
                    VecT* __restrict__ dst = buf + l * s_l + k * s_k;
                    for (int idx = 0; idx < s_k; ++idx) dst[idx] = src[idx];
                }
            }
        }
        return;
    }

    const int max_cd = std::max(lc, ld);
    VecT mb10[kMaxAxisL + 1], mb00[kMaxAxisL + 1], mbp01[kMaxAxisL + 1];
    mb10[0] = zero;
    mb00[0] = zero;
    for (int n = 1; n <= max_cd; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = zero;
    for (int m = 1; m <= max_ab; ++m) mbp01[m] = mbp01[m - 1] + bp01;

    for (int l = 0; l <= ld; ++l) {
        const VecT fl_b10 = mb10[l];
        const VecT fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            VecT* __restrict__ blk = buf + l * s_l + k * s_k;
            const VecT fk_b00 = mb00[k];

            VecT v0;
            if (k == 0) {
                if (l == 0) v0 = seed;
                else if (l == 1) v0 = cD * (blk - s_l)[0];
                else v0 = rys_fmadd_exact(cD, (blk - s_l)[0], mb10[l - 1] * (blk - 2 * s_l)[0]);
            } else {
                v0 = cC * (blk - s_k)[0];
                if (k >= 2) v0 = rys_fmadd_exact(mb10[k - 1], (blk - 2 * s_k)[0], v0);
                if (l >= 1) v0 = rys_fmadd_exact(fl_b10, (blk - s_l - s_k)[0], v0);
            }
            blk[0] = v0;

            if (k == 0 && l == 0) {
                vrr_2d_bra_block<false, false>(
                    la, lb, s_j, s_k, s_l, v0, cA, cB, mbp01, zero, zero, blk);
            } else if (k == 0) {
                vrr_2d_bra_block<false, true>(
                    la, lb, s_j, s_k, s_l, v0, cA, cB, mbp01, zero, fl_b00, blk);
            } else if (l == 0) {
                vrr_2d_bra_block<true, false>(
                    la, lb, s_j, s_k, s_l, v0, cA, cB, mbp01, fk_b00, zero, blk);
            } else {
                vrr_2d_bra_block<true, true>(
                    la, lb, s_j, s_k, s_l, v0, cA, cB, mbp01, fk_b00, fl_b00, blk);
            }
        }
    }
}

template <typename VecT = Simd>
inline void build_direct_rys_axis_simd_ph_y_seeded(
    int la, int lb, int lc, int ld,
    const VecT& seed,
    const VecT& c00, const VecT& cp00,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    VecT* __restrict__ buf) noexcept
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) noexcept {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 * seed + c00 * buf[IDX(0, 1)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                VecT(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

template <typename VecT = Simd>
inline void build_direct_rys_axis_simd_ph_y_coplanar_seeded(
    int mmax, int nmax,
    const VecT& seed,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    VecT* __restrict__ buf) noexcept
{
    auto IDX = [&](int lsum, int jsum) noexcept {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    for (int l = 2; l <= nmax; l += 2) {
        buf[IDX(l, 0)] = VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)];
    }
    for (int j = 2; j <= mmax; j += 2) {
        buf[IDX(0, j)] = VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)];
    }
    if (mmax >= 1 && nmax >= 1) {
        buf[IDX(1, 1)] = b00 * seed;
        for (int j = 3; j <= mmax; j += 2) {
            buf[IDX(1, j)] =
                VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                b00 * buf[IDX(0, j - 1)];
        }
    }
    for (int j = 1; j <= mmax; ++j) {
        const VecT vj_b00 = VecT(static_cast<double>(j)) * b00;
        for (int l = 2 + (j & 1); l <= nmax; l += 2) {
            buf[IDX(l, j)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                vj_b00 * buf[IDX(l - 1, j - 1)];
        }
    }
}

}  // namespace libaoint::engine::detail
