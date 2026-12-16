// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helpers shared across rys_direct.cpp, rys_df_3center.cpp, and
// rys_direct_deriv.cpp:
//   - HRR-free 3-index and 4-index Obara-Saika SIMD VRR builders
//   - Pre-normalized RSH / general-kernel Rys root & weight builders
//   - Shared 8-ket (Vec8d), 4-ket (Vec4d), and 1-ket (4-root Vec4d) group packers

#include "boys_exact_simd.hpp"
#include "engine_types.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "simd.hpp"
#include "simd512.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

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

inline void rotate_point_to_ph(
    const PhRotation& ph,
    const double origin[3],
    const double point[3],
    double out[3]) noexcept
{
    const double dx = point[0] - origin[0];
    const double dy = point[1] - origin[1];
    const double dz = point[2] - origin[2];
    out[0] = ph.rot[0][0] * dx + ph.rot[0][1] * dy + ph.rot[0][2] * dz;
    out[1] = ph.rot[1][0] * dx + ph.rot[1][1] * dy + ph.rot[1][2] * dz;
    out[2] = ph.rot[2][0] * dx + ph.rot[2][1] * dy + ph.rot[2][2] * dz;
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
// Templated 1D and 2D Bra VRR row helpers eliminating the 14 `(HasK, HasL)`
// copy-pasted inner loops while preserving identical FMA instruction schedules.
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

// 3-index HRR-free Obara-Saika VRR for (l in 0..ld, k in 0..lc, jsum in 0..mmax)
// when bra centres coincide along the axis (AB == 0 or la == 0).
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

// 4-center HRR-free Obara-Saika VRR building I(l, k, j, i) directly into the
// compact [ld + 1][lc + 1][lb + 1][la + 1] layout without horizontal-transfer
// subtraction.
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

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_first[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    PhRotation ph{};
};

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
}

struct DirectRysScratch {
    std::vector<DirectRysPreparedPair> bra;
    std::vector<DirectRysPreparedPair> ket;
    std::vector<Simd> axis_x;
    std::vector<Simd> axis_y;
    std::vector<Simd> axis_z;
    std::vector<Vec8d> axis_x8;
    std::vector<Vec8d> axis_y8;
    std::vector<Vec8d> axis_z8;
    std::vector<Simd> rep_v;
    std::vector<double> rep;
    std::vector<double> rotated;
    std::vector<double> batch_out;
    std::vector<double> cyl_k1;
    std::vector<double> cyl_k2;
    std::vector<double> cyl_rot_pure;
};

DirectRysScratch& direct_rys_scratch();

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double first_minus_second[3],
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    if (dst_pairs.size() < static_cast<std::size_t>(n_src_pairs)) {
        dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    }
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        const double inv_zeta = src.pair.inv_zeta;
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 * inv_zeta;
        dst.pref = src.coef * src.pair.exp_scale * inv_zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        const double w1 = src.ex1 * inv_zeta;
        const double w2 = src.ex2 * inv_zeta;
        for (int k = 0; k < 3; ++k) {
            dst.minus_first[k] = -w2 * first_minus_second[k];
            dst.minus_second[k] = w1 * first_minus_second[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Pre-normalized RSH / general-kernel Rys quadrature root & weight builders.
// ---------------------------------------------------------------------------
struct RysOpConfig {
    const TwoBodyKernel* kernel = nullptr;
    NormalizedRshOp rsh{};

    static RysOpConfig from_quartet_config(const QuartetConfig& cfg) noexcept
    {
        RysOpConfig op{};
        op.kernel = cfg.kernel;
        if (cfg.kernel == nullptr) op.rsh = NormalizedRshOp::from_config(cfg);
        return op;
    }

    static RysOpConfig from_rsh(double full_scale, double erf_scale, double omega) noexcept
    {
        RysOpConfig op{};
        op.rsh = NormalizedRshOp::from_scales(full_scale, erf_scale, omega);
        return op;
    }
};

inline int fill_rys_rsh_roots(
    int nroots, double T, double rho, double base_pref,
    const NormalizedRshOp& rsh,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (rsh.has_full) {
        rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
        const double fp = rsh.full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
        const double lp = rsh.erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

inline bool is_1root_per_term_rys_kernel(const TwoBodyKernel* kernel) noexcept
{
    if (kernel == nullptr || kernel->terms.empty()) return false;
    for (const KernelTerm& term : kernel->terms) {
        if (term.coef == 0.0) continue;
        if (term.kind == KernelKind::gaussian) {
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return false;
        } else if (term.kind != KernelKind::delta) {
            return false;
        }
    }
    return true;
}

inline int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair = false) noexcept
{
    if (invalid_unit_pair || nroots <= 0 || nroots > rys::N_RYS_MAX) return -1;
    if (config.kernel == nullptr) {
        const NormalizedRshOp rsh = NormalizedRshOp::from_config(config);
        return (rsh.has_full ? nroots : 0) + (rsh.has_lr ? nroots : 0);
    }
    int total = 0;
    for (const KernelTerm& term : config.kernel->terms) {
        if (term.coef == 0.0) continue;
        switch (term.kind) {
        case KernelKind::coulomb:
            total += nroots;
            break;
        case KernelKind::erf_coulomb:
            if (std::isnan(term.param)) return -1;
            if (term.param * term.param > 0.0) total += nroots;
            break;
        case KernelKind::gaussian:
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return -1;
            total += 1;
            break;
        case KernelKind::delta:
            total += 1;
            break;
        case KernelKind::gaussian_coulomb:
            if (!(term.param >= 0.0) || !std::isfinite(term.param)) return -1;
            total += nroots;
            break;
        default:
            return -1;
        }
        if (total > 2 * rys::N_RYS_MAX) return -1;
    }
    return total;
}

inline int fill_rys_op_roots(
    int nroots, double T, double rho, double base_pref,
    const RysOpConfig& op,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    if (op.kernel == nullptr) [[likely]] {
        return fill_rys_rsh_roots(nroots, T, rho, base_pref, op.rsh, t2_out, prefW_out);
    }
    constexpr double kHalfSqrtPi = 0.886226925452758013649083741670572591399;
    int total = 0;
    for (const KernelTerm& term : op.kernel->terms) {
        const double c = term.coef;
        if (c == 0.0) continue;
        switch (term.kind) {
        case KernelKind::coulomb: {
            rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
            const double fp = c * base_pref;
            for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
            total += nroots;
            break;
        }
        case KernelKind::erf_coulomb: {
            const double w2 = term.param * term.param;
            if (!(w2 > 0.0)) break;
            const double sign = (term.param < 0.0) ? -c : c;
            if (!std::isfinite(w2)) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double fp = sign * base_pref;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
                total += nroots;
                break;
            }
            const double theta2 = w2 / (w2 + rho);
            rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
            const double lp = sign * std::sqrt(theta2) * base_pref;
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] *= theta2;
                prefW_out[total + r] *= lp;
            }
            total += nroots;
            break;
        }
        case KernelKind::gaussian: {
            if (term.param == 0.0) {
                t2_out[total] = 0.0;
                prefW_out[total] = base_pref * (c * kHalfSqrtPi / std::sqrt(rho));
                total += 1;
                break;
            }
            const double sum = rho + term.param;
            const double inv_sum = 1.0 / sum;
            const double x = term.param * inv_sum;
            t2_out[total] = x;
            prefW_out[total] = base_pref * (c * kHalfSqrtPi * rho * inv_sum *
                                            std::sqrt(inv_sum) *
                                            fast_exp_scalar(-T * x));
            total += 1;
            break;
        }
        case KernelKind::delta: {
            t2_out[total] = 1.0;
            prefW_out[total] = base_pref * (c * rho * (0.5 / kPi) * fast_exp_scalar(-T));
            total += 1;
            break;
        }
        case KernelKind::gaussian_coulomb: {
            if (term.param == 0.0) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double gp = base_pref * c;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= gp;
                total += nroots;
                break;
            }
            const double sum = rho + term.param;
            const double inv_sum = 1.0 / sum;
            const double x = term.param * inv_sum;
            const double y = rho * inv_sum;
            rys::roots_weights(nroots, y * T, t2_out + total, prefW_out + total);
            const double gp = base_pref * (c * y * fast_exp_scalar(-T * x));
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] = x + y * t2_out[total + r];
                prefW_out[total + r] *= gp;
            }
            total += nroots;
            break;
        }
        default:
            break;
        }
    }
    return total;
}

inline int pad_rys_root_batches4(
    int total,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
}

// ---------------------------------------------------------------------------
// Shared 8-ket (Vec8d), 4-ket (Vec4d), and 1-ket (4-root Vec4d) group packers.
// ---------------------------------------------------------------------------
template <typename VecT>
struct RysKetGroupParams {
    VecT ex41h;
    VecT k_half_inv;
    VecT b10t;
    VecT bp01t;
    VecT k_m1[3];
    VecT k_m2[3];
    VecT c[3];
    VecT cp[3];
    VecT two_a[4];
};

template <bool NeedTwoA, int Width>
inline void prepare_rys_ket_group_n(
    const DirectRysPreparedPair& bp,
    const DirectRysPreparedPair* ket_group,
    int nroots,
    const RysOpConfig& op,
    RysKetGroupParams<std::conditional_t<Width == 8, Vec8d, Simd>>& out,
    double (&t2_lane)[Width][2 * rys::N_RYS_MAX],
    double (&prefW_lane)[Width][2 * rys::N_RYS_MAX]) noexcept
{
    using VecT = std::conditional_t<Width == 8, Vec8d, Simd>;
    alignas(64) double ex41h_l[Width], k_hinv_l[Width], b10t_l[Width], bp01t_l[Width];
    alignas(64) double km1_l[3][Width], km2_l[3][Width];
    alignas(64) double c_l[3][Width], cp_l[3][Width];
    alignas(64) double k_2ex1[Width], k_2ex2[Width];

    for (int lane = 0; lane < Width; ++lane) {
        const auto& kp = ket_group[lane];
        const double pqx = bp.center[0] - kp.center[0];
        const double pqy = bp.center[1] - kp.center[1];
        const double pqz = bp.center[2] - kp.center[2];
        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
        const double rho = bp.zeta * kp.zeta * ex41;
        const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
        const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

        fill_rys_op_roots(nroots, T, rho, base_pref, op, t2_lane[lane], prefW_lane[lane]);

        ex41h_l[lane] = 0.5 * ex41;
        k_hinv_l[lane] = kp.half_inv;
        b10t_l[lane] = bp.zeta * kp.half_inv * ex41;
        bp01t_l[lane] = kp.zeta * bp.half_inv * ex41;
        for (int k = 0; k < 3; ++k) {
            km1_l[k][lane] = kp.minus_first[k];
            km2_l[k][lane] = kp.minus_second[k];
        }
        c_l[0][lane] = bp.zeta * pqx * ex41;
        c_l[1][lane] = bp.zeta * pqy * ex41;
        c_l[2][lane] = bp.zeta * pqz * ex41;
        cp_l[0][lane] = kp.zeta * pqx * ex41;
        cp_l[1][lane] = kp.zeta * pqy * ex41;
        cp_l[2][lane] = kp.zeta * pqz * ex41;
        if constexpr (NeedTwoA) {
            k_2ex1[lane] = 2.0 * kp.ex1;
            k_2ex2[lane] = 2.0 * kp.ex2;
        }
    }

    out.ex41h = VecT::load(ex41h_l);
    out.k_half_inv = VecT::load(k_hinv_l);
    out.b10t = VecT::load(b10t_l);
    out.bp01t = VecT::load(bp01t_l);
    for (int k = 0; k < 3; ++k) {
        out.k_m1[k] = VecT::load(km1_l[k]);
        out.k_m2[k] = VecT::load(km2_l[k]);
        out.c[k] = VecT::load(c_l[k]);
        out.cp[k] = VecT::load(cp_l[k]);
    }
    if constexpr (NeedTwoA) {
        out.two_a[0] = VecT(2.0 * bp.ex1);
        out.two_a[1] = VecT(2.0 * bp.ex2);
        out.two_a[2] = VecT::load(k_2ex1);
        out.two_a[3] = VecT::load(k_2ex2);
    }
}

template <bool NeedTwoA>
inline int prepare_rys_ket_group1(
    const DirectRysPreparedPair& bp,
    const DirectRysPreparedPair& kp,
    int nroots,
    const RysOpConfig& op,
    RysKetGroupParams<Simd>& out,
    double (&all_t2)[2 * rys::N_RYS_MAX + 4],
    double (&all_prefW)[2 * rys::N_RYS_MAX + 4]) noexcept
{
    const double pq[3] = {
        bp.center[0] - kp.center[0],
        bp.center[1] - kp.center[1],
        bp.center[2] - kp.center[2],
    };
    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
    const double rho = bp.zeta * kp.zeta * ex41;
    const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);

    const int total = fill_rys_op_roots(nroots, T, rho, base_pref, op, all_t2, all_prefW);
    const int nbatches = pad_rys_root_batches4(total, all_t2, all_prefW);

    out.ex41h = Simd(0.5 * ex41);
    out.k_half_inv = Simd(kp.half_inv);
    out.b10t = Simd(bp.zeta * kp.half_inv * ex41);
    out.bp01t = Simd(kp.zeta * bp.half_inv * ex41);
    for (int k = 0; k < 3; ++k) {
        out.k_m1[k] = Simd(kp.minus_first[k]);
        out.k_m2[k] = Simd(kp.minus_second[k]);
        out.c[k] = Simd(bp.zeta * pq[k] * ex41);
        out.cp[k] = Simd(kp.zeta * pq[k] * ex41);
    }
    if constexpr (NeedTwoA) {
        out.two_a[0] = Simd(2.0 * bp.ex1);
        out.two_a[1] = Simd(2.0 * bp.ex2);
        out.two_a[2] = Simd(2.0 * kp.ex1);
        out.two_a[3] = Simd(2.0 * kp.ex2);
    }
    return nbatches;
}

inline std::span<const RysPairWork> get_or_build_rys_pairs_fast(
    const md_eri::Shell& s0,
    const md_eri::Shell& s1,
    double precision,
    RysPairWork* unit_stk,
    std::size_t unit_stk_cap,
    std::vector<RysPairWork>& unit_heap)
{
    const bool u0 = is_unit_shell(s0);
    const bool u1 = is_unit_shell(s1);
    if (u0 && u1) return {};
    if (u0 || u1) {
        const md_eri::Shell& rs = u0 ? s1 : s0;
        const std::size_t np = rs.primitives.size();
        RysPairWork* dst = unit_stk;
        if (np > unit_stk_cap) {
            if (unit_heap.size() < np) unit_heap.resize(np);
            dst = unit_heap.data();
        }
        std::size_t cnt = 0;
        for (std::size_t p = 0; p < np; ++p) {
            const auto& pr = rs.primitives[p];
            if (!(pr.exponent > 0.0) || !(std::abs(pr.coefficient) >= precision)) continue;
            RysPairWork& w = dst[cnt++];
            w.coef = pr.coefficient;
            w.ex1 = u0 ? 0.0 : pr.exponent;
            w.ex2 = u0 ? pr.exponent : 0.0;
            w.pair.zeta = pr.exponent;
            w.pair.inv_zeta =
                (np == 1u && rs.single_prim_inv_exp > 0.0) ? rs.single_prim_inv_exp
                                                           : (1.0 / pr.exponent);
            w.pair.exp_scale = 1.0;
            w.pair.center[0] = rs.center[0];
            w.pair.center[1] = rs.center[1];
            w.pair.center[2] = rs.center[2];
        }
        return {dst, cnt};
    }
    return rys_pool(s0, s1, precision);
}

inline constexpr int kRysMaxPairCart = ncart(kGeneralMaxL) * ncart(kGeneralMaxL);  // 2025

struct BraRepPlan {
    int la = 0, lb = 0;
    int na = 0, nb = 0, nAB = 0;
    int mmax = 0, nRepAB = 0;
    std::vector<int> rep_of_ab;
    std::vector<unsigned char> bra_y_odd;
    std::vector<unsigned short> bra_x;
    std::vector<unsigned short> bra_xsum;
    std::vector<unsigned short> bra_y;
    std::vector<unsigned short> bra_ysum;
    std::vector<unsigned short> bra_z;
};

struct KetRepPlan {
    int lc = 0, ld = 0;
    int nc = 0, nd = 0, nCD = 0;
    int nmax = 0, nRepCD = 0, nRepCD_even_y = 0;
    bool cd_y_partitioned = false;
    std::vector<int> rep_of_cd;
    std::vector<unsigned short> kx_2d;
    std::vector<unsigned short> kx_sum;
    std::vector<unsigned short> ky_2d;
    std::vector<unsigned short> ky_sum;
    std::vector<unsigned short> kz_2d;
};

const BraRepPlan& get_bra_rep_plan(int la, int lb, bool reduce_xy, bool reduce_z);
const KetRepPlan& get_ket_rep_plan(
    int lc, int ld, int cd_reduce_mode, bool reduce_z, bool ab_reduce_xy);

struct QuartetRepView {
    const BraRepPlan& bra;
    const KetRepPlan& ket;
    unsigned short ket_x_off[kRysMaxPairCart];
    unsigned short ket_y_off[kRysMaxPairCart];
    unsigned short ket_z_off[kRysMaxPairCart];

    QuartetRepView(const BraRepPlan& b, const KetRepPlan& k, bool ph_frame, bool cd_zero_x) noexcept
        : bra(b), ket(k)
    {
        const auto ab_s = static_cast<unsigned short>((b.lb + 1) * (b.la + 1));
        const auto ph_s = static_cast<unsigned short>(b.mmax + 1);
        const int nRepCD = k.nRepCD;
        if (ph_frame) {
            const unsigned short* kx = cd_zero_x ? k.kx_sum.data() : k.kx_2d.data();
            const unsigned short* ky = k.ky_sum.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ph_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ph_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        } else {
            const unsigned short* kx = k.kx_2d.data();
            const unsigned short* ky = k.ky_2d.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ab_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ab_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        }
    }
};

void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    bool reduce_ab_z,
    int cd_reduce_mode,
    bool reduce_cd_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    DirectRysScratch& scr,
    double* __restrict__ global_acc,
    int batch_count = 1);

inline void expand_compact_rys_representatives(
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf) noexcept
{
    const bool cd_identity = (!kplan.cd_y_partitioned && kplan.nRepCD >= kplan.nCD);
    if (bplan.nRepAB >= bplan.nAB && cd_identity) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(bplan.nAB) * kplan.nCD * sizeof(double));
        }
        return;
    }
    if (cd_identity) {
        for (int ab = 0; ab < bplan.nAB; ++ab) {
            const int rab = bplan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * kplan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * kplan.nCD,
                static_cast<std::size_t>(kplan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < bplan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(bplan.rep_of_ab[static_cast<std::size_t>(ab)]) * kplan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * kplan.nCD;
        for (int cd = 0; cd < kplan.nCD; ++cd) {
            drow[cd] = srow[kplan.rep_of_cd[static_cast<std::size_t>(cd)]];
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

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    for (int k = 0; k < 3; ++k) frame.rotate_origin[k] = A[k];
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

}  // namespace libaoint::engine::detail
