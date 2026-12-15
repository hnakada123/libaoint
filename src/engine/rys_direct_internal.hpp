// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helpers shared strictly between rys_direct.cpp and rys_direct_deriv.cpp.

#include "engine_types.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "simd.hpp"
#include "simd512.hpp"
#include "two_body_core.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace libaoint::engine::detail {

using Lxyz = md_eri::AngularIndex;

inline constexpr Lxyz kCartComps[20] = {
    {0, 0, 0},                                                              // s (offset 0)
    {1, 0, 0}, {0, 1, 0}, {0, 0, 1},                                        // p (offset 1)
    {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2},       // d (offset 4)
    {3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1}, {1, 0, 2},       // f (offset 10)
    {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}
};
inline constexpr int kCartOffset[4] = {0, 1, 4, 10};

inline const Lxyz& cart_component(int l, int idx)
{
    if (l <= 3) {
        return kCartComps[kCartOffset[l] + idx];
    }
    return md_eri::cartesian_components(l)[static_cast<std::size_t>(idx)];
}

inline int direct_rys_axis_index(int lc, int lb, int la,
                                 int l, int k, int j, int i) noexcept
{
    return (((l * (lc + 1) + k) * (lb + 1) + j) * (la + 1) + i);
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

// 3-index HRR-free Obara-Saika VRR for (l in 0..ld, k in 0..lc, jsum in 0..mmax)
// when bra centres coincide along the axis (AB == 0 or la == 0).  Used directly
// for the PH-frame X axis (where AB_x == 0 always) and as the coincident-bra
// specialization of `build_direct_rys_axis_simd_seeded`.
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

    if (cd_coord == 0.0 || lc == 0) {
        const int nmax = lc + ld;
        VecT V[(kMaxAxisSum + 1) * (kMaxAxisSum + 1)];
        VecT* __restrict__ target = (lc == 0) ? out : V;

        VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisSum + 1];
        mb10[0] = VecT(0.0);
        mb00[0] = VecT(0.0);
        for (int n = 1; n <= nmax; ++n) {
            mb10[n] = mb10[n - 1] + b10;
            mb00[n] = mb00[n - 1] + b00;
        }
        mbp01[0] = VecT(0.0);
        for (int m = 1; m <= mmax; ++m) mbp01[m] = mbp01[m - 1] + bp01;

        target[0] = seed;
        if (mmax >= 1) {
            VecT v_jm2 = seed;
            VecT v_jm1 = cB * seed;
            target[1] = v_jm1;
            for (int j = 2; j <= mmax; ++j) {
                const VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                target[j] = v;
                v_jm2 = v_jm1;
                v_jm1 = v;
            }
        }
        for (int l = 1; l <= nmax; ++l) {
            VecT* __restrict__ row = target + l * stride;
            const VecT* __restrict__ row_lm1 = row - stride;
            VecT v0 = cD * row_lm1[0];
            if (l >= 2) {
                v0 = rys_fmadd_exact(mb10[l - 1], (row - 2 * stride)[0], v0);
            }
            row[0] = v0;
            if (mmax >= 1) {
                const VecT fl_b00 = mb00[l];
                VecT v_jm2 = v0;
                VecT v_jm1 = rys_fmadd_exact(cB, v0, fl_b00 * row_lm1[0]);
                row[1] = v_jm1;
                for (int j = 2; j <= mmax; ++j) {
                    VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                    v = rys_fmadd_exact(fl_b00, row_lm1[j - 1], v);
                    row[j] = v;
                    v_jm2 = v_jm1;
                    v_jm1 = v;
                }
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

    const int max_kl = (lc > ld) ? lc : ld;
    VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisSum + 1];
    mb10[0] = VecT(0.0);
    mb00[0] = VecT(0.0);
    for (int n = 1; n <= max_kl; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = VecT(0.0);
    for (int m = 1; m <= mmax; ++m) mbp01[m] = mbp01[m - 1] + bp01;

    for (int l = 0; l <= ld; ++l) {
        const VecT fl_b10 = mb10[l];
        const VecT fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            VecT* __restrict__ row = out + l * s_l + k * stride;
            VecT v0;
            if (k == 0) {
                if (l == 0) {
                    v0 = seed;
                } else if (l == 1) {
                    v0 = cD * (row - s_l)[0];
                } else {
                    v0 = rys_fmadd_exact(cD, (row - s_l)[0], mb10[l - 1] * (row - 2 * s_l)[0]);
                }
            } else {
                v0 = cC * (row - stride)[0];
                if (k >= 2) v0 = rys_fmadd_exact(mb10[k - 1], (row - 2 * stride)[0], v0);
                if (l >= 1) v0 = rys_fmadd_exact(fl_b10, (row - s_l - stride)[0], v0);
            }
            row[0] = v0;
            if (mmax == 0) continue;

            VecT v_jm2 = v0;
            VecT v_jm1 = cB * v0;
            if (k == 0 && l == 0) {
                row[1] = v_jm1;
                for (int j = 2; j <= mmax; ++j) {
                    const VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                    row[j] = v;
                    v_jm2 = v_jm1;
                    v_jm1 = v;
                }
            } else if (k == 0) {
                const VecT* __restrict__ row_lm1 = row - s_l;
                v_jm1 = rys_fmadd_exact(fl_b00, row_lm1[0], v_jm1);
                row[1] = v_jm1;
                for (int j = 2; j <= mmax; ++j) {
                    VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                    v = rys_fmadd_exact(fl_b00, row_lm1[j - 1], v);
                    row[j] = v;
                    v_jm2 = v_jm1;
                    v_jm1 = v;
                }
            } else if (l == 0) {
                const VecT fk_b00 = mb00[k];
                const VecT* __restrict__ row_km1 = row - stride;
                v_jm1 = rys_fmadd_exact(fk_b00, row_km1[0], v_jm1);
                row[1] = v_jm1;
                for (int j = 2; j <= mmax; ++j) {
                    VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                    v = rys_fmadd_exact(fk_b00, row_km1[j - 1], v);
                    row[j] = v;
                    v_jm2 = v_jm1;
                    v_jm1 = v;
                }
            } else {
                const VecT fk_b00 = mb00[k];
                const VecT* __restrict__ row_km1 = row - stride;
                const VecT* __restrict__ row_lm1 = row - s_l;
                v_jm1 = rys_fmadd_exact(
                    fk_b00, row_km1[0], rys_fmadd_exact(fl_b00, row_lm1[0], v_jm1));
                row[1] = v_jm1;
                for (int j = 2; j <= mmax; ++j) {
                    VecT v = rys_fmadd_exact(cB, v_jm1, mbp01[j - 1] * v_jm2);
                    v = rys_fmadd_exact(fk_b00, row_km1[j - 1], v);
                    v = rys_fmadd_exact(fl_b00, row_lm1[j - 1], v);
                    row[j] = v;
                    v_jm2 = v_jm1;
                    v_jm1 = v;
                }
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
                    for (int i = 0; i <= la; ++i) {
                        drow[i] = wrow[j + i];
                    }
                }
            }
        }
        return;
    }

    if (zero_kl) {
        const int nmax = lc + ld;
        VecT W[(kMaxAxisSum + 1) * (kMaxAxisL + 1) * (kMaxAxisL + 1)];
        VecT* __restrict__ target = (lc == 0) ? buf : W;
        const int w_sl = s_k;

        const int max_ab = (la > lb) ? la : lb;
        VecT mb10[kMaxAxisSum + 1], mb00[kMaxAxisSum + 1], mbp01[kMaxAxisL + 1];
        mb10[0] = VecT(0.0);
        mb00[0] = VecT(0.0);
        for (int n = 1; n <= nmax; ++n) {
            mb10[n] = mb10[n - 1] + b10;
            mb00[n] = mb00[n - 1] + b00;
        }
        mbp01[0] = VecT(0.0);
        for (int m = 1; m <= max_ab; ++m) mbp01[m] = mbp01[m - 1] + bp01;

        for (int l = 0; l <= nmax; ++l) {
            VecT* __restrict__ blk = target + l * w_sl;
            const VecT fl_b00 = mb00[l];

            VecT v0;
            if (l == 0) {
                v0 = seed;
            } else if (l == 1) {
                v0 = cD * (blk - w_sl)[0];
            } else {
                v0 = rys_fmadd_exact(cD, (blk - w_sl)[0], mb10[l - 1] * (blk - 2 * w_sl)[0]);
            }
            blk[0] = v0;
            {
                VecT v_im2 = v0;
                VecT v_im1 = (l == 0)
                    ? (cA * v0)
                    : rys_fmadd_exact(cA, v0, fl_b00 * (blk - w_sl)[0]);
                blk[1] = v_im1;
                if (l == 0) {
                    for (int i = 2; i <= la; ++i) {
                        const VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                } else {
                    const VecT* __restrict__ lm1 = blk - w_sl;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        v = rys_fmadd_exact(fl_b00, lm1[i - 1], v);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            }

            for (int j = 1; j <= lb; ++j) {
                VecT* __restrict__ row = blk + j * s_j;
                const VecT* __restrict__ row_jm1 = row - s_j;
                const VecT fj_bp01 = mbp01[j];
                VecT vj0 = cB * row_jm1[0];
                if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                if (l >= 1) vj0 = rys_fmadd_exact(fl_b00, (row_jm1 - w_sl)[0], vj0);
                row[0] = vj0;

                VecT v_im2 = vj0;
                if (l == 0) {
                    VecT v_im1 = rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]);
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                } else {
                    const VecT* __restrict__ row_lm1 = row - w_sl;
                    VecT v_im1 = rys_fmadd_exact(
                        fl_b00, row_lm1[0], rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]));
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        v = rys_fmadd_exact(fl_b00, row_lm1[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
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

    const int max_ab = (la > lb) ? la : lb;
    const int max_cd = (lc > ld) ? lc : ld;
    VecT mb10[kMaxAxisL + 1], mb00[kMaxAxisL + 1], mbp01[kMaxAxisL + 1];
    mb10[0] = VecT(0.0);
    mb00[0] = VecT(0.0);
    for (int n = 1; n <= max_cd; ++n) {
        mb10[n] = mb10[n - 1] + b10;
        mb00[n] = mb00[n - 1] + b00;
    }
    mbp01[0] = VecT(0.0);
    for (int m = 1; m <= max_ab; ++m) mbp01[m] = mbp01[m - 1] + bp01;

    for (int l = 0; l <= ld; ++l) {
        const VecT fl_b10 = mb10[l];
        const VecT fl_b00 = mb00[l];
        for (int k = 0; k <= lc; ++k) {
            VecT* __restrict__ blk = buf + l * s_l + k * s_k;
            const VecT fk_b00 = mb00[k];

            VecT v0;
            if (k == 0) {
                if (l == 0) {
                    v0 = seed;
                } else if (l == 1) {
                    v0 = cD * (blk - s_l)[0];
                } else {
                    v0 = rys_fmadd_exact(cD, (blk - s_l)[0], mb10[l - 1] * (blk - 2 * s_l)[0]);
                }
            } else {
                v0 = cC * (blk - s_k)[0];
                if (k >= 2) v0 = rys_fmadd_exact(mb10[k - 1], (blk - 2 * s_k)[0], v0);
                if (l >= 1) v0 = rys_fmadd_exact(fl_b10, (blk - s_l - s_k)[0], v0);
            }
            blk[0] = v0;

            {
                VecT v_im2 = v0;
                VecT v_im1 = cA * v0;
                if (k == 0 && l == 0) {
                    blk[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        const VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                } else if (k == 0) {
                    const VecT* __restrict__ lm1 = blk - s_l;
                    v_im1 = rys_fmadd_exact(fl_b00, lm1[0], v_im1);
                    blk[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        v = rys_fmadd_exact(fl_b00, lm1[i - 1], v);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                } else if (l == 0) {
                    const VecT* __restrict__ km1 = blk - s_k;
                    v_im1 = rys_fmadd_exact(fk_b00, km1[0], v_im1);
                    blk[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        v = rys_fmadd_exact(fk_b00, km1[i - 1], v);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                } else {
                    const VecT* __restrict__ km1 = blk - s_k;
                    const VecT* __restrict__ lm1 = blk - s_l;
                    v_im1 = rys_fmadd_exact(
                        fk_b00, km1[0], rys_fmadd_exact(fl_b00, lm1[0], v_im1));
                    blk[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, mbp01[i - 1] * v_im2);
                        v = rys_fmadd_exact(fk_b00, km1[i - 1], v);
                        v = rys_fmadd_exact(fl_b00, lm1[i - 1], v);
                        blk[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            }

            if (k == 0 && l == 0) {
                for (int j = 1; j <= lb; ++j) {
                    VecT* __restrict__ row = blk + j * s_j;
                    const VecT* __restrict__ row_jm1 = row - s_j;
                    const VecT fj_bp01 = mbp01[j];
                    VecT vj0 = cB * row_jm1[0];
                    if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                    row[0] = vj0;

                    VecT v_im2 = vj0;
                    VecT v_im1 = rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]);
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            } else if (k == 0) {
                for (int j = 1; j <= lb; ++j) {
                    VecT* __restrict__ row = blk + j * s_j;
                    const VecT* __restrict__ row_jm1 = row - s_j;
                    const VecT* __restrict__ row_lm1 = row - s_l;
                    const VecT fj_bp01 = mbp01[j];
                    VecT vj0 = cB * row_jm1[0];
                    if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                    vj0 = rys_fmadd_exact(fl_b00, (row_jm1 - s_l)[0], vj0);
                    row[0] = vj0;

                    VecT v_im2 = vj0;
                    VecT v_im1 = rys_fmadd_exact(
                        fl_b00, row_lm1[0], rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]));
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        v = rys_fmadd_exact(fl_b00, row_lm1[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            } else if (l == 0) {
                for (int j = 1; j <= lb; ++j) {
                    VecT* __restrict__ row = blk + j * s_j;
                    const VecT* __restrict__ row_jm1 = row - s_j;
                    const VecT* __restrict__ row_km1 = row - s_k;
                    const VecT fj_bp01 = mbp01[j];
                    VecT vj0 = cB * row_jm1[0];
                    if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                    vj0 = rys_fmadd_exact(fk_b00, (row_jm1 - s_k)[0], vj0);
                    row[0] = vj0;

                    VecT v_im2 = vj0;
                    VecT v_im1 = rys_fmadd_exact(
                        fk_b00, row_km1[0], rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0]));
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        v = rys_fmadd_exact(fk_b00, row_km1[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
            } else {
                for (int j = 1; j <= lb; ++j) {
                    VecT* __restrict__ row = blk + j * s_j;
                    const VecT* __restrict__ row_jm1 = row - s_j;
                    const VecT* __restrict__ row_km1 = row - s_k;
                    const VecT* __restrict__ row_lm1 = row - s_l;
                    const VecT fj_bp01 = mbp01[j];
                    VecT vj0 = cB * row_jm1[0];
                    if (j >= 2) vj0 = rys_fmadd_exact(mbp01[j - 1], (row - 2 * s_j)[0], vj0);
                    vj0 = rys_fmadd_exact(fk_b00, (row_jm1 - s_k)[0], vj0);
                    vj0 = rys_fmadd_exact(fl_b00, (row_jm1 - s_l)[0], vj0);
                    row[0] = vj0;

                    VecT v_im2 = vj0;
                    VecT v_im1 = rys_fmadd_exact(
                        fl_b00, row_lm1[0],
                        rys_fmadd_exact(fk_b00, row_km1[0],
                                        rys_fmadd_exact(cA, vj0, fj_bp01 * row_jm1[0])));
                    row[1] = v_im1;
                    for (int i = 2; i <= la; ++i) {
                        VecT v = rys_fmadd_exact(cA, v_im1, fj_bp01 * row_jm1[i - 1]);
                        v = rys_fmadd_exact(mbp01[i - 1], v_im2, v);
                        v = rys_fmadd_exact(fk_b00, row_km1[i - 1], v);
                        v = rys_fmadd_exact(fl_b00, row_lm1[i - 1], v);
                        row[i] = v;
                        v_im2 = v_im1;
                        v_im1 = v;
                    }
                }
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
    // Scratch buffers for CYL representative -> rotated solid-harmonic unpacking.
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
        const double inv_zeta = 1.0 / src.pair.zeta;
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

// Shared Rys root/weight + range-separated Coulomb (full + erf) builder.
inline int fill_rys_rsh_roots(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (has_full) {
        rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
        const double fp = full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (has_lr) {
        const double theta2 = omega2 / (omega2 + rho);
        rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
        const double lp = erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

// Same as above, zero-padding to a multiple of 4 roots and returning `nbatches`.
inline int fill_rys_rsh_root_batches(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int total = fill_rys_rsh_roots(
        nroots, T, rho, base_pref, has_full, full_scale, has_lr, erf_scale, omega2,
        all_t2, all_prefW);
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
}

// Returns true when `kernel` consists purely of 1-root-per-term separable
// Gaussian / Dirac-delta terms (`cgtg`, `delta`).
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

// Returns exact total Rys roots required by `config` (0 if identically zero,
// or -1 if `config.kernel` is not Rys-representable or exceeds `2 * N_RYS_MAX`).
inline int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair = false) noexcept
{
    if (invalid_unit_pair || nroots <= 0 || nroots > rys::N_RYS_MAX) return -1;
    if (config.kernel == nullptr) {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        const bool has_full = (full_scale != 0.0);
        const bool has_lr = (erf_scale != 0.0 && omega2 > 0.0);
        return (has_full ? nroots : 0) + (has_lr ? nroots : 0);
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
            if (term.param != 0.0) total += nroots;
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

inline int fill_rys_config_roots(
    int nroots, double T, double rho, double base_pref,
    const QuartetConfig& config,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    if (config.kernel == nullptr) [[likely]] {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double eff_omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        const bool has_full = (full_scale != 0.0);
        const bool has_lr = (erf_scale != 0.0 && eff_omega2 > 0.0);
        return fill_rys_rsh_roots(
            nroots, T, rho, base_pref,
            has_full, full_scale, has_lr, erf_scale, eff_omega2,
            t2_out, prefW_out);
    }
    constexpr double kHalfSqrtPi = 0.886226925452758013649083741670572591399;
    int total = 0;
    for (const KernelTerm& term : config.kernel->terms) {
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
            if (term.param == 0.0) break;
            const double w2 = term.param * term.param;
            if (!std::isfinite(w2)) {
                rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
                const double sign = (term.param < 0.0) ? -c : c;
                const double fp = sign * base_pref;
                for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
                total += nroots;
                break;
            }
            const double theta2 = w2 / (w2 + rho);
            rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
            const double sign = (term.param < 0.0) ? -c : c;
            const double lp = sign * std::sqrt(theta2) * base_pref;
            for (int r = 0; r < nroots; ++r) {
                t2_out[total + r] *= theta2;
                prefW_out[total + r] *= lp;
            }
            total += nroots;
            break;
        }
        case KernelKind::gaussian: {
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
            prefW_out[total] =
                base_pref * (c * rho * (0.5 / kPi) * fast_exp_scalar(-T));
            total += 1;
            break;
        }
        case KernelKind::gaussian_coulomb: {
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

inline int fill_rys_config_root_batches(
    int nroots, double T, double rho, double base_pref,
    const QuartetConfig& config,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int total = fill_rys_config_roots(
        nroots, T, rho, base_pref, config, all_t2, all_prefW);
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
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
            w.pair.exp_scale = 1.0;
            w.pair.center[0] = rs.center[0];
            w.pair.center[1] = rs.center[1];
            w.pair.center[2] = rs.center[2];
        }
        return {dst, cnt};
    }
    return rys_pool(s0, s1, precision);
}

}  // namespace libaoint::engine::detail
