// SPDX-License-Identifier: Apache-2.0

#pragma once

// 8-lane double-precision SIMD type (`Vec8d`, native AVX-512F `__m512d` or
// dual-register `2 x Vec4d` fallback), IEEE-accurate 4/8-lane SIMD exponential,
// and 8-lane Boys function evaluator (`boys_func_vec8`).

#include "boys_eval.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__AVX512F__)
#include <immintrin.h>
#define LIBAOINT_HAVE_AVX512 1
#endif

#if defined(LIBAOINT_HAVE_AVX512) && !defined(LIBAOINT_FORCE_PORTABLE_SIMD)
#define LIBAOINT_SIMD_AVX512 1
#endif

#if defined(LIBAOINT_SIMD_AVX512)
#define LIBAOINT_VEC8_ALIGN 64
#else
#define LIBAOINT_VEC8_ALIGN 32
#endif

namespace libaoint::engine {

struct alignas(LIBAOINT_VEC8_ALIGN) Vec8d {
    using value_type = double;
    static constexpr std::size_t size() noexcept { return 8; }

#if defined(LIBAOINT_SIMD_AVX512)
    __m512d v;

    Vec8d() = default;
    Vec8d(double x) noexcept : v(_mm512_set1_pd(x)) {}

    static Vec8d from_raw(__m512d x) noexcept
    {
        Vec8d r;
        r.v = x;
        return r;
    }
    __m512d raw() const noexcept { return v; }

    static Vec8d from_pair(Vec4d lo_part, Vec4d hi_part) noexcept
    {
        return from_raw(
            _mm512_insertf64x4(_mm512_castpd256_pd512(lo_part.raw()), hi_part.raw(), 1));
    }
    Vec4d lo() const noexcept { return Vec4d::from_raw(_mm512_castpd512_pd256(v)); }
    Vec4d hi() const noexcept { return Vec4d::from_raw(_mm512_extractf64x4_pd(v, 1)); }

    static Vec8d broadcast(double x) noexcept { return Vec8d(x); }
    static Vec8d make(double x0, double x1, double x2, double x3,
                      double x4, double x5, double x6, double x7) noexcept
    {
        return from_raw(_mm512_set_pd(x7, x6, x5, x4, x3, x2, x1, x0));
    }
    static Vec8d load(const double* p) noexcept { return from_raw(_mm512_load_pd(p)); }
    static Vec8d loadu(const double* p) noexcept { return from_raw(_mm512_loadu_pd(p)); }
    void store(double* p) const noexcept { _mm512_store_pd(p, v); }
    void storeu(double* p) const noexcept { _mm512_storeu_pd(p, v); }

    Vec8d& operator+=(Vec8d o) noexcept { v = _mm512_add_pd(v, o.v); return *this; }
    Vec8d& operator-=(Vec8d o) noexcept { v = _mm512_sub_pd(v, o.v); return *this; }
    Vec8d& operator*=(Vec8d o) noexcept { v = _mm512_mul_pd(v, o.v); return *this; }
    Vec8d& operator/=(Vec8d o) noexcept { v = _mm512_div_pd(v, o.v); return *this; }

    Vec8d operator-() const noexcept
    {
        return from_raw(_mm512_castsi512_pd(
            _mm512_xor_si512(_mm512_castpd_si512(v),
                             _mm512_castpd_si512(_mm512_set1_pd(-0.0)))));
    }
    Vec8d operator+() const noexcept { return *this; }

    friend Vec8d operator+(Vec8d a, Vec8d b) noexcept { return from_raw(_mm512_add_pd(a.v, b.v)); }
    friend Vec8d operator-(Vec8d a, Vec8d b) noexcept { return from_raw(_mm512_sub_pd(a.v, b.v)); }
    friend Vec8d operator*(Vec8d a, Vec8d b) noexcept { return from_raw(_mm512_mul_pd(a.v, b.v)); }
    friend Vec8d operator/(Vec8d a, Vec8d b) noexcept { return from_raw(_mm512_div_pd(a.v, b.v)); }

#else
    Vec4d lo_v;
    Vec4d hi_v;

    Vec8d() = default;
    Vec8d(double x) noexcept : lo_v(x), hi_v(x) {}

    static Vec8d from_pair(Vec4d lo_part, Vec4d hi_part) noexcept
    {
        Vec8d r;
        r.lo_v = lo_part;
        r.hi_v = hi_part;
        return r;
    }
    Vec4d lo() const noexcept { return lo_v; }
    Vec4d hi() const noexcept { return hi_v; }

    static Vec8d broadcast(double x) noexcept { return Vec8d(x); }
    static Vec8d make(double x0, double x1, double x2, double x3,
                      double x4, double x5, double x6, double x7) noexcept
    {
        return from_pair(Vec4d::make(x0, x1, x2, x3), Vec4d::make(x4, x5, x6, x7));
    }
    static Vec8d load(const double* p) noexcept
    {
        return from_pair(Vec4d::load(p), Vec4d::load(p + 4));
    }
    static Vec8d loadu(const double* p) noexcept
    {
        return from_pair(Vec4d::loadu(p), Vec4d::loadu(p + 4));
    }
    void store(double* p) const noexcept
    {
        lo_v.store(p);
        hi_v.store(p + 4);
    }
    void storeu(double* p) const noexcept
    {
        lo_v.storeu(p);
        hi_v.storeu(p + 4);
    }

    Vec8d& operator+=(Vec8d o) noexcept { lo_v += o.lo_v; hi_v += o.hi_v; return *this; }
    Vec8d& operator-=(Vec8d o) noexcept { lo_v -= o.lo_v; hi_v -= o.hi_v; return *this; }
    Vec8d& operator*=(Vec8d o) noexcept { lo_v *= o.lo_v; hi_v *= o.hi_v; return *this; }
    Vec8d& operator/=(Vec8d o) noexcept { lo_v /= o.lo_v; hi_v /= o.hi_v; return *this; }

    Vec8d operator-() const noexcept { return from_pair(-lo_v, -hi_v); }
    Vec8d operator+() const noexcept { return *this; }

    friend Vec8d operator+(Vec8d a, Vec8d b) noexcept { return from_pair(a.lo_v + b.lo_v, a.hi_v + b.hi_v); }
    friend Vec8d operator-(Vec8d a, Vec8d b) noexcept { return from_pair(a.lo_v - b.lo_v, a.hi_v - b.hi_v); }
    friend Vec8d operator*(Vec8d a, Vec8d b) noexcept { return from_pair(a.lo_v * b.lo_v, a.hi_v * b.hi_v); }
    friend Vec8d operator/(Vec8d a, Vec8d b) noexcept { return from_pair(a.lo_v / b.lo_v, a.hi_v / b.hi_v); }
#endif
};

static_assert(sizeof(Vec8d) == 64);
static_assert(alignof(Vec8d) == LIBAOINT_VEC8_ALIGN);
static_assert(std::is_trivially_copyable_v<Vec8d>);
static_assert(std::is_trivially_default_constructible_v<Vec8d>);
static_assert(std::is_trivially_destructible_v<Vec8d>);

inline Vec8d vec8_fmadd(Vec8d a, Vec8d b, Vec8d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return Vec8d::from_raw(_mm512_fmadd_pd(a.v, b.v, c.v));
#else
    return Vec8d::from_pair(vec4_fmadd(a.lo(), b.lo(), c.lo()),
                            vec4_fmadd(a.hi(), b.hi(), c.hi()));
#endif
}

inline Vec8d vec8_fmsub(Vec8d a, Vec8d b, Vec8d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return Vec8d::from_raw(_mm512_fmsub_pd(a.v, b.v, c.v));
#else
    return Vec8d::from_pair(vec4_fmsub(a.lo(), b.lo(), c.lo()),
                            vec4_fmsub(a.hi(), b.hi(), c.hi()));
#endif
}

inline Vec8d vec8_fnmadd(Vec8d a, Vec8d b, Vec8d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return Vec8d::from_raw(_mm512_fnmadd_pd(a.v, b.v, c.v));
#else
    return Vec8d::from_pair(vec4_fnmadd(a.lo(), b.lo(), c.lo()),
                            vec4_fnmadd(a.hi(), b.hi(), c.hi()));
#endif
}

inline Vec8d vec8_sqrt(Vec8d x) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return Vec8d::from_raw(_mm512_sqrt_pd(x.v));
#else
    return Vec8d::from_pair(vec4_sqrt(x.lo()), vec4_sqrt(x.hi()));
#endif
}

// Deterministic pairwise horizontal sum: ((v0+v1)+(v2+v3)) + ((v4+v5)+(v6+v7)).
inline double hsum(Vec8d x) noexcept
{
    return hsum(x.lo()) + hsum(x.hi());
}

// Reduce 4 Vec8d accumulators to one Vec4d {hsum(v0), hsum(v1), hsum(v2), hsum(v3)}.
inline Vec4d hsum4(Vec8d v0, Vec8d v1, Vec8d v2, Vec8d v3) noexcept
{
    return hsum4(v0.lo(), v1.lo(), v2.lo(), v3.lo()) +
           hsum4(v0.hi(), v1.hi(), v2.hi(), v3.hi());
}

// ---------------------------------------------------------------------------
// IEEE-accurate (< 0.05 ULP) Chebyshev SIMD exponential for Vec4d and Vec8d
// ---------------------------------------------------------------------------
namespace detail_simd512 {

inline constexpr double kExpInvLn2 = 1.442695040888963407359924681001892137427;
inline constexpr double kExpLn2Hi = 0.69314718055966295651160180568695068359375;
inline constexpr double kExpLn2Lo = 2.8235290563031577122588448175013436025525e-13;

alignas(64) inline constexpr double kSimdExpPoly[12] = {
    0.9999999999999999969,
    0.9999999999999999998,
    0.5000000000000018386,
    0.1666666666666668081,
    0.0416666666664880955,
    0.008333333333319600611,
    0.001388888895231477465,
    0.0001984126989004711371,
    0.00002480148548232849242,
    2.755724091857896982e-6,
    2.763263963904102975e-7,
    2.511003760596377771e-8,
};

inline double simd_exp_scalar(double x) noexcept
{
    if (!(x > -745.2)) return std::isnan(x) ? x : 0.0;
    if (x >= 709.782712893384) return std::numeric_limits<double>::infinity();
    const double n_d = std::nearbyint(x * kExpInvLn2);
    const double r = (x - n_d * kExpLn2Hi) - n_d * kExpLn2Lo;
    const auto* c = kSimdExpPoly;
    double p = c[11];
    p = std::fma(p, r, c[10]);
    p = std::fma(p, r, c[9]);
    p = std::fma(p, r, c[8]);
    p = std::fma(p, r, c[7]);
    p = std::fma(p, r, c[6]);
    p = std::fma(p, r, c[5]);
    p = std::fma(p, r, c[4]);
    p = std::fma(p, r, c[3]);
    p = std::fma(p, r, c[2]);
    p = std::fma(p, r, c[1]);
    p = std::fma(p, r, c[0]);

    const std::int64_t n = static_cast<std::int64_t>(n_d);
    const std::int64_t n1 = (n < -1022) ? -1022 : n;
    const std::int64_t n2 = n - n1;
    const std::uint64_t bits1 = static_cast<std::uint64_t>(n1 + 1023) << 52;
    const std::uint64_t bits2 = static_cast<std::uint64_t>(n2 + 1023) << 52;
    double s1 = 0.0, s2 = 0.0;
    std::memcpy(&s1, &bits1, 8);
    std::memcpy(&s2, &bits2, 8);
    return (p * s1) * s2;
}

}  // namespace detail_simd512

inline Vec4d vec4_exp(Vec4d x_v) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    using namespace detail_simd512;
    const __m256d x = x_v.raw();
    const __m256d x_clamped = _mm256_min_pd(_mm256_max_pd(x, _mm256_set1_pd(-745.2)),
                                            _mm256_set1_pd(709.782712893384));
    const __m256d n_d = _mm256_round_pd(
        _mm256_mul_pd(x_clamped, _mm256_set1_pd(kExpInvLn2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = libaoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kExpLn2Hi), x_clamped);
    r = libaoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kExpLn2Lo), r);

    __m256d p = _mm256_set1_pd(kSimdExpPoly[11]);
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[10]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[9]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[8]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[7]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[6]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[5]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[4]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[3]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[2]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[1]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kSimdExpPoly[0]));

    const __m128i n_i32 = _mm256_cvttpd_epi32(n_d);
    const __m256i n_i64 = _mm256_cvtepi32_epi64(n_i32);
    const __m256i min_exp = _mm256_set1_epi64x(-1022);
    const __m256i lt_mask = _mm256_cmpgt_epi64(min_exp, n_i64);
    const __m256i n1 = _mm256_blendv_epi8(n_i64, min_exp, lt_mask);
    const __m256i n2 = _mm256_sub_epi64(n_i64, n1);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256d s1 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n1, bias), 52));
    const __m256d s2 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n2, bias), 52));
    const __m256d underflow_mask = _mm256_cmp_pd(x, _mm256_set1_pd(-745.2), _CMP_GT_OQ);
    return Vec4d::from_raw(
        _mm256_and_pd(_mm256_mul_pd(_mm256_mul_pd(p, s1), s2), underflow_mask));
#else
    alignas(32) double xv[4], out[4];
    x_v.store(xv);
    for (int i = 0; i < 4; ++i) out[i] = detail_simd512::simd_exp_scalar(xv[i]);
    return Vec4d::load(out);
#endif
}

inline Vec8d vec8_exp(Vec8d x_v) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    using namespace detail_simd512;
    const __m512d x = x_v.raw();
    const __mmask8 keep_mask = _mm512_cmp_pd_mask(x, _mm512_set1_pd(-745.2), _CMP_GT_OQ);
    const __m512d x_clamped = _mm512_max_pd(x, _mm512_set1_pd(-745.2));
    const __m512d n_d = _mm512_roundscale_pd(
        _mm512_mul_pd(x_clamped, _mm512_set1_pd(kExpInvLn2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(n_d, _mm512_set1_pd(kExpLn2Hi), x_clamped);
    r = _mm512_fnmadd_pd(n_d, _mm512_set1_pd(kExpLn2Lo), r);

    __m512d p = _mm512_set1_pd(kSimdExpPoly[11]);
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[10]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[9]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[8]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[7]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[6]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[5]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[4]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[3]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[2]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[1]));
    p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kSimdExpPoly[0]));

    return Vec8d::from_raw(_mm512_maskz_scalef_pd(keep_mask, p, n_d));
#else
    return Vec8d::from_pair(vec4_exp(x_v.lo()), vec4_exp(x_v.hi()));
#endif
}

// ---------------------------------------------------------------------------
// 8-lane SIMD Boys function F_m(T) for m = 0..max_m (max_m <= kBoysMaxM)
// ---------------------------------------------------------------------------
inline void boys_func_vec8(Vec8d T_v, int max_m, Vec8d* __restrict__ F_out) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    const __m512d Tv = T_v.raw();
    const __m512d v_tmax = _mm512_set1_pd(kBoysTMax);
    const __mmask8 ge_min = _mm512_cmp_pd_mask(Tv, _mm512_set1_pd(1.0e-15), _CMP_GE_OQ);
    const __mmask8 lt_max = _mm512_cmp_pd_mask(Tv, v_tmax, _CMP_LT_OQ);
    if ((ge_min & lt_max) == 0xFF) [[likely]] {
        const __m512d scaled = _mm512_mul_pd(Tv, _mm512_set1_pd(kBoysInvDelta));
        const __m256i ig_i32 = _mm512_cvttpd_epi32(scaled);
        const __m512d tv = _mm512_sub_pd(scaled, _mm512_cvtepi32_pd(ig_i32));
        alignas(32) int ig[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(ig), ig_i32);

        const auto& r0 = boys_grid_cheb[ig[0]];
        const auto& r1 = boys_grid_cheb[ig[1]];
        const auto& r2 = boys_grid_cheb[ig[2]];
        const auto& r3 = boys_grid_cheb[ig[3]];
        const auto& r4 = boys_grid_cheb[ig[4]];
        const auto& r5 = boys_grid_cheb[ig[5]];
        const auto& r6 = boys_grid_cheb[ig[6]];
        const auto& r7 = boys_grid_cheb[ig[7]];

        auto load_pair_8 = [](const double* p0, const double* p1, const double* p2,
                              const double* p3, const double* p4, const double* p5,
                              const double* p6, const double* p7, int off,
                              __m512d& c_even, __m512d& c_odd) noexcept {
            const __m256d lo_02 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_loadu_pd(p0 + off)), _mm_loadu_pd(p2 + off), 1);
            const __m256d lo_13 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_loadu_pd(p1 + off)), _mm_loadu_pd(p3 + off), 1);
            const __m256d hi_46 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_loadu_pd(p4 + off)), _mm_loadu_pd(p6 + off), 1);
            const __m256d hi_57 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_loadu_pd(p5 + off)), _mm_loadu_pd(p7 + off), 1);
            const __m512d a_even = _mm512_insertf64x4(_mm512_castpd256_pd512(lo_02), hi_46, 1);
            const __m512d a_odd  = _mm512_insertf64x4(_mm512_castpd256_pd512(lo_13), hi_57, 1);
            c_even = _mm512_unpacklo_pd(a_even, a_odd);
            c_odd  = _mm512_unpackhi_pd(a_even, a_odd);
        };

        for (int m = 0; m <= max_m; ++m) {
            const double *p0 = r0[m], *p1 = r1[m], *p2 = r2[m], *p3 = r3[m];
            const double *p4 = r4[m], *p5 = r5[m], *p6 = r6[m], *p7 = r7[m];
            __m512d c0, c1, c2, c3, c4, c5, c6, c7;
            load_pair_8(p0, p1, p2, p3, p4, p5, p6, p7, 6, c6, c7);
            load_pair_8(p0, p1, p2, p3, p4, p5, p6, p7, 4, c4, c5);
            load_pair_8(p0, p1, p2, p3, p4, p5, p6, p7, 2, c2, c3);
            load_pair_8(p0, p1, p2, p3, p4, p5, p6, p7, 0, c0, c1);

            __m512d s = _mm512_fmadd_pd(tv, c7, c6);
            s = _mm512_fmadd_pd(tv, s, c5);
            s = _mm512_fmadd_pd(tv, s, c4);
            s = _mm512_fmadd_pd(tv, s, c3);
            s = _mm512_fmadd_pd(tv, s, c2);
            s = _mm512_fmadd_pd(tv, s, c1);
            F_out[m] = Vec8d::from_raw(_mm512_fmadd_pd(tv, s, c0));
        }
        return;
    }
    if (_mm512_cmp_pd_mask(Tv, v_tmax, _CMP_GE_OQ) == 0xFF) {
        const __m512d invT = _mm512_div_pd(_mm512_set1_pd(1.0), Tv);
        const __m512d inv2T = _mm512_mul_pd(_mm512_set1_pd(0.5), invT);
        __m512d fm = _mm512_mul_pd(
            _mm512_set1_pd(0.5), _mm512_sqrt_pd(_mm512_mul_pd(_mm512_set1_pd(kPi), invT)));
        F_out[0] = Vec8d::from_raw(fm);
        for (int m = 0; m < max_m; ++m) {
            fm = _mm512_mul_pd(
                fm, _mm512_mul_pd(_mm512_set1_pd(static_cast<double>(2 * m + 1)), inv2T));
            F_out[m + 1] = Vec8d::from_raw(fm);
        }
        return;
    }
#endif
    Vec4d F_lo[kBoysMaxM + 1];
    Vec4d F_hi[kBoysMaxM + 1];
    boys_func_vec4(T_v.lo(), max_m, F_lo);
    boys_func_vec4(T_v.hi(), max_m, F_hi);
    for (int m = 0; m <= max_m; ++m) {
        F_out[m] = Vec8d::from_pair(F_lo[m], F_hi[m]);
    }
}

}  // namespace libaoint::engine
