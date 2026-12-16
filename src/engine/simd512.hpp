// SPDX-License-Identifier: Apache-2.0

#pragma once

// 8-lane double-precision SIMD type (`Vec8d`, native AVX-512F `__m512d` or
// dual-register `2 x Vec4d` fallback) and IEEE-accurate 8-lane SIMD math
// primitives (`vec8_exp`).
// Kept independent of Boys tables and integral domain types as a pure leaf
// SIMD header; 8-lane Boys evaluators live in `boys_exact_simd.hpp`.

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
    explicit Vec8d(__m512d raw) noexcept : v(raw) {}

    static Vec8d from_raw(__m512d x) noexcept { return Vec8d(x); }
    __m512d raw() const noexcept { return v; }

    static Vec8d from_pair(const Vec4d& lo_part, const Vec4d& hi_part) noexcept
    {
        return Vec8d(
            _mm512_insertf64x4(_mm512_castpd256_pd512(lo_part.raw()), hi_part.raw(), 1));
    }
    Vec4d lo() const noexcept { return Vec4d::from_raw(_mm512_castpd512_pd256(v)); }
    Vec4d hi() const noexcept { return Vec4d::from_raw(_mm512_extractf64x4_pd(v, 1)); }

    static Vec8d broadcast(double x) noexcept { return Vec8d(x); }
    static Vec8d make(double x0, double x1, double x2, double x3,
                      double x4, double x5, double x6, double x7) noexcept
    {
        return Vec8d(_mm512_set_pd(x7, x6, x5, x4, x3, x2, x1, x0));
    }
    static Vec8d load(const double* p) noexcept { return Vec8d(_mm512_load_pd(p)); }
    static Vec8d loadu(const double* p) noexcept { return Vec8d(_mm512_loadu_pd(p)); }
    void store(double* p) const noexcept { _mm512_store_pd(p, v); }
    void storeu(double* p) const noexcept { _mm512_storeu_pd(p, v); }

    Vec8d& operator+=(const Vec8d& o) noexcept { v = _mm512_add_pd(v, o.v); return *this; }
    Vec8d& operator-=(const Vec8d& o) noexcept { v = _mm512_sub_pd(v, o.v); return *this; }
    Vec8d& operator*=(const Vec8d& o) noexcept { v = _mm512_mul_pd(v, o.v); return *this; }
    Vec8d& operator/=(const Vec8d& o) noexcept { v = _mm512_div_pd(v, o.v); return *this; }

    Vec8d operator-() const noexcept
    {
        return Vec8d(_mm512_castsi512_pd(
            _mm512_xor_si512(_mm512_castpd_si512(v),
                             _mm512_castpd_si512(_mm512_set1_pd(-0.0)))));
    }
    Vec8d operator+() const noexcept { return *this; }

    friend Vec8d operator+(const Vec8d& a, const Vec8d& b) noexcept { return Vec8d(_mm512_add_pd(a.v, b.v)); }
    friend Vec8d operator-(const Vec8d& a, const Vec8d& b) noexcept { return Vec8d(_mm512_sub_pd(a.v, b.v)); }
    friend Vec8d operator*(const Vec8d& a, const Vec8d& b) noexcept { return Vec8d(_mm512_mul_pd(a.v, b.v)); }
    friend Vec8d operator/(const Vec8d& a, const Vec8d& b) noexcept { return Vec8d(_mm512_div_pd(a.v, b.v)); }
    friend Vec8d operator+(double a, const Vec8d& b) noexcept { return Vec8d(_mm512_add_pd(_mm512_set1_pd(a), b.v)); }
    friend Vec8d operator+(const Vec8d& a, double b) noexcept { return Vec8d(_mm512_add_pd(a.v, _mm512_set1_pd(b))); }
    friend Vec8d operator-(double a, const Vec8d& b) noexcept { return Vec8d(_mm512_sub_pd(_mm512_set1_pd(a), b.v)); }
    friend Vec8d operator-(const Vec8d& a, double b) noexcept { return Vec8d(_mm512_sub_pd(a.v, _mm512_set1_pd(b))); }
    friend Vec8d operator*(double a, const Vec8d& b) noexcept { return Vec8d(_mm512_mul_pd(_mm512_set1_pd(a), b.v)); }
    friend Vec8d operator*(const Vec8d& a, double b) noexcept { return Vec8d(_mm512_mul_pd(a.v, _mm512_set1_pd(b))); }
    friend Vec8d operator/(double a, const Vec8d& b) noexcept { return Vec8d(_mm512_div_pd(_mm512_set1_pd(a), b.v)); }
    friend Vec8d operator/(const Vec8d& a, double b) noexcept { return Vec8d(_mm512_div_pd(a.v, _mm512_set1_pd(b))); }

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

    Vec8d& operator+=(const Vec8d& o) noexcept { lo_v += o.lo_v; hi_v += o.hi_v; return *this; }
    Vec8d& operator-=(const Vec8d& o) noexcept { lo_v -= o.lo_v; hi_v -= o.hi_v; return *this; }
    Vec8d& operator*=(const Vec8d& o) noexcept { lo_v *= o.lo_v; hi_v *= o.hi_v; return *this; }
    Vec8d& operator/=(const Vec8d& o) noexcept { lo_v /= o.lo_v; hi_v /= o.hi_v; return *this; }

    Vec8d operator-() const noexcept { return from_pair(-lo_v, -hi_v); }
    Vec8d operator+() const noexcept { return *this; }

    friend Vec8d operator+(const Vec8d& a, const Vec8d& b) noexcept { return from_pair(a.lo_v + b.lo_v, a.hi_v + b.hi_v); }
    friend Vec8d operator-(const Vec8d& a, const Vec8d& b) noexcept { return from_pair(a.lo_v - b.lo_v, a.hi_v - b.hi_v); }
    friend Vec8d operator*(const Vec8d& a, const Vec8d& b) noexcept { return from_pair(a.lo_v * b.lo_v, a.hi_v * b.hi_v); }
    friend Vec8d operator/(const Vec8d& a, const Vec8d& b) noexcept { return from_pair(a.lo_v / b.lo_v, a.hi_v / b.hi_v); }
    friend Vec8d operator+(double a, const Vec8d& b) noexcept { return from_pair(a + b.lo_v, a + b.hi_v); }
    friend Vec8d operator+(const Vec8d& a, double b) noexcept { return from_pair(a.lo_v + b, a.hi_v + b); }
    friend Vec8d operator-(double a, const Vec8d& b) noexcept { return from_pair(a - b.lo_v, a - b.hi_v); }
    friend Vec8d operator-(const Vec8d& a, double b) noexcept { return from_pair(a.lo_v - b, a.hi_v - b); }
    friend Vec8d operator*(double a, const Vec8d& b) noexcept { return from_pair(a * b.lo_v, a * b.hi_v); }
    friend Vec8d operator*(const Vec8d& a, double b) noexcept { return from_pair(a.lo_v * b, a.hi_v * b); }
    friend Vec8d operator/(double a, const Vec8d& b) noexcept { return from_pair(a / b.lo_v, a / b.hi_v); }
    friend Vec8d operator/(const Vec8d& a, double b) noexcept { return from_pair(a.lo_v / b, a.hi_v / b); }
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

// ---------------------------------------------------------------------------
// 8-lane IEEE-accurate Chebyshev exponential (`fast_exp_scalar` and `vec4_exp`
// live in `simd.hpp`).
// ---------------------------------------------------------------------------

inline Vec8d vec8_exp(Vec8d x_v) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    using namespace detail_simd_exp;
    const __m512d x = x_v.raw();
    const __m512d v_min = _mm512_set1_pd(-745.2);
    const __m512d v_max = _mm512_set1_pd(709.782712893384);
    const __mmask8 keep_mask = _mm512_cmp_pd_mask(x, v_min, _CMP_GT_OQ);
    const __mmask8 ovf_mask  = _mm512_cmp_pd_mask(x, v_max, _CMP_GT_OQ);
    const __mmask8 nan_mask  = _mm512_cmp_pd_mask(x, x, _CMP_UNORD_Q);
    const __m512d x_clamped = _mm512_min_pd(_mm512_max_pd(x, v_min), v_max);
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

    __m512d res = _mm512_maskz_scalef_pd(keep_mask, p, n_d);
    if ((ovf_mask | nan_mask) != 0) [[unlikely]] {
        res = _mm512_mask_blend_pd(
            ovf_mask, res, _mm512_set1_pd(std::numeric_limits<double>::infinity()));
        res = _mm512_mask_blend_pd(nan_mask, res, x);
    }
    return Vec8d::from_raw(res);
#else
    return Vec8d::from_pair(vec4_exp(x_v.lo()), vec4_exp(x_v.hi()));
#endif
}

inline Vec8d simd_fmadd(Vec8d a, Vec8d b, Vec8d c) noexcept { return vec8_fmadd(a, b, c); }
inline Vec8d simd_fmsub(Vec8d a, Vec8d b, Vec8d c) noexcept { return vec8_fmsub(a, b, c); }
inline Vec8d simd_fnmadd(Vec8d a, Vec8d b, Vec8d c) noexcept { return vec8_fnmadd(a, b, c); }
inline Vec8d simd_sqrt(Vec8d x) noexcept { return vec8_sqrt(x); }
inline Vec8d simd_exp(Vec8d x) noexcept { return vec8_exp(x); }
inline Vec8d simd_exp_compensated(Vec8d hi, Vec8d lo) noexcept
{
    return Vec8d::from_pair(fast_exp_compensated_vec4(hi.lo(), lo.lo()),
                            fast_exp_compensated_vec4(hi.hi(), lo.hi()));
}
inline void simd_store(double* p, Vec8d v) noexcept { v.store(p); }
inline void simd_storeu(double* p, Vec8d v) noexcept { v.storeu(p); }

}  // namespace libaoint::engine
