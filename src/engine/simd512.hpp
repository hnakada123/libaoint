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

inline void boys_func_exact_vec8(Vec8d T_v, int max_m, Vec8d* __restrict__ F_out) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    const __m512d Tv = T_v.raw();
    const __m512d v_tmax = _mm512_set1_pd(kBoysTMax);
    const __mmask8 ge_tmax = _mm512_cmp_pd_mask(Tv, v_tmax, _CMP_GE_OQ);
    const __mmask8 in_mid =
        ge_tmax & _mm512_cmp_pd_mask(Tv, _mm512_set1_pd(kBoysExactMidRangeTMax), _CMP_LT_OQ);
    if (in_mid == 0) [[likely]] {
        boys_func_vec8(T_v, max_m, F_out);
        return;
    }
    if (ge_tmax == 0xFF) {
        const Vec8d invT = Vec8d(1.0) / T_v;
        const Vec8d inv2T = Vec8d(0.5) * invT;
        const Vec8d exp_mT = vec8_exp(-T_v);
        Vec8d fm = Vec8d(0.5) * vec8_sqrt(Vec8d(kPi) * invT);
        F_out[0] = fm;
        for (int m = 0; m < max_m; ++m) {
            fm = vec8_fmsub(Vec8d(static_cast<double>(2 * m + 1)), fm, exp_mT) * inv2T;
            F_out[m + 1] = fm;
        }
        return;
    }
#endif
    Vec4d F_lo[kBoysMaxM + 1];
    Vec4d F_hi[kBoysMaxM + 1];
    boys_func_exact_vec4(T_v.lo(), max_m, F_lo);
    boys_func_exact_vec4(T_v.hi(), max_m, F_hi);
    for (int m = 0; m <= max_m; ++m) {
        F_out[m] = Vec8d::from_pair(F_lo[m], F_hi[m]);
    }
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
inline void boys_func_exact_simd(Vec8d T_v, int max_m, Vec8d* __restrict__ F_out) noexcept
{
    boys_func_exact_vec8(T_v, max_m, F_out);
}

inline void hsum_vec8_to_scalar_add(
    const Vec8d* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const Vec4d sum =
            hsum4(src[i + 0].lo() + src[i + 0].hi(),
                  src[i + 1].lo() + src[i + 1].hi(),
                  src[i + 2].lo() + src[i + 2].hi(),
                  src[i + 3].lo() + src[i + 3].hi());
        if (idx_map == nullptr) {
            (Vec4d::loadu(dst + i) + sum).storeu(dst + i);
        } else {
            alignas(32) double tmp[4];
            sum.store(tmp);
            dst[idx_map[i + 0]] += tmp[0];
            dst[idx_map[i + 1]] += tmp[1];
            dst[idx_map[i + 2]] += tmp[2];
            dst[idx_map[i + 3]] += tmp[3];
        }
    }
    for (; i < n; ++i) {
        const int idx = (idx_map == nullptr) ? i : idx_map[i];
        dst[idx] += hsum(src[i]);
    }
}

template <SimdReal V>
inline void hsum_simd_to_scalar_add(
    const V* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    if constexpr (std::is_same_v<V, Vec8d>) {
        hsum_vec8_to_scalar_add(src, n, idx_map, dst);
    } else if constexpr (std::is_same_v<V, Vec4d>) {
        hsum_vec4_to_scalar_add(src, n, idx_map, dst);
    } else {
        if (idx_map == nullptr) {
            for (int i = 0; i < n; ++i) dst[i] += src[i];
        } else {
            for (int i = 0; i < n; ++i) dst[idx_map[i]] += src[i];
        }
    }
}

}  // namespace libaoint::engine

#include "boys_exact_simd.hpp"
