// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified 4-lane double-precision SIMD type (`Vec4d`) and helpers for the
// internal integral engines (PH+MD kernels, Direct Rys, 1-electron MD, and
// general two-body core integrals).
//
// Backends:
//   * x86 AVX/AVX2 (GCC, Clang, MSVC): wraps `__m256d` in a trivially copyable
//     32-byte-aligned struct, avoiding GCC's `-Wignored-attributes` on raw
//     vector types in templates and enabling AVX2 on MSVC `/arch:AVX2`.
//   * ARM64 NEON (`__aarch64__` / `_M_ARM64`): pair of `float64x2_t`.
//   * Portable scalar fallback (`double v[4]`): used on all other targets or
//     when `LIBAOINT_FORCE_PORTABLE_SIMD` is defined.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__AVX__)
#include <immintrin.h>
#define LIBAOINT_HAVE_AVX 1
#endif

// GCC/Clang set __FMA__ only with -mfma; MSVC enables FMA with /arch:AVX2
// without defining __FMA__.
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define LIBAOINT_HAVE_FMA 1
#endif

#if defined(LIBAOINT_HAVE_AVX) && !defined(LIBAOINT_FORCE_PORTABLE_SIMD)
#define LIBAOINT_SIMD_AVX 1
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(LIBAOINT_FORCE_PORTABLE_SIMD)
#include <arm_neon.h>
#define LIBAOINT_SIMD_NEON 1
#else
#define LIBAOINT_SIMD_SCALAR 1
#endif

#ifndef PHMD_NOINLINE
#if defined(__GNUC__) || defined(__clang__)
#define PHMD_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define PHMD_NOINLINE __declspec(noinline)
#else
#define PHMD_NOINLINE
#endif
#endif

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

namespace libaoint::engine {

#if defined(LIBAOINT_HAVE_AVX)
inline __m256d libaoint_mm256_fmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
{
#if defined(LIBAOINT_HAVE_FMA)
    return _mm256_fmadd_pd(a, b, c);
#else
    return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline __m256d libaoint_mm256_fmsub_pd(__m256d a, __m256d b, __m256d c) noexcept
{
#if defined(LIBAOINT_HAVE_FMA)
    return _mm256_fmsub_pd(a, b, c);
#else
    return _mm256_sub_pd(_mm256_mul_pd(a, b), c);
#endif
}

inline __m256d libaoint_mm256_fnmadd_pd(__m256d a, __m256d b, __m256d c) noexcept
{
#if defined(LIBAOINT_HAVE_FMA)
    return _mm256_fnmadd_pd(a, b, c);
#else
    return _mm256_sub_pd(c, _mm256_mul_pd(a, b));
#endif
}
#endif

struct alignas(32) Vec4d {
    using value_type = double;
    static constexpr std::size_t size() noexcept { return 4; }

#if defined(LIBAOINT_SIMD_AVX)
    __m256d v;

    Vec4d() = default;
    Vec4d(double x) noexcept : v(_mm256_set1_pd(x)) {}
    explicit Vec4d(__m256d raw) noexcept : v(raw) {}

    static Vec4d from_raw(__m256d x) noexcept { return Vec4d(x); }
    __m256d raw() const noexcept { return v; }

    static Vec4d broadcast(double x) noexcept { return Vec4d(x); }
    static Vec4d make(double a, double b, double c, double d) noexcept
    {
        return Vec4d(_mm256_set_pd(d, c, b, a));
    }
    static Vec4d load(const double* p) noexcept { return Vec4d(_mm256_load_pd(p)); }
    static Vec4d loadu(const double* p) noexcept { return Vec4d(_mm256_loadu_pd(p)); }
    void store(double* p) const noexcept { _mm256_store_pd(p, v); }
    void storeu(double* p) const noexcept { _mm256_storeu_pd(p, v); }

    Vec4d& operator+=(const Vec4d& o) noexcept { v = _mm256_add_pd(v, o.v); return *this; }
    Vec4d& operator-=(const Vec4d& o) noexcept { v = _mm256_sub_pd(v, o.v); return *this; }
    Vec4d& operator*=(const Vec4d& o) noexcept { v = _mm256_mul_pd(v, o.v); return *this; }
    Vec4d& operator/=(const Vec4d& o) noexcept { v = _mm256_div_pd(v, o.v); return *this; }

    Vec4d operator-() const noexcept { return Vec4d(_mm256_xor_pd(v, _mm256_set1_pd(-0.0))); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(const Vec4d& a, const Vec4d& b) noexcept { return Vec4d(_mm256_add_pd(a.v, b.v)); }
    friend Vec4d operator-(const Vec4d& a, const Vec4d& b) noexcept { return Vec4d(_mm256_sub_pd(a.v, b.v)); }
    friend Vec4d operator*(const Vec4d& a, const Vec4d& b) noexcept { return Vec4d(_mm256_mul_pd(a.v, b.v)); }
    friend Vec4d operator/(const Vec4d& a, const Vec4d& b) noexcept { return Vec4d(_mm256_div_pd(a.v, b.v)); }
    friend Vec4d operator+(double a, const Vec4d& b) noexcept { return Vec4d(_mm256_add_pd(_mm256_set1_pd(a), b.v)); }
    friend Vec4d operator+(const Vec4d& a, double b) noexcept { return Vec4d(_mm256_add_pd(a.v, _mm256_set1_pd(b))); }
    friend Vec4d operator-(double a, const Vec4d& b) noexcept { return Vec4d(_mm256_sub_pd(_mm256_set1_pd(a), b.v)); }
    friend Vec4d operator-(const Vec4d& a, double b) noexcept { return Vec4d(_mm256_sub_pd(a.v, _mm256_set1_pd(b))); }
    friend Vec4d operator*(double a, const Vec4d& b) noexcept { return Vec4d(_mm256_mul_pd(_mm256_set1_pd(a), b.v)); }
    friend Vec4d operator*(const Vec4d& a, double b) noexcept { return Vec4d(_mm256_mul_pd(a.v, _mm256_set1_pd(b))); }
    friend Vec4d operator/(double a, const Vec4d& b) noexcept { return Vec4d(_mm256_div_pd(_mm256_set1_pd(a), b.v)); }
    friend Vec4d operator/(const Vec4d& a, double b) noexcept { return Vec4d(_mm256_div_pd(a.v, _mm256_set1_pd(b))); }

#elif defined(LIBAOINT_SIMD_NEON)
    float64x2_t lo;
    float64x2_t hi;

    Vec4d() = default;
    Vec4d(double x) noexcept : lo(vdupq_n_f64(x)), hi(vdupq_n_f64(x)) {}

    static Vec4d from_neon(float64x2_t a, float64x2_t b) noexcept
    {
        Vec4d r;
        r.lo = a;
        r.hi = b;
        return r;
    }

    static Vec4d broadcast(double x) noexcept { return Vec4d(x); }
    static Vec4d make(double a, double b, double c, double d) noexcept
    {
        const double l[2] = {a, b};
        const double h[2] = {c, d};
        return from_neon(vld1q_f64(l), vld1q_f64(h));
    }
    static Vec4d load(const double* p) noexcept { return from_neon(vld1q_f64(p), vld1q_f64(p + 2)); }
    static Vec4d loadu(const double* p) noexcept { return load(p); }
    void store(double* p) const noexcept
    {
        vst1q_f64(p, lo);
        vst1q_f64(p + 2, hi);
    }
    void storeu(double* p) const noexcept { store(p); }

    Vec4d& operator+=(const Vec4d& o) noexcept
    {
        lo = vaddq_f64(lo, o.lo);
        hi = vaddq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator-=(const Vec4d& o) noexcept
    {
        lo = vsubq_f64(lo, o.lo);
        hi = vsubq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator*=(const Vec4d& o) noexcept
    {
        lo = vmulq_f64(lo, o.lo);
        hi = vmulq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator/=(const Vec4d& o) noexcept
    {
        lo = vdivq_f64(lo, o.lo);
        hi = vdivq_f64(hi, o.hi);
        return *this;
    }

    Vec4d operator-() const noexcept { return from_neon(vnegq_f64(lo), vnegq_f64(hi)); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(const Vec4d& a, const Vec4d& b) noexcept
    {
        return from_neon(vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi));
    }
    friend Vec4d operator-(const Vec4d& a, const Vec4d& b) noexcept
    {
        return from_neon(vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi));
    }
    friend Vec4d operator*(const Vec4d& a, const Vec4d& b) noexcept
    {
        return from_neon(vmulq_f64(a.lo, b.lo), vmulq_f64(a.hi, b.hi));
    }
    friend Vec4d operator/(const Vec4d& a, const Vec4d& b) noexcept
    {
        return from_neon(vdivq_f64(a.lo, b.lo), vdivq_f64(a.hi, b.hi));
    }
    friend Vec4d operator+(double a, const Vec4d& b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(a);
        return from_neon(vaddq_f64(s, b.lo), vaddq_f64(s, b.hi));
    }
    friend Vec4d operator+(const Vec4d& a, double b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(b);
        return from_neon(vaddq_f64(a.lo, s), vaddq_f64(a.hi, s));
    }
    friend Vec4d operator-(double a, const Vec4d& b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(a);
        return from_neon(vsubq_f64(s, b.lo), vsubq_f64(s, b.hi));
    }
    friend Vec4d operator-(const Vec4d& a, double b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(b);
        return from_neon(vsubq_f64(a.lo, s), vsubq_f64(a.hi, s));
    }
    friend Vec4d operator*(double a, const Vec4d& b) noexcept
    {
        return from_neon(vmulq_n_f64(b.lo, a), vmulq_n_f64(b.hi, a));
    }
    friend Vec4d operator*(const Vec4d& a, double b) noexcept
    {
        return from_neon(vmulq_n_f64(a.lo, b), vmulq_n_f64(a.hi, b));
    }
    friend Vec4d operator/(double a, const Vec4d& b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(a);
        return from_neon(vdivq_f64(s, b.lo), vdivq_f64(s, b.hi));
    }
    friend Vec4d operator/(const Vec4d& a, double b) noexcept
    {
        const float64x2_t s = vdupq_n_f64(b);
        return from_neon(vdivq_f64(a.lo, s), vdivq_f64(a.hi, s));
    }

#else
    double v[4];

    Vec4d() = default;
    Vec4d(double x) noexcept : v{x, x, x, x} {}

    static Vec4d broadcast(double x) noexcept { return Vec4d(x); }
    static Vec4d make(double a, double b, double c, double d) noexcept
    {
        Vec4d r;
        r.v[0] = a;
        r.v[1] = b;
        r.v[2] = c;
        r.v[3] = d;
        return r;
    }
    static Vec4d load(const double* p) noexcept { return make(p[0], p[1], p[2], p[3]); }
    static Vec4d loadu(const double* p) noexcept { return make(p[0], p[1], p[2], p[3]); }
    void store(double* p) const noexcept
    {
        p[0] = v[0];
        p[1] = v[1];
        p[2] = v[2];
        p[3] = v[3];
    }
    void storeu(double* p) const noexcept { store(p); }

    Vec4d& operator+=(const Vec4d& o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] += o.v[i];
        return *this;
    }
    Vec4d& operator-=(const Vec4d& o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] -= o.v[i];
        return *this;
    }
    Vec4d& operator*=(const Vec4d& o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] *= o.v[i];
        return *this;
    }
    Vec4d& operator/=(const Vec4d& o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] /= o.v[i];
        return *this;
    }

    Vec4d operator-() const noexcept { return make(-v[0], -v[1], -v[2], -v[3]); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(const Vec4d& a, const Vec4d& b) noexcept
    {
        return make(a.v[0] + b.v[0], a.v[1] + b.v[1], a.v[2] + b.v[2], a.v[3] + b.v[3]);
    }
    friend Vec4d operator-(const Vec4d& a, const Vec4d& b) noexcept
    {
        return make(a.v[0] - b.v[0], a.v[1] - b.v[1], a.v[2] - b.v[2], a.v[3] - b.v[3]);
    }
    friend Vec4d operator*(const Vec4d& a, const Vec4d& b) noexcept
    {
        return make(a.v[0] * b.v[0], a.v[1] * b.v[1], a.v[2] * b.v[2], a.v[3] * b.v[3]);
    }
    friend Vec4d operator/(const Vec4d& a, const Vec4d& b) noexcept
    {
        return make(a.v[0] / b.v[0], a.v[1] / b.v[1], a.v[2] / b.v[2], a.v[3] / b.v[3]);
    }
    friend Vec4d operator+(double a, const Vec4d& b) noexcept
    {
        return make(a + b.v[0], a + b.v[1], a + b.v[2], a + b.v[3]);
    }
    friend Vec4d operator+(const Vec4d& a, double b) noexcept
    {
        return make(a.v[0] + b, a.v[1] + b, a.v[2] + b, a.v[3] + b);
    }
    friend Vec4d operator-(double a, const Vec4d& b) noexcept
    {
        return make(a - b.v[0], a - b.v[1], a - b.v[2], a - b.v[3]);
    }
    friend Vec4d operator-(const Vec4d& a, double b) noexcept
    {
        return make(a.v[0] - b, a.v[1] - b, a.v[2] - b, a.v[3] - b);
    }
    friend Vec4d operator*(double a, const Vec4d& b) noexcept
    {
        return make(a * b.v[0], a * b.v[1], a * b.v[2], a * b.v[3]);
    }
    friend Vec4d operator*(const Vec4d& a, double b) noexcept
    {
        return make(a.v[0] * b, a.v[1] * b, a.v[2] * b, a.v[3] * b);
    }
    friend Vec4d operator/(double a, const Vec4d& b) noexcept
    {
        return make(a / b.v[0], a / b.v[1], a / b.v[2], a / b.v[3]);
    }
    friend Vec4d operator/(const Vec4d& a, double b) noexcept
    {
        return make(a.v[0] / b, a.v[1] / b, a.v[2] / b, a.v[3] / b);
    }
#endif
};

static_assert(sizeof(Vec4d) == 32);
static_assert(alignof(Vec4d) == 32);
static_assert(std::is_trivially_copyable_v<Vec4d>);
static_assert(std::is_trivially_default_constructible_v<Vec4d>);
static_assert(std::is_trivially_destructible_v<Vec4d>);

inline Vec4d vec4_fmadd(Vec4d a, Vec4d b, Vec4d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return Vec4d::from_raw(libaoint_mm256_fmadd_pd(a.v, b.v, c.v));
#elif defined(LIBAOINT_SIMD_NEON)
    return Vec4d::from_neon(vfmaq_f64(c.lo, a.lo, b.lo), vfmaq_f64(c.hi, a.hi, b.hi));
#else
    return a * b + c;
#endif
}

inline Vec4d vec4_fmsub(Vec4d a, Vec4d b, Vec4d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return Vec4d::from_raw(libaoint_mm256_fmsub_pd(a.v, b.v, c.v));
#elif defined(LIBAOINT_SIMD_NEON)
    return Vec4d::from_neon(vfmaq_f64(vnegq_f64(c.lo), a.lo, b.lo),
                            vfmaq_f64(vnegq_f64(c.hi), a.hi, b.hi));
#else
    return a * b - c;
#endif
}

inline Vec4d vec4_fnmadd(Vec4d a, Vec4d b, Vec4d c) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return Vec4d::from_raw(libaoint_mm256_fnmadd_pd(a.v, b.v, c.v));
#elif defined(LIBAOINT_SIMD_NEON)
    return Vec4d::from_neon(vfmsq_f64(c.lo, a.lo, b.lo), vfmsq_f64(c.hi, a.hi, b.hi));
#else
    return c - a * b;
#endif
}

inline Vec4d vec4_sqrt(Vec4d x) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return Vec4d::from_raw(_mm256_sqrt_pd(x.v));
#elif defined(LIBAOINT_SIMD_NEON)
    return Vec4d::from_neon(vsqrtq_f64(x.lo), vsqrtq_f64(x.hi));
#else
    return Vec4d::make(std::sqrt(x.v[0]), std::sqrt(x.v[1]),
                       std::sqrt(x.v[2]), std::sqrt(x.v[3]));
#endif
}

// Horizontal sum in deterministic pairwise order: (v0 + v1) + (v2 + v3).
inline double hsum(Vec4d x) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    const __m256d s = _mm256_hadd_pd(x.v, x.v);
    const __m128d sum = _mm_add_sd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    return _mm_cvtsd_f64(sum);
#elif defined(LIBAOINT_SIMD_NEON)
    return vaddvq_f64(x.lo) + vaddvq_f64(x.hi);
#else
    return (x.v[0] + x.v[1]) + (x.v[2] + x.v[3]);
#endif
}

// Compute {hsum(v0), hsum(v1), hsum(v2), hsum(v3)} in one 4-way reduction.
inline Vec4d hsum4(Vec4d v0, Vec4d v1, Vec4d v2, Vec4d v3) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    const __m256d s01 = _mm256_hadd_pd(v0.v, v1.v);
    const __m256d s23 = _mm256_hadd_pd(v2.v, v3.v);
    const __m256d lo = _mm256_permute2f128_pd(s01, s23, 0x20);
    const __m256d hi = _mm256_permute2f128_pd(s01, s23, 0x31);
    return Vec4d::from_raw(_mm256_add_pd(lo, hi));
#elif defined(LIBAOINT_SIMD_NEON)
    const float64x2_t s01 = vaddq_f64(vpaddq_f64(v0.lo, v1.lo), vpaddq_f64(v0.hi, v1.hi));
    const float64x2_t s23 = vaddq_f64(vpaddq_f64(v2.lo, v3.lo), vpaddq_f64(v2.hi, v3.hi));
    return Vec4d::from_neon(s01, s23);
#else
    return Vec4d::make(hsum(v0), hsum(v1), hsum(v2), hsum(v3));
#endif
}

// Add horizontal sums of `n` Vec4d accumulators into `dst[idx_map[i]]` (or
// `dst[i]` when `idx_map == nullptr`), reducing 4 vectors at a time.
inline void hsum_vec4_to_scalar_add(
    const Vec4d* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const Vec4d sum = hsum4(src[i + 0], src[i + 1], src[i + 2], src[i + 3]);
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

struct Vec8d;

template <class T>
concept SimdReal =
    std::is_same_v<T, double> || std::is_same_v<T, Vec4d> || std::is_same_v<T, Vec8d>;

template <SimdReal V>
inline constexpr int simd_width_v =
    std::is_same_v<V, double> ? 1 : (std::is_same_v<V, Vec4d> ? 4 : 8);

// Compatibility aliases shared by generated PH+MD kernels and engine TUs.
using Simd = Vec4d;
using PhmdSimd = Vec4d;
inline constexpr int kSimdW = 4;

inline Simd load_simd(const double* p) noexcept { return Vec4d::loadu(p); }
inline Simd make_simd4(double a, double b, double c, double d) noexcept
{
    return Vec4d::make(a, b, c, d);
}
inline Simd simd_sqrt(Simd v) noexcept { return vec4_sqrt(v); }
inline PhmdSimd phmd_broadcast(double x) noexcept { return Vec4d::broadcast(x); }
inline PhmdSimd phmd_make4(double a, double b, double c, double d) noexcept
{
    return Vec4d::make(a, b, c, d);
}
inline PhmdSimd phmd_sqrt(PhmdSimd v) noexcept { return vec4_sqrt(v); }

inline void hsum_phmd_to_scalar_add(
    const PhmdSimd* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    hsum_vec4_to_scalar_add(src, n, idx_map, dst);
}

// ---------------------------------------------------------------------------
// 4-lane degree-7 Chebyshev row-table polynomial evaluator:
// evaluates sum_{k=0..7} p_lane[k] * tv_lane^k across 4 table rows without
// microcoded vgatherdpd.
// ---------------------------------------------------------------------------
inline Vec4d cheb7_eval_vec4(
    Vec4d tv_v,
    const double* p0, const double* p1,
    const double* p2, const double* p3) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d tv = tv_v.raw();
    auto load_pair = [](const double* a, const double* b, const double* c, const double* d,
                        int off, __m256d& lo, __m256d& hi) noexcept {
        const __m256d v02 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_loadu_pd(a + off)), _mm_loadu_pd(c + off), 1);
        const __m256d v13 = _mm256_insertf128_pd(
            _mm256_castpd128_pd256(_mm_loadu_pd(b + off)), _mm_loadu_pd(d + off), 1);
        lo = _mm256_unpacklo_pd(v02, v13);
        hi = _mm256_unpackhi_pd(v02, v13);
    };
    __m256d c0, c1, c2, c3, c4, c5, c6, c7;
    load_pair(p0, p1, p2, p3, 6, c6, c7);
    load_pair(p0, p1, p2, p3, 4, c4, c5);
    load_pair(p0, p1, p2, p3, 2, c2, c3);
    load_pair(p0, p1, p2, p3, 0, c0, c1);

    __m256d s = libaoint_mm256_fmadd_pd(tv, c7, c6);
    s = libaoint_mm256_fmadd_pd(tv, s, c5);
    s = libaoint_mm256_fmadd_pd(tv, s, c4);
    s = libaoint_mm256_fmadd_pd(tv, s, c3);
    s = libaoint_mm256_fmadd_pd(tv, s, c2);
    s = libaoint_mm256_fmadd_pd(tv, s, c1);
    return Vec4d::from_raw(libaoint_mm256_fmadd_pd(tv, s, c0));
#else
    alignas(32) double tl[4], out[4];
    tv_v.store(tl);
    const double* const ps[4] = {p0, p1, p2, p3};
    for (int l = 0; l < 4; ++l) {
        const double u = tl[l];
        const double* c = ps[l];
        double s = c[7];
        for (int k = 6; k >= 0; --k) s = std::fma(s, u, c[k]);
        out[l] = s;
    }
    return Vec4d::load(out);
#endif
}

// ---------------------------------------------------------------------------
// IEEE-accurate (< 0.05 ULP) Chebyshev exponential (with optional low-order
// compensated argument `x_lo`) for scalar and Vec4d.
// ---------------------------------------------------------------------------
namespace detail_simd_exp {

inline constexpr double kExpInvLn2 = 1.442695040888963407359924681001892137427;
inline constexpr double kExpLn2Hi = 0.69314718055966295651160180568695068359375;
inline constexpr double kExpLn2Lo = 2.8235290563031577122588448175013436025525e-13;

#include "generated/simd_exp_poly.inc"
static_assert(kSimdExpOrder == 11, "Unrolled degree-11 SIMD exp evaluator requires kSimdExpOrder == 11");

template <bool Compensated>
inline double eval_scalar(double x_hi, double x_lo) noexcept
{
    if (!(x_hi > -745.2)) return std::isnan(x_hi) ? x_hi : 0.0;
    if (x_hi >= 709.782712893384) return std::numeric_limits<double>::infinity();
    const double n_d = std::nearbyint(x_hi * kExpInvLn2);
    const double r = Compensated ? (((x_hi - n_d * kExpLn2Hi) + x_lo) - n_d * kExpLn2Lo)
                                 : ((x_hi - n_d * kExpLn2Hi) - n_d * kExpLn2Lo);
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
    const std::int64_t n1 = std::clamp<std::int64_t>(n, -1022, 1023);
    const std::int64_t n2 = n - n1;
    const std::uint64_t bits1 = static_cast<std::uint64_t>(n1 + 1023) << 52;
    const std::uint64_t bits2 = static_cast<std::uint64_t>(n2 + 1023) << 52;
    double s1 = 0.0, s2 = 0.0;
    std::memcpy(&s1, &bits1, 8);
    std::memcpy(&s2, &bits2, 8);
    return (p * s1) * s2;
}

template <bool Compensated>
inline Vec4d eval_vec4(Vec4d x_hi_v, Vec4d x_lo_v) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d x = x_hi_v.raw();
    const __m256d v_min = _mm256_set1_pd(-745.2);
    const __m256d v_max = _mm256_set1_pd(709.782712893384);
    const __m256d x_clamped = _mm256_min_pd(_mm256_max_pd(x, v_min), v_max);
    const __m256d n_d = _mm256_round_pd(
        _mm256_mul_pd(x_clamped, _mm256_set1_pd(kExpInvLn2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = libaoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kExpLn2Hi), x_clamped);
    if constexpr (Compensated) {
        r = _mm256_add_pd(r, x_lo_v.raw());
    }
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
    const __m256i max_exp = _mm256_set1_epi64x(1023);
    const __m256i lt_mask = _mm256_cmpgt_epi64(min_exp, n_i64);
    const __m256i gt_mask = _mm256_cmpgt_epi64(n_i64, max_exp);
    __m256i n1 = _mm256_blendv_epi8(n_i64, min_exp, lt_mask);
    n1 = _mm256_blendv_epi8(n1, max_exp, gt_mask);
    const __m256i n2 = _mm256_sub_epi64(n_i64, n1);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256d s1 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n1, bias), 52));
    const __m256d s2 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n2, bias), 52));
    const __m256d underflow_mask = _mm256_cmp_pd(x, v_min, _CMP_GT_OQ);
    __m256d res = _mm256_and_pd(_mm256_mul_pd(_mm256_mul_pd(p, s1), s2), underflow_mask);
    const __m256d ovf_mask = _mm256_cmp_pd(x, v_max, _CMP_GT_OQ);
    const __m256d nan_mask = _mm256_cmp_pd(x, x, _CMP_UNORD_Q);
    if (_mm256_movemask_pd(_mm256_or_pd(ovf_mask, nan_mask)) != 0) [[unlikely]] {
        res = _mm256_blendv_pd(
            res, _mm256_set1_pd(std::numeric_limits<double>::infinity()), ovf_mask);
        res = _mm256_blendv_pd(res, x, nan_mask);
    }
    return Vec4d::from_raw(res);
#else
    alignas(32) double xv[4], lv[4], out[4];
    x_hi_v.store(xv);
    if constexpr (Compensated) x_lo_v.store(lv);
    for (int i = 0; i < 4; ++i) {
        out[i] = eval_scalar<Compensated>(xv[i], Compensated ? lv[i] : 0.0);
    }
    return Vec4d::load(out);
#endif
}

}  // namespace detail_simd_exp

inline double fast_exp_scalar(double x) noexcept
{
    return detail_simd_exp::eval_scalar<false>(x, 0.0);
}

inline double fast_exp_compensated_scalar(double x_hi, double x_lo) noexcept
{
    return detail_simd_exp::eval_scalar<true>(x_hi, x_lo);
}

inline Vec4d vec4_exp(Vec4d x_v) noexcept
{
    return detail_simd_exp::eval_vec4<false>(x_v, Vec4d(0.0));
}

inline Vec4d fast_exp_compensated_vec4(Vec4d x_hi_v, Vec4d x_lo_v) noexcept
{
    return detail_simd_exp::eval_vec4<true>(x_hi_v, x_lo_v);
}

// ---------------------------------------------------------------------------
// Uniform SimdReal math & load/store primitives (`double`, `Vec4d`; `Vec8d`
// overloads live in `simd512.hpp`).
// ---------------------------------------------------------------------------
inline double simd_fmadd(double a, double b, double c) noexcept { return std::fma(a, b, c); }
inline Vec4d  simd_fmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fmadd(a, b, c); }
inline double simd_fmsub(double a, double b, double c) noexcept { return std::fma(a, b, -c); }
inline Vec4d  simd_fmsub(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fmsub(a, b, c); }
inline double simd_fnmadd(double a, double b, double c) noexcept { return std::fma(-a, b, c); }
inline Vec4d  simd_fnmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fnmadd(a, b, c); }

inline double simd_sqrt(double x) noexcept { return std::sqrt(x); }
inline double simd_exp(double x) noexcept { return fast_exp_scalar(x); }
inline Vec4d  simd_exp(Vec4d  x) noexcept { return vec4_exp(x); }
inline double simd_exp_compensated(double hi, double lo) noexcept
{
    return fast_exp_compensated_scalar(hi, lo);
}
inline Vec4d simd_exp_compensated(Vec4d hi, Vec4d lo) noexcept
{
    return fast_exp_compensated_vec4(hi, lo);
}

inline double hsum(double x) noexcept { return x; }

template <class V>
inline V simd_load(const double* p) noexcept
{
    if constexpr (std::is_same_v<V, double>) {
        return *p;
    } else {
        return V::load(p);
    }
}

template <class V>
inline V simd_loadu(const double* p) noexcept
{
    if constexpr (std::is_same_v<V, double>) {
        return *p;
    } else {
        return V::loadu(p);
    }
}

inline void simd_store(double* p, double v) noexcept { *p = v; }
inline void simd_store(double* p, Vec4d v) noexcept { v.store(p); }
inline void simd_storeu(double* p, double v) noexcept { *p = v; }
inline void simd_storeu(double* p, Vec4d v) noexcept { v.storeu(p); }

}  // namespace libaoint::engine
