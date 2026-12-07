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

#include <cmath>
#include <cstddef>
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

    static Vec4d from_raw(__m256d x) noexcept
    {
        Vec4d r;
        r.v = x;
        return r;
    }
    __m256d raw() const noexcept { return v; }

    static Vec4d broadcast(double x) noexcept { return Vec4d(x); }
    static Vec4d make(double a, double b, double c, double d) noexcept
    {
        return from_raw(_mm256_set_pd(d, c, b, a));
    }
    static Vec4d load(const double* p) noexcept { return from_raw(_mm256_load_pd(p)); }
    static Vec4d loadu(const double* p) noexcept { return from_raw(_mm256_loadu_pd(p)); }
    void store(double* p) const noexcept { _mm256_store_pd(p, v); }
    void storeu(double* p) const noexcept { _mm256_storeu_pd(p, v); }

    Vec4d& operator+=(Vec4d o) noexcept { v = _mm256_add_pd(v, o.v); return *this; }
    Vec4d& operator-=(Vec4d o) noexcept { v = _mm256_sub_pd(v, o.v); return *this; }
    Vec4d& operator*=(Vec4d o) noexcept { v = _mm256_mul_pd(v, o.v); return *this; }
    Vec4d& operator/=(Vec4d o) noexcept { v = _mm256_div_pd(v, o.v); return *this; }

    Vec4d operator-() const noexcept { return from_raw(_mm256_xor_pd(v, _mm256_set1_pd(-0.0))); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(Vec4d a, Vec4d b) noexcept { return from_raw(_mm256_add_pd(a.v, b.v)); }
    friend Vec4d operator-(Vec4d a, Vec4d b) noexcept { return from_raw(_mm256_sub_pd(a.v, b.v)); }
    friend Vec4d operator*(Vec4d a, Vec4d b) noexcept { return from_raw(_mm256_mul_pd(a.v, b.v)); }
    friend Vec4d operator/(Vec4d a, Vec4d b) noexcept { return from_raw(_mm256_div_pd(a.v, b.v)); }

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

    Vec4d& operator+=(Vec4d o) noexcept
    {
        lo = vaddq_f64(lo, o.lo);
        hi = vaddq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator-=(Vec4d o) noexcept
    {
        lo = vsubq_f64(lo, o.lo);
        hi = vsubq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator*=(Vec4d o) noexcept
    {
        lo = vmulq_f64(lo, o.lo);
        hi = vmulq_f64(hi, o.hi);
        return *this;
    }
    Vec4d& operator/=(Vec4d o) noexcept
    {
        lo = vdivq_f64(lo, o.lo);
        hi = vdivq_f64(hi, o.hi);
        return *this;
    }

    Vec4d operator-() const noexcept { return from_neon(vnegq_f64(lo), vnegq_f64(hi)); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(Vec4d a, Vec4d b) noexcept
    {
        return from_neon(vaddq_f64(a.lo, b.lo), vaddq_f64(a.hi, b.hi));
    }
    friend Vec4d operator-(Vec4d a, Vec4d b) noexcept
    {
        return from_neon(vsubq_f64(a.lo, b.lo), vsubq_f64(a.hi, b.hi));
    }
    friend Vec4d operator*(Vec4d a, Vec4d b) noexcept
    {
        return from_neon(vmulq_f64(a.lo, b.lo), vmulq_f64(a.hi, b.hi));
    }
    friend Vec4d operator/(Vec4d a, Vec4d b) noexcept
    {
        return from_neon(vdivq_f64(a.lo, b.lo), vdivq_f64(a.hi, b.hi));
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

    Vec4d& operator+=(Vec4d o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] += o.v[i];
        return *this;
    }
    Vec4d& operator-=(Vec4d o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] -= o.v[i];
        return *this;
    }
    Vec4d& operator*=(Vec4d o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] *= o.v[i];
        return *this;
    }
    Vec4d& operator/=(Vec4d o) noexcept
    {
        for (int i = 0; i < 4; ++i) v[i] /= o.v[i];
        return *this;
    }

    Vec4d operator-() const noexcept { return make(-v[0], -v[1], -v[2], -v[3]); }
    Vec4d operator+() const noexcept { return *this; }

    friend Vec4d operator+(Vec4d a, Vec4d b) noexcept { return a += b; }
    friend Vec4d operator-(Vec4d a, Vec4d b) noexcept { return a -= b; }
    friend Vec4d operator*(Vec4d a, Vec4d b) noexcept { return a *= b; }
    friend Vec4d operator/(Vec4d a, Vec4d b) noexcept { return a /= b; }
#endif
};

static_assert(sizeof(Vec4d) == 32);
static_assert(alignof(Vec4d) == 32);
static_assert(std::is_trivially_copyable_v<Vec4d>);
static_assert(std::is_trivially_default_constructible_v<Vec4d>);
static_assert(std::is_trivially_destructible_v<Vec4d>);

#if defined(LIBAOINT_HAVE_AVX)
inline __m256d to_m256d(Vec4d x) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return x.raw();
#else
    alignas(32) double lanes[4];
    x.store(lanes);
    return _mm256_load_pd(lanes);
#endif
}

inline Vec4d from_m256d(__m256d x) noexcept
{
#if defined(LIBAOINT_SIMD_AVX)
    return Vec4d::from_raw(x);
#else
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, x);
    return Vec4d::load(lanes);
#endif
}
#endif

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

inline void hsum_simd_to_scalar_add(
    const Simd* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    hsum_vec4_to_scalar_add(src, n, idx_map, dst);
}

inline void hsum_phmd_to_scalar_add(
    const PhmdSimd* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst) noexcept
{
    hsum_vec4_to_scalar_add(src, n, idx_map, dst);
}

}  // namespace libaoint::engine
