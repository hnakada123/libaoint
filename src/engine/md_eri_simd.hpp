// SPDX-License-Identifier: Apache-2.0

#pragma once
// Shared SIMD utilities, Boys function, primitive-pair structs and kernel
// declarations for the PH+MD ERI kernels.  Included by eri_quartet.cpp and
// by the generated kernel translation units (src/engine/generated/).

#include <algorithm>
#include <cmath>
#include "portable_simd.hpp"

// The pack type and its arithmetic are portable; the helpers below reach for
// AVX intrinsics only where they exist.  Without AVX -- aarch64, or x86 built
// without -mavx2 -- the fallbacks produce the same lane values and, for hsum,
// the same summation order as the intrinsic sequence they replace.
#if defined(__AVX__)
#include <immintrin.h>
#define GTOINT_HAVE_AVX 1
#endif

namespace gtoint::engine {

namespace sx = ::gtoint_simd;
using Simd = sx::fixed_size_simd<double, 4>;
constexpr int kSimdW = Simd::size();

#if defined(GTOINT_HAVE_AVX)
inline Simd simd_from_m256d(__m256d v) {
    alignas(32) double lanes[kSimdW];
    _mm256_store_pd(lanes, v);
    Simd r;
    r.copy_from(lanes, sx::element_aligned);
    return r;
}

inline __m256d m256d_from_simd(Simd v) {
    alignas(32) double lanes[kSimdW];
    v.copy_to(lanes, sx::element_aligned);
    return _mm256_load_pd(lanes);
}
#endif

inline Simd load_simd(const double* p) {
    Simd v;
    v.copy_from(p, sx::element_aligned);
    return v;
}
inline Simd make_simd4(double a, double b, double c, double d) {
#if defined(GTOINT_HAVE_AVX)
    return simd_from_m256d(_mm256_set_pd(d, c, b, a));
#else
    const double lanes[kSimdW] = {a, b, c, d};
    Simd r;
    r.copy_from(lanes, sx::element_aligned);
    return r;
#endif
}
inline double hsum(Simd v) {
#if defined(GTOINT_HAVE_AVX)
    const __m256d vv = m256d_from_simd(v);
    __m256d s = _mm256_hadd_pd(vv, vv);
    __m128d hi = _mm256_extractf128_pd(s, 1);
    __m128d lo = _mm256_castpd256_pd128(s);
    __m128d sum = _mm_add_sd(lo, hi);
    return _mm_cvtsd_f64(sum);
#else
    double lanes[kSimdW];
    v.copy_to(lanes, sx::element_aligned);
    // (v0+v1) + (v2+v3): the order the _mm256_hadd_pd sequence above realises.
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#endif
}
inline Simd simd_sqrt(Simd v) {
#if defined(GTOINT_HAVE_AVX)
    return simd_from_m256d(_mm256_sqrt_pd(m256d_from_simd(v)));
#else
    return sx::sqrt(v);
#endif
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX__)
#define GTOINT_HAVE_NATIVE_PHMD_SIMD 1
using PhmdSimd = __m256d;
inline PhmdSimd phmd_broadcast(double x) noexcept { return _mm256_set1_pd(x); }
inline PhmdSimd phmd_make4(double a, double b, double c, double d) noexcept
{
    return _mm256_set_pd(d, c, b, a);
}
inline PhmdSimd phmd_sqrt(PhmdSimd v) noexcept { return _mm256_sqrt_pd(v); }
#else
using PhmdSimd = Simd;
inline PhmdSimd phmd_broadcast(double x) noexcept { return Simd(x); }
inline PhmdSimd phmd_make4(double a, double b, double c, double d) noexcept
{
    return make_simd4(a, b, c, d);
}
inline PhmdSimd phmd_sqrt(PhmdSimd v) noexcept { return simd_sqrt(v); }
#endif

// Add horizontal sums of `n` Simd accumulators into `dst[idx_map[i]]` (or `dst[i]`
// when `idx_map == nullptr`), reducing 4 vectors at a time on AVX.
inline void hsum_simd_to_scalar_add(
    const Simd* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst)
{
    int i = 0;
#if defined(GTOINT_HAVE_AVX)
    for (; i + 4 <= n; i += 4) {
        const __m256d v0 = m256d_from_simd(src[i + 0]);
        const __m256d v1 = m256d_from_simd(src[i + 1]);
        const __m256d v2 = m256d_from_simd(src[i + 2]);
        const __m256d v3 = m256d_from_simd(src[i + 3]);
        const __m256d s01 = _mm256_hadd_pd(v0, v1);
        const __m256d s23 = _mm256_hadd_pd(v2, v3);
        const __m256d lo = _mm256_permute2f128_pd(s01, s23, 0x20);
        const __m256d hi = _mm256_permute2f128_pd(s01, s23, 0x31);
        const __m256d sum = _mm256_add_pd(lo, hi);
        if (idx_map == nullptr) {
            _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), sum));
        } else {
            alignas(32) double tmp[4];
            _mm256_store_pd(tmp, sum);
            dst[idx_map[i + 0]] += tmp[0];
            dst[idx_map[i + 1]] += tmp[1];
            dst[idx_map[i + 2]] += tmp[2];
            dst[idx_map[i + 3]] += tmp[3];
        }
    }
#endif
    for (; i < n; ++i) {
        const int idx = (idx_map == nullptr) ? i : idx_map[i];
        dst[idx] += hsum(src[i]);
    }
}

inline void hsum_phmd_to_scalar_add(
    const PhmdSimd* __restrict__ src,
    int n,
    const int* __restrict__ idx_map,
    double* __restrict__ dst)
{
#if defined(GTOINT_HAVE_NATIVE_PHMD_SIMD)
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d s01 = _mm256_hadd_pd(src[i + 0], src[i + 1]);
        const __m256d s23 = _mm256_hadd_pd(src[i + 2], src[i + 3]);
        const __m256d lo = _mm256_permute2f128_pd(s01, s23, 0x20);
        const __m256d hi = _mm256_permute2f128_pd(s01, s23, 0x31);
        const __m256d sum = _mm256_add_pd(lo, hi);
        if (idx_map == nullptr) {
            _mm256_storeu_pd(dst + i, _mm256_add_pd(_mm256_loadu_pd(dst + i), sum));
        } else {
            alignas(32) double tmp[4];
            _mm256_store_pd(tmp, sum);
            dst[idx_map[i + 0]] += tmp[0];
            dst[idx_map[i + 1]] += tmp[1];
            dst[idx_map[i + 2]] += tmp[2];
            dst[idx_map[i + 3]] += tmp[3];
        }
    }
    for (; i < n; ++i) {
        const int idx = (idx_map == nullptr) ? i : idx_map[i];
        const __m256d s = _mm256_hadd_pd(src[i], src[i]);
        const __m128d sum = _mm_add_sd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        dst[idx] += _mm_cvtsd_f64(sum);
    }
#else
    hsum_simd_to_scalar_add(src, n, idx_map, dst);
#endif
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi52 = 34.98683665524973;  // 2 * pi^2.5

// ---- Boys function with grid interpolation ----
//
// The small-T branch evaluates, on each grid interval of T in [0, 40), a
// polynomial in the reduced variable u = T/h - ig. Coefficients come from
// src/engine/boys_grid_cheb_data.inc, generated by
// `python3 tools/gen_chebyshev_boys_grid.py --economize --order 6 --grid-step 0.25`
// (Chebyshev economization of F_m on each interval; see tools/regenerate.py).
//
// This replaces the previous 7th-order Taylor expansion on a 401-point
// (step 0.1) grid: same memory order of magnitude (~55 KB vs ~51 KB),
// but cache footprint per evaluation drops from "row of 16 doubles" to
// "11 doubles" since each (ig, m) is self-contained.
// Fine grid + low polynomial degree: degree-6 on a step-0.25
// grid (160 points) gives the same accuracy (max abs err 8.95e-14) as the
// previous degree-10 step-1.0 grid, but with 40% fewer Horner FMAs per Boys
// evaluation.
constexpr int kBoysOrder = 6;           // polynomial degree at each grid point
constexpr int kBoysMaxM  = 15;          // m dimension of coeff table
constexpr double kBoysDelta = 0.25;     // grid step
constexpr double kBoysInvDelta = 4.0;   // 1.0 / kBoysDelta
constexpr double kBoysTMax  = 40.0;     // upper bound of small-T region
constexpr int kBoysNGrid    = 160;      // grid points: T0 = 0, 0.25, ..., 39.75

#include "boys_grid_cheb_data.inc"

// Scalar Boys F_m(T). Used by PH kernels (generated by
// tools/gen_eri_kernels.py d_kern_ph_L<N>) which operate on per-primitive-pair
// rotated-frame variables and do not benefit from SIMD batching across ket
// lanes.
inline void boys_func_scalar(double T, int max_m, double* F)
{
    if (T < 1.0e-15) {
        for (int m = 0; m <= max_m; ++m) F[m] = 1.0 / (2 * m + 1);
        return;
    }
    if (T >= kBoysTMax) {
        F[0] = 0.5 * std::sqrt(kPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) F[m + 1] = F[m] * (2 * m + 1) * inv2T;
        return;
    }
    const double scaled = T * kBoysInvDelta;             // T / grid step
    const int ig    = static_cast<int>(scaled);          // 0..kBoysNGrid-1
    const double t  = scaled - static_cast<double>(ig);  // u in [0, 1)
    for (int m = 0; m <= max_m; ++m) {
        const double* c = boys_grid_cheb[ig][m];
        double s = c[6];
        s = c[5] + t * s;
        s = c[4] + t * s;
        s = c[3] + t * s;
        s = c[2] + t * s;
        s = c[1] + t * s;
        s = c[0] + t * s;
        F[m] = s;
    }
}

struct TwoBodyKernel;
void kernel_core_integrals(const TwoBodyKernel& kernel, double rho, double T, int nmax,
                           double* G);

// Core-integral parameters for the PH+MD generated kernels.  In the default
// state (has_custom == false) boys_func_maybe_lr reduces to boys_func_scalar
// (plain 1/r12 Coulomb, bit-for-bit).  When has_custom == true, a single pass
// through any PH+MD kernel evaluates either:
//   * a general isotropic two-body kernel (`kernel != nullptr`), or
//   * a range-separated Coulomb combination
//       full_scale / r12 + erf_scale * erf(omega * r12) / r12.
struct PhmdCoreParams {
    bool has_custom = false;
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    const TwoBodyKernel* kernel = nullptr;
};

inline thread_local PhmdCoreParams g_phmd_core_params{};

inline void boys_func_maybe_lr(double T, double rho, int max_m, double* F)
{
    const PhmdCoreParams& p = g_phmd_core_params;
    if (!p.has_custom) [[likely]] {
        boys_func_scalar(T, max_m, F);
        return;
    }
    if (p.kernel != nullptr) {
        kernel_core_integrals(*p.kernel, rho, T, max_m, F);
        return;
    }
    if (p.full_scale != 0.0) {
        boys_func_scalar(T, max_m, F);
        if (p.full_scale != 1.0) {
            for (int m = 0; m <= max_m; ++m) F[m] *= p.full_scale;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F[m] = 0.0;
    }
    if (p.erf_scale != 0.0 && p.omega2 > 0.0) {
        const double theta2 = p.omega2 / (p.omega2 + rho);
        double F_lr[kBoysMaxM + 1];
        boys_func_scalar(theta2 * T, max_m, F_lr);
        double s = p.erf_scale * std::sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F[m] += s * F_lr[m];
            s *= theta2;
        }
    }
}

// 4-lane SIMD Boys F_m(T):
//   * Fast path 1 (all 4 lanes in [1e-15, kBoysTMax)): 2x2 SSE/AVX row loads +
//     unpacks (avoiding slow microcoded vgatherdpd on Zen/Zen+) + 6th-order
//     FMA Horner per m.
//   * Fast path 2 (all 4 lanes >= kBoysTMax): 1 SIMD div + 1 SIMD sqrt +
//     upward recurrence.
//   * Mixed / tiny-T fallback: exact per-lane boys_func_scalar.
inline void boys_func_simd_vec(Simd T_v, int max_m, Simd* __restrict__ F_simd)
{
#if defined(__AVX2__)
    const __m256d Tv = m256d_from_simd(T_v);
    const __m256d v_tmax = _mm256_set1_pd(kBoysTMax);
    const int ge_tmax_mask = _mm256_movemask_pd(_mm256_cmp_pd(Tv, v_tmax, _CMP_GE_OQ));
    if (ge_tmax_mask == 0) [[likely]] {
        const int lt_tiny_mask =
            _mm256_movemask_pd(_mm256_cmp_pd(Tv, _mm256_set1_pd(1.0e-15), _CMP_LT_OQ));
        if (lt_tiny_mask == 0) [[likely]] {
            const __m256d scaled = _mm256_mul_pd(Tv, _mm256_set1_pd(kBoysInvDelta));
            const __m128i ig_i32 = _mm256_cvttpd_epi32(scaled);
            const __m256d tv = _mm256_sub_pd(scaled, _mm256_cvtepi32_pd(ig_i32));
            alignas(16) int ig[4];
            _mm_store_si128(reinterpret_cast<__m128i*>(ig), ig_i32);
            const auto& row0 = boys_grid_cheb[ig[0]];
            const auto& row1 = boys_grid_cheb[ig[1]];
            const auto& row2 = boys_grid_cheb[ig[2]];
            const auto& row3 = boys_grid_cheb[ig[3]];
            for (int m = 0; m <= max_m; ++m) {
                const double* p0 = row0[m];
                const double* p1 = row1[m];
                const double* p2 = row2[m];
                const double* p3 = row3[m];

                const __m256d a45_02 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + 4)), _mm_loadu_pd(p2 + 4), 1);
                const __m256d a45_13 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p1 + 4)), _mm_loadu_pd(p3 + 4), 1);
                const __m256d c4 = _mm256_unpacklo_pd(a45_02, a45_13);
                const __m256d c5 = _mm256_unpackhi_pd(a45_02, a45_13);

                const __m256d a23_02 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0 + 2)), _mm_loadu_pd(p2 + 2), 1);
                const __m256d a23_13 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p1 + 2)), _mm_loadu_pd(p3 + 2), 1);
                const __m256d c2 = _mm256_unpacklo_pd(a23_02, a23_13);
                const __m256d c3 = _mm256_unpackhi_pd(a23_02, a23_13);

                const __m256d a01_02 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p0)), _mm_loadu_pd(p2), 1);
                const __m256d a01_13 = _mm256_insertf128_pd(
                    _mm256_castpd128_pd256(_mm_loadu_pd(p1)), _mm_loadu_pd(p3), 1);
                const __m256d c0 = _mm256_unpacklo_pd(a01_02, a01_13);
                const __m256d c1 = _mm256_unpackhi_pd(a01_02, a01_13);

                __m256d s = _mm256_set_pd(p3[6], p2[6], p1[6], p0[6]);
                s = _mm256_fmadd_pd(tv, s, c5);
                s = _mm256_fmadd_pd(tv, s, c4);
                s = _mm256_fmadd_pd(tv, s, c3);
                s = _mm256_fmadd_pd(tv, s, c2);
                s = _mm256_fmadd_pd(tv, s, c1);
                s = _mm256_fmadd_pd(tv, s, c0);
                F_simd[m] = simd_from_m256d(s);
            }
            return;
        }
    } else if (ge_tmax_mask == 0xF) {
        const __m256d invT = _mm256_div_pd(_mm256_set1_pd(1.0), Tv);
        const __m256d inv2T = _mm256_mul_pd(_mm256_set1_pd(0.5), invT);
        __m256d fm = _mm256_mul_pd(
            _mm256_set1_pd(0.5), _mm256_sqrt_pd(_mm256_mul_pd(_mm256_set1_pd(kPi), invT)));
        F_simd[0] = simd_from_m256d(fm);
        for (int m = 0; m < max_m; ++m) {
            fm = _mm256_mul_pd(fm, _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(2 * m + 1)), inv2T));
            F_simd[m + 1] = simd_from_m256d(fm);
        }
        return;
    }
#endif
    alignas(32) double T_lanes[kSimdW];
    T_v.copy_to(T_lanes, sx::element_aligned);
    alignas(32) double F_lanes[kSimdW][kBoysMaxM + 1];
    for (int lane = 0; lane < kSimdW; ++lane) {
        boys_func_scalar(T_lanes[lane], max_m, F_lanes[lane]);
    }
    for (int m = 0; m <= max_m; ++m) {
        F_simd[m] = make_simd4(F_lanes[0][m], F_lanes[1][m], F_lanes[2][m], F_lanes[3][m]);
    }
}

inline void boys_func_maybe_lr_simd(Simd T_v, Simd rho_v, int max_m,
                                    Simd* __restrict__ F_out)
{
    const PhmdCoreParams& p = g_phmd_core_params;
    if (!p.has_custom) [[likely]] {
        boys_func_simd_vec(T_v, max_m, F_out);
        return;
    }
    if (p.kernel != nullptr) {
        alignas(32) double T_lanes[kSimdW], rho_lanes[kSimdW];
        T_v.copy_to(T_lanes, sx::element_aligned);
        rho_v.copy_to(rho_lanes, sx::element_aligned);
        alignas(32) double F_lanes[kSimdW][kBoysMaxM + 1];
        for (int lane = 0; lane < kSimdW; ++lane) {
            kernel_core_integrals(*p.kernel, rho_lanes[lane], T_lanes[lane], max_m, F_lanes[lane]);
        }
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] = make_simd4(F_lanes[0][m], F_lanes[1][m], F_lanes[2][m], F_lanes[3][m]);
        }
        return;
    }
    if (p.full_scale != 0.0) {
        boys_func_simd_vec(T_v, max_m, F_out);
        if (p.full_scale != 1.0) {
            const Simd fs(p.full_scale);
            for (int m = 0; m <= max_m; ++m) F_out[m] *= fs;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F_out[m] = Simd(0.0);
    }
    if (p.erf_scale != 0.0 && p.omega2 > 0.0) {
        const Simd w2(p.omega2);
        const Simd theta2 = w2 / (w2 + rho_v);
        Simd F_lr[kBoysMaxM + 1];
        boys_func_simd_vec(theta2 * T_v, max_m, F_lr);
        Simd s = p.erf_scale * simd_sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] += s * F_lr[m];
            s *= theta2;
        }
    }
}

inline void boys_func_maybe_lr_phmd(PhmdSimd T_v, PhmdSimd rho_v, int max_m,
                                    PhmdSimd* __restrict__ F_out)
{
#if defined(GTOINT_HAVE_NATIVE_PHMD_SIMD)
    auto eval_pure_coulomb = [](PhmdSimd Tv, int mm, PhmdSimd* __restrict__ F) {
#if defined(__AVX2__)
        const __m256d v_tmax = _mm256_set1_pd(kBoysTMax);
        const int ge_tmax_mask = _mm256_movemask_pd(_mm256_cmp_pd(Tv, v_tmax, _CMP_GE_OQ));
        if (ge_tmax_mask == 0) [[likely]] {
            const int lt_tiny_mask =
                _mm256_movemask_pd(_mm256_cmp_pd(Tv, _mm256_set1_pd(1.0e-15), _CMP_LT_OQ));
            if (lt_tiny_mask == 0) [[likely]] {
                const __m256d scaled = _mm256_mul_pd(Tv, _mm256_set1_pd(kBoysInvDelta));
                const __m128i ig_i32 = _mm256_cvttpd_epi32(scaled);
                const __m256d tv = _mm256_sub_pd(scaled, _mm256_cvtepi32_pd(ig_i32));
                alignas(16) int ig[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(ig), ig_i32);
                const auto& row0 = boys_grid_cheb[ig[0]];
                const auto& row1 = boys_grid_cheb[ig[1]];
                const auto& row2 = boys_grid_cheb[ig[2]];
                const auto& row3 = boys_grid_cheb[ig[3]];
                for (int m = 0; m <= mm; ++m) {
                    const double* p0 = row0[m];
                    const double* p1 = row1[m];
                    const double* p2 = row2[m];
                    const double* p3 = row3[m];

                    const __m256d a45_02 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p0 + 4)), _mm_loadu_pd(p2 + 4), 1);
                    const __m256d a45_13 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p1 + 4)), _mm_loadu_pd(p3 + 4), 1);
                    const __m256d c4 = _mm256_unpacklo_pd(a45_02, a45_13);
                    const __m256d c5 = _mm256_unpackhi_pd(a45_02, a45_13);

                    const __m256d a23_02 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p0 + 2)), _mm_loadu_pd(p2 + 2), 1);
                    const __m256d a23_13 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p1 + 2)), _mm_loadu_pd(p3 + 2), 1);
                    const __m256d c2 = _mm256_unpacklo_pd(a23_02, a23_13);
                    const __m256d c3 = _mm256_unpackhi_pd(a23_02, a23_13);

                    const __m256d a01_02 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p0)), _mm_loadu_pd(p2), 1);
                    const __m256d a01_13 = _mm256_insertf128_pd(
                        _mm256_castpd128_pd256(_mm_loadu_pd(p1)), _mm_loadu_pd(p3), 1);
                    const __m256d c0 = _mm256_unpacklo_pd(a01_02, a01_13);
                    const __m256d c1 = _mm256_unpackhi_pd(a01_02, a01_13);

                    __m256d s = _mm256_set_pd(p3[6], p2[6], p1[6], p0[6]);
                    s = _mm256_fmadd_pd(tv, s, c5);
                    s = _mm256_fmadd_pd(tv, s, c4);
                    s = _mm256_fmadd_pd(tv, s, c3);
                    s = _mm256_fmadd_pd(tv, s, c2);
                    s = _mm256_fmadd_pd(tv, s, c1);
                    F[m] = _mm256_fmadd_pd(tv, s, c0);
                }
                return;
            }
        } else if (ge_tmax_mask == 0xF) {
            const __m256d invT = _mm256_div_pd(_mm256_set1_pd(1.0), Tv);
            const __m256d inv2T = _mm256_mul_pd(_mm256_set1_pd(0.5), invT);
            __m256d fm = _mm256_mul_pd(
                _mm256_set1_pd(0.5), _mm256_sqrt_pd(_mm256_mul_pd(_mm256_set1_pd(kPi), invT)));
            F[0] = fm;
            for (int m = 0; m < mm; ++m) {
                fm = _mm256_mul_pd(fm, _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(2 * m + 1)), inv2T));
                F[m + 1] = fm;
            }
            return;
        }
#endif
        alignas(32) double T_lanes[4];
        _mm256_store_pd(T_lanes, Tv);
        alignas(32) double F_lanes[4][kBoysMaxM + 1];
        for (int lane = 0; lane < 4; ++lane) boys_func_scalar(T_lanes[lane], mm, F_lanes[lane]);
        for (int m = 0; m <= mm; ++m) {
            F[m] = _mm256_set_pd(F_lanes[3][m], F_lanes[2][m], F_lanes[1][m], F_lanes[0][m]);
        }
    };

    const PhmdCoreParams& p = g_phmd_core_params;
    if (!p.has_custom) [[likely]] {
        eval_pure_coulomb(T_v, max_m, F_out);
        return;
    }
    if (p.kernel != nullptr) {
        alignas(32) double T_lanes[4], rho_lanes[4];
        _mm256_store_pd(T_lanes, T_v);
        _mm256_store_pd(rho_lanes, rho_v);
        alignas(32) double F_lanes[4][kBoysMaxM + 1];
        for (int lane = 0; lane < 4; ++lane) {
            kernel_core_integrals(*p.kernel, rho_lanes[lane], T_lanes[lane], max_m, F_lanes[lane]);
        }
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] = _mm256_set_pd(F_lanes[3][m], F_lanes[2][m], F_lanes[1][m], F_lanes[0][m]);
        }
        return;
    }
    if (p.full_scale != 0.0) {
        eval_pure_coulomb(T_v, max_m, F_out);
        if (p.full_scale != 1.0) {
            const PhmdSimd fs = phmd_broadcast(p.full_scale);
            for (int m = 0; m <= max_m; ++m) F_out[m] *= fs;
        }
    } else {
        for (int m = 0; m <= max_m; ++m) F_out[m] = phmd_broadcast(0.0);
    }
    if (p.erf_scale != 0.0 && p.omega2 > 0.0) {
        const PhmdSimd w2 = phmd_broadcast(p.omega2);
        const PhmdSimd theta2 = w2 / (w2 + rho_v);
        PhmdSimd F_lr[kBoysMaxM + 1];
        eval_pure_coulomb(theta2 * T_v, max_m, F_lr);
        PhmdSimd s = p.erf_scale * phmd_sqrt(theta2);
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] += s * F_lr[m];
            s *= theta2;
        }
    }
#else
    boys_func_maybe_lr_simd(T_v, rho_v, max_m, F_out);
#endif
}

// Pople-Hehre (PH) primitive-pair struct. Holds only exponent/coefficient
// data; Hermite E coefficients are computed on the fly in the rotated frame
// inside the PH+MD kernel (paper Eq. 13/14), where many terms collapse to
// zero (bra x/y axes have PA=PB=0; ket y axis has QC=QD=0).
//
// `exi`, `exj` are the primitive exponents on shells 1 (bra/center A) and 2
// (bra/center B) respectively. `scale` = ci*cj*exp(-ea), no pi^2.5 factor
// (the kernel applies it once per quartet). `norm_ab_base` uses
// cart_norm_base, which is the same value for all Cartesian components of a
// given (a, b) primitive pair. The last three fields cache scalar values used
// in the PH+MD primitive loops so generated kernels do not repeat divisions.
struct PrimPairD {
    double zeta;                 // exi + exj
    double exi;                  // exponent on center A (shell 1)
    double exj;                  // exponent on center B (shell 2)
    double scale;                // ci * cj * exp(-ea)
    double norm_ab_base;         // cart_norm_base(exi, la) * cart_norm_base(exj, lb)
    double inv_zeta;             // 1 / zeta
    double exj_over_zeta;        // exj / zeta
    double scale_norm_over_zeta; // scale * norm_ab_base / zeta
};

inline void finalize_prim_pair_d(PrimPairD& pp)
{
    pp.inv_zeta = 1.0 / pp.zeta;
    pp.exj_over_zeta = pp.exj * pp.inv_zeta;
    pp.scale_norm_over_zeta = pp.scale * pp.norm_ab_base * pp.inv_zeta;
}

struct PhmdSimdPairD {
    PhmdSimd zeta;
    PhmdSimd inv_zeta;
    PhmdSimd exj_over_zeta;
    PhmdSimd scale_norm_over_zeta;
};

inline PhmdSimdPairD load_prim_pair_d_phmd4(const PrimPairD* p) noexcept
{
    return {
        phmd_make4(p[0].zeta, p[1].zeta, p[2].zeta, p[3].zeta),
        phmd_make4(p[0].inv_zeta, p[1].inv_zeta, p[2].inv_zeta, p[3].inv_zeta),
        phmd_make4(p[0].exj_over_zeta, p[1].exj_over_zeta, p[2].exj_over_zeta, p[3].exj_over_zeta),
        phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                   p[2].scale_norm_over_zeta, p[3].scale_norm_over_zeta),
    };
}

inline PhmdSimdPairD load_prim_pair_d_phmd_tail(const PrimPairD* p, int rem) noexcept
{
    const PrimPairD& p0 = p[0];
    const PrimPairD& p1 = p[1];
    if (rem == 2) {
        return {
            phmd_make4(p0.zeta, p1.zeta, p1.zeta, p1.zeta),
            phmd_make4(p0.inv_zeta, p1.inv_zeta, p1.inv_zeta, p1.inv_zeta),
            phmd_make4(p0.exj_over_zeta, p1.exj_over_zeta, p1.exj_over_zeta, p1.exj_over_zeta),
            phmd_make4(p0.scale_norm_over_zeta, p1.scale_norm_over_zeta, 0.0, 0.0),
        };
    }
    const PrimPairD& p2 = p[2];
    return {
        phmd_make4(p0.zeta, p1.zeta, p2.zeta, p2.zeta),
        phmd_make4(p0.inv_zeta, p1.inv_zeta, p2.inv_zeta, p2.inv_zeta),
        phmd_make4(p0.exj_over_zeta, p1.exj_over_zeta, p2.exj_over_zeta, p2.exj_over_zeta),
        phmd_make4(p0.scale_norm_over_zeta, p1.scale_norm_over_zeta, p2.scale_norm_over_zeta, 0.0),
    };
}

inline PhmdSimd load_scale_norm_phmd4(const PrimPairD* p) noexcept
{
    return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                      p[2].scale_norm_over_zeta, p[3].scale_norm_over_zeta);
}

inline PhmdSimd load_scale_norm_phmd_tail(const PrimPairD* p, int rem) noexcept
{
    if (rem == 2) {
        return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta, 0.0, 0.0);
    }
    return phmd_make4(p[0].scale_norm_over_zeta, p[1].scale_norm_over_zeta,
                      p[2].scale_norm_over_zeta, 0.0);
}

// Fixed-order SP shell-pair primitive data for the full (SP|SP|SP|SP)
// grouped kernel.  The two shells of the pair are not angular-canonicalized:
// component scales are stored in caller order as [s/s, s/p, p/s, p/p].
struct SpPrimPairD {
    double zeta;                       // exi + exj
    double exi;                        // exponent on center A (shell 1)
    double exj;                        // exponent on center B (shell 2)
    double inv_zeta;                   // 1 / zeta
    double exj_over_zeta;              // exj / zeta
    double scale_norm_over_zeta[4];    // coeff * norm(base) * exp(-ea) / zeta
};

// Fixed-order SP primitive-pair data for the direct first-derivative
// (SP,SP|SP,SP) contraction kernel.  Unlike SpPrimPairD this keeps the
// two center component coefficients separate because a derivative on either
// center changes only that center's polynomial coefficient.
struct SpDerivPrimPairD {
    double zeta;             // exi + exj
    double exi;              // exponent on center A (shell 1)
    double exj;              // exponent on center B (shell 2)
    double inv_zeta;         // 1 / zeta
    double exp_ab;           // exp(-exi*exj/zeta * |AB|^2)
    double product_center[3]; // Gaussian product center P
    double x_first[3];       // P - A
    double x_second[3];      // P - B
    double coeff_first[4];   // contracted coeff * Cartesian norm, [s,px,py,pz]
    double coeff_second[4];  // contracted coeff * Cartesian norm, [s,px,py,pz]
};

// PhRotation: per-quartet rotation data. Shell centers A (i-center) and
// C (k-center) are translated so A is at the origin of the rotated frame.
// In that frame: I = (0,0,0), J = (0,0,rij), K = xyzik, L = K + KL_rotated
// where KL_rotated = (xzkl[0], 0, xzkl[1]) since KL has no y-component by
// construction. `rot` is the global->rotated rotation matrix in row-major
// convention: its rows are the new x, y, z axes expressed in the global
// frame, so v_rotated[a] = sum_b rot[a][b] * v_global[b].
//
// To rotate integrals back to the global frame, the 6x6 d-shell rotation
// matrix rot2 is built from the tensor square of `rot` (see
// build_d_rotation_matrix).
struct PhRotation {
    double rot[3][3];    // 3x3 global->rotated rotation (rows = new axes)
    double xyzik[3];     // I->K vector in rotated frame (xyzik[1] != 0 in general)
    double xzkl[2];      // KL in rotated frame: (rkl*sinph, rkl*cosph)
    double rij;          // |IJ|
    double rkl;          // |KL|
};

// Largest output among currently generated PH+MD kernels. The derivative hot
// path includes (32|22), whose Cartesian size is 10 * 6 * 6 * 6 = 2160.
inline constexpr int kPhmdMaxGeneratedQuartetSize = 2160;
// Spherical counterpart for the same shell quartet: 7 * 5 * 5 * 5 = 875.
inline constexpr int kPhmdMaxGeneratedSphericalQuartetSize = 875;

// PH-rotated kernels generated by tools/gen_eri_kernels.py d_kern_ph_L<N>
// (output: src/engine/generated/md_d_kern_ph_L<N>.cpp). Output is in the
// rotated frame; the caller applies the inverse rotation (see
// apply_phmd_rotation_back in src/engine/eri_quartet.cpp) to return to the
// global frame.
void compute_eri_0000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_1111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3000_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3010_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3100_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3011_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3020_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3110_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3200_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3021_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3030_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3111_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3120_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3210_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3300_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_2230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3121_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3130_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3211_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3220_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3310_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3221_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3230_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3311_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3320_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3122_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3131_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);
void compute_eri_3222_ph(const PrimPairD*, int, const PrimPairD*, int, const PhRotation&, double*);

// Batched (raised+lowered) PH+MD pair declarations and unified dispatcher
// (auto-generated by tools/gen_eri_kernels.py pair_dispatch_header).
#include "generated/phmd_pair_dispatch.inc"

// True iff the canonical (la, lb, lc, ld) quartet has a fully-unrolled
// PH+MD kernel available. This includes all canonical ssss..dddd quartets
// and selected f-containing quartets through the derivative hot set; higher
// f quartets stay on the Rys+HRR path.
// Canonicalization (la>=lb, lc>=ld, (la+lb)>=(lc+ld), tie-break la>=lc) must
// have been applied by the caller before querying.
inline bool phmd_has_kernel(int la, int lb, int lc, int ld)
{
    if (la < 0 || la > 3 || lb < 0 || lb > 3 ||
        lc < 0 || lc > 3 || ld < 0 || ld > 3) {
        return false;
    }
    const int type = ((la*4+lb)*4+lc)*4+ld;
    switch (type) {
        // 21 canonical ssss..dddd types.
        case 0:   case 64:  case 68:  case 80:  case 84:  case 85:
        case 128: case 132: case 133: case 136:
        case 144: case 148: case 149: case 152: case 153:
        case 160: case 164: case 165: case 168: case 169: case 170:
            return true;
        // 19 selected canonical f-containing types, L_total <= 7.
        case 192:
        case 196: case 208:
        case 197: case 200: case 212: case 224:
        case 201: case 204: case 213: case 216: case 228: case 240:
        case 172: case 217: case 220: case 229: case 232: case 244:
        // Hot derivative f-containing types.
        case 233: case 236: case 245: case 248:
        case 218: case 221: case 234:
            return true;
        default:
            return false;
    }
}

bool apply_phmd_spd_rotation_back_generated(
    const PhRotation& ph,
    int la, int lb, int lc, int ld,
    const double* rotated,
    double* global);

bool apply_phmd_spdf_rotation_back_generated(
    const PhRotation& ph,
    int la, int lb, int lc, int ld,
    const double* rotated,
    double* global);

inline void dispatch_kernel_d_ph(
    const PrimPairD* bra, int n_bra,
    const PrimPairD* ket, int n_ket,
    int la, int lb, int lc, int ld,
    const PhRotation& ph,
    double* result_rotated)
{
    const int type = ((la*4+lb)*4+lc)*4+ld;
    switch(type){
      case 0:   compute_eri_0000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 64:  compute_eri_1000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 68:  compute_eri_1010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 80:  compute_eri_1100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 84:  compute_eri_1110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 85:  compute_eri_1111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 128: compute_eri_2000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 132: compute_eri_2010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 133: compute_eri_2011_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 136: compute_eri_2020_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 144: compute_eri_2100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 148: compute_eri_2110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 149: compute_eri_2111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 152: compute_eri_2120_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 153: compute_eri_2121_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 160: compute_eri_2200_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 164: compute_eri_2210_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 165: compute_eri_2211_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 168: compute_eri_2220_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 169: compute_eri_2221_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 170: compute_eri_2222_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 192: compute_eri_3000_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 196: compute_eri_3010_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 208: compute_eri_3100_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 197: compute_eri_3011_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 200: compute_eri_3020_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 212: compute_eri_3110_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 224: compute_eri_3200_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 201: compute_eri_3021_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 204: compute_eri_3030_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 213: compute_eri_3111_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 216: compute_eri_3120_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 228: compute_eri_3210_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 240: compute_eri_3300_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 172: compute_eri_2230_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 217: compute_eri_3121_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 220: compute_eri_3130_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 229: compute_eri_3211_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 232: compute_eri_3220_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 244: compute_eri_3310_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 233: compute_eri_3221_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 236: compute_eri_3230_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 245: compute_eri_3311_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 248: compute_eri_3320_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 218: compute_eri_3122_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 221: compute_eri_3131_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      case 234: compute_eri_3222_ph(bra,n_bra,ket,n_ket,ph,result_rotated); break;
      default: break;
    }
}

}  // namespace gtoint::engine
