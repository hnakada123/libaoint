// SPDX-License-Identifier: Apache-2.0

#pragma once

// Boys function evaluation (scalar and 4-lane SIMD) backed by the shared
// degree-7 Chebyshev grid table in src/engine/generated/boys_grid_cheb_data.cpp.
// Separated from md_eri_simd.hpp so one-electron integrals, general kernels,
// and the table TU do not depend on the PH+MD ERI kernel declarations.

#include "math_tables.hpp"
#include "pod_tables.hpp"
#include "simd.hpp"

#include <algorithm>
#include <cmath>

namespace libaoint::engine {

static_assert(kBoysOrder == 7, "Unrolled degree-7 Boys evaluators require kBoysOrder == 7");

alignas(64) extern const double boys_grid_cheb[kBoysNGrid][kBoysMaxM + 1][kBoysOrder + 1];

// Fast scalar Boys F_m(T) for m = 0..max_m (max_m <= kBoysMaxM).
// Uses the Chebyshev grid for T < 40 and the asymptotic recurrence for T >= 40.
inline void boys_func_scalar(double T, int max_m, double* F) noexcept
{
    if (!(T >= 1.0e-15)) [[unlikely]] {
        if (std::isnan(T)) {
            for (int m = 0; m <= max_m; ++m) F[m] = T;
            return;
        }
        for (int m = 0; m <= max_m; ++m) F[m] = 1.0 / (2 * m + 1);
        return;
    }
    if (!(T < kBoysTMax)) {
        F[0] = 0.5 * std::sqrt(kPi / T);
        const double inv2T = 0.5 / T;
        for (int m = 0; m < max_m; ++m) F[m + 1] = F[m] * (2 * m + 1) * inv2T;
        return;
    }
    const double scaled = T * kBoysInvDelta;
    const int ig = std::min(static_cast<int>(scaled), kBoysNGrid - 1);
    const double t = scaled - static_cast<double>(ig);
    for (int m = 0; m <= max_m; ++m) {
        const double* c = boys_grid_cheb[ig][m];
        double s = c[7];
        s = c[6] + t * s;
        s = c[5] + t * s;
        s = c[4] + t * s;
        s = c[3] + t * s;
        s = c[2] + t * s;
        s = c[1] + t * s;
        s = c[0] + t * s;
        F[m] = s;
    }
}

// Exact upward recurrence for T in [kBoysTMax, kBoysExactMidRangeTMax):
// F_0 = 0.5 * sqrt(pi / T) (erf(sqrt(T)) == 1 to machine precision for T >= 40)
// and F_{m+1} = ((2m + 1) F_m - exp(-T)) / (2T) is stable since (2m+1)/(2T) < 1.
inline void boys_func_exact_midrange(double T, int max_m, double* F) noexcept
{
    const double inv2T = 0.5 / T;
    const double exp_mT = fast_exp_scalar(-T);
    F[0] = 0.5 * std::sqrt(kPi / T);
    for (int m = 0; m < max_m; ++m) {
        F[m + 1] = ((2 * m + 1) * F[m] - exp_mT) * inv2T;
    }
}

// Scalar Boys F_m(T) (max_m <= kBoysMaxM) with full double precision across
// the [40, 72) transition region (used by 1-electron nuclear attraction and
// general two-body core integrals).
inline void boys_func_exact_scalar(double T, int max_m, double* F) noexcept
{
    if (T >= kBoysTMax && T < kBoysExactMidRangeTMax) {
        boys_func_exact_midrange(T, max_m, F);
        return;
    }
    boys_func_scalar(T, max_m, F);
}

// 4-lane SIMD Boys F_m(T) for m = 0..max_m (max_m <= kBoysMaxM):
//   * Fast path 1 (AVX2, all 4 lanes in [1e-15, kBoysTMax)): 2x2 SSE/AVX row
//     loads + unpacks (avoiding microcoded vgatherdpd) + 7th-order Horner FMA.
//   * Fast path 2 (AVX2, all 4 lanes >= kBoysTMax): SIMD div + sqrt + upward
//     asymptotic recurrence.
//   * Fallback (mixed/tiny lanes or non-AVX2): per-lane boys_func_scalar.
inline void boys_func_vec4(Vec4d T_v, int max_m, Vec4d* __restrict__ F_out) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d Tv = T_v.raw();
    const __m256d v_tmax = _mm256_set1_pd(kBoysTMax);
    const __m256d in_grid = _mm256_and_pd(
        _mm256_cmp_pd(Tv, _mm256_set1_pd(1.0e-15), _CMP_GE_OQ),
        _mm256_cmp_pd(Tv, v_tmax, _CMP_LT_OQ));
    if (_mm256_movemask_pd(in_grid) == 0xF) [[likely]] {
        const __m256d scaled = _mm256_mul_pd(Tv, _mm256_set1_pd(kBoysInvDelta));
        const __m128i ig_i32 = _mm256_cvttpd_epi32(scaled);
        const __m256d tv = _mm256_sub_pd(scaled, _mm256_cvtepi32_pd(ig_i32));
        alignas(16) int ig[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(ig), ig_i32);
        const auto& row0 = boys_grid_cheb[ig[0]];
        const auto& row1 = boys_grid_cheb[ig[1]];
        const auto& row2 = boys_grid_cheb[ig[2]];
        const auto& row3 = boys_grid_cheb[ig[3]];
        const Vec4d tv_v = Vec4d::from_raw(tv);
        for (int m = 0; m <= max_m; ++m) {
            F_out[m] = cheb7_eval_vec4(tv_v, row0[m], row1[m], row2[m], row3[m]);
        }
        return;
    }
    if (_mm256_movemask_pd(_mm256_cmp_pd(Tv, v_tmax, _CMP_GE_OQ)) == 0xF) {
        const __m256d invT = _mm256_div_pd(_mm256_set1_pd(1.0), Tv);
        const __m256d inv2T = _mm256_mul_pd(_mm256_set1_pd(0.5), invT);
        __m256d fm = _mm256_mul_pd(
            _mm256_set1_pd(0.5), _mm256_sqrt_pd(_mm256_mul_pd(_mm256_set1_pd(kPi), invT)));
        F_out[0] = Vec4d::from_raw(fm);
        for (int m = 0; m < max_m; ++m) {
            fm = _mm256_mul_pd(
                fm, _mm256_mul_pd(_mm256_set1_pd(static_cast<double>(2 * m + 1)), inv2T));
            F_out[m + 1] = Vec4d::from_raw(fm);
        }
        return;
    }
#endif
    alignas(32) double T_lanes[4];
    T_v.store(T_lanes);
    alignas(32) double F_lanes[4][kBoysMaxM + 1];
    for (int lane = 0; lane < 4; ++lane) {
        boys_func_scalar(T_lanes[lane], max_m, F_lanes[lane]);
    }
    for (int m = 0; m <= max_m; ++m) {
        F_out[m] = Vec4d::make(F_lanes[0][m], F_lanes[1][m], F_lanes[2][m], F_lanes[3][m]);
    }
}

// 4-lane SIMD Boys F_m(T) for m = 0..max_m (max_m <= kBoysMaxM) with full IEEE
// double precision across the [kBoysTMax, kBoysExactMidRangeTMax) transition
// region (delegating to `boys_func_vec4` when no lane lies in [40, 72)).
inline void boys_func_exact_vec4(Vec4d T_v, int max_m, Vec4d* __restrict__ F_out) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d Tv = T_v.raw();
    const __m256d v_tmax = _mm256_set1_pd(kBoysTMax);
    const __m256d ge_tmax = _mm256_cmp_pd(Tv, v_tmax, _CMP_GE_OQ);
    const __m256d in_mid = _mm256_and_pd(
        ge_tmax, _mm256_cmp_pd(Tv, _mm256_set1_pd(kBoysExactMidRangeTMax), _CMP_LT_OQ));
    if (_mm256_movemask_pd(in_mid) == 0) [[likely]] {
        boys_func_vec4(T_v, max_m, F_out);
        return;
    }
    if (_mm256_movemask_pd(ge_tmax) == 0xF) {
        const Vec4d invT = Vec4d(1.0) / T_v;
        const Vec4d inv2T = Vec4d(0.5) * invT;
        const Vec4d exp_mT = vec4_exp(-T_v);
        Vec4d fm = Vec4d(0.5) * vec4_sqrt(Vec4d(kPi) * invT);
        F_out[0] = fm;
        for (int m = 0; m < max_m; ++m) {
            fm = vec4_fmsub(Vec4d(static_cast<double>(2 * m + 1)), fm, exp_mT) * inv2T;
            F_out[m + 1] = fm;
        }
        return;
    }
#endif
    alignas(32) double T_lanes[4];
    T_v.store(T_lanes);
    alignas(32) double F_lanes[4][kBoysMaxM + 1];
    for (int lane = 0; lane < 4; ++lane) {
        boys_func_exact_scalar(T_lanes[lane], max_m, F_lanes[lane]);
    }
    for (int m = 0; m <= max_m; ++m) {
        F_out[m] = Vec4d::make(F_lanes[0][m], F_lanes[1][m], F_lanes[2][m], F_lanes[3][m]);
    }
}

inline void boys_func_exact_simd(double T, int max_m, double* __restrict__ F_out) noexcept
{
    boys_func_exact_scalar(T, max_m, F_out);
}
inline void boys_func_exact_simd(Vec4d T_v, int max_m, Vec4d* __restrict__ F_out) noexcept
{
    boys_func_exact_vec4(T_v, max_m, F_out);
}

}  // namespace libaoint::engine
