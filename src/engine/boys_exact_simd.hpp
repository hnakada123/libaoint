// SPDX-License-Identifier: Apache-2.0

#pragma once

// Full-double-precision 4-lane SIMD Boys evaluation (`boys_func_exact_vec4`)
// across the [40, 72) transition region, range-separated Coulomb core-vector
// builder (`eval_rsh_boys_scaled_vec4`), and uniform scalar / Vec4d math
// overloads (`simd_fmadd`, `simd_sqrt`, `simd_exp`, `boys_func_exact_simd`).
//
// Kept separate from `boys_eval.hpp` so the generated PH+MD ERI kernel TUs do
// not depend on these helpers.

#include "boys_eval.hpp"
#include "simd.hpp"

#include <cmath>

namespace libaoint::engine {

// 4-lane SIMD Boys F_m(T) for m = 0..max_m (max_m <= kBoysMaxM) with full
// IEEE double precision across the [kBoysTMax, kBoysExactMidRangeTMax)
// transition region:
//   * Fast path 1 (no lane in [40, 72)): delegates directly to `boys_func_vec4`.
//   * Fast path 2 (all 4 lanes >= 40, at least one in [40, 72)): 4-lane SIMD
//     exact upward recurrence using `vec4_exp(-T_v)`:
//       F_0 = 0.5 * sqrt(pi / T),  F_{m+1} = ((2m + 1) F_m - exp(-T)) / (2T),
//     which is unconditionally stable for m <= 15 and T >= 40.
//   * Mixed (< 40 combined with [40, 72)): per-lane `boys_func_exact_scalar`.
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

// Evaluates 4-lane Hermite Coulomb seed vector
//   G_out[m] = pref_v * (full_scale * (-2 rho)^m F_m(T)
//                      + erf_scale * theta * (-2 rho theta^2)^m F_m(theta^2 T))
// for m = 0..L (L <= kBoysMaxM) with full double precision across all T >= 0.
inline void eval_rsh_boys_scaled_vec4(
    int L,
    Vec4d rho_v,
    Vec4d T_v,
    Vec4d pref_v,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    Vec4d* __restrict__ G_out) noexcept
{
    for (int m = 0; m <= L; ++m) G_out[m] = Vec4d(0.0);
    const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
    Vec4d F_v[kBoysMaxM + 1];

    if (has_full) {
        boys_func_exact_vec4(T_v, L, F_v);
        Vec4d fac = pref_v * Vec4d(full_scale);
        for (int m = 0; m <= L; ++m) {
            G_out[m] = vec4_fmadd(fac, F_v[m], G_out[m]);
            fac *= neg2r_v;
        }
    }
    if (has_lr) {
        const Vec4d omega2_v(omega2);
        const Vec4d theta2_v = omega2_v / (omega2_v + rho_v);
        boys_func_exact_vec4(theta2_v * T_v, L, F_v);
        Vec4d fac = pref_v * Vec4d(erf_scale) * vec4_sqrt(theta2_v);
        const Vec4d step_v = neg2r_v * theta2_v;
        for (int m = 0; m <= L; ++m) {
            G_out[m] = vec4_fmadd(fac, F_v[m], G_out[m]);
            fac *= step_v;
        }
    }
}

// Uniform scalar / Vec4d math overloads (`Vec8d` overloads are added in `simd512.hpp`).
inline double simd_fmadd(double a, double b, double c) noexcept { return std::fma(a, b, c); }
inline Vec4d  simd_fmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fmadd(a, b, c); }
inline double simd_fmsub(double a, double b, double c) noexcept { return std::fma(a, b, -c); }
inline Vec4d  simd_fmsub(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fmsub(a, b, c); }
inline double simd_fnmadd(double a, double b, double c) noexcept { return std::fma(-a, b, c); }
inline Vec4d  simd_fnmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fnmadd(a, b, c); }

inline double simd_sqrt(double x) noexcept { return std::sqrt(x); }

inline double simd_exp(double x) noexcept { return fast_exp_scalar(x); }
inline Vec4d  simd_exp(Vec4d  x) noexcept { return vec4_exp(x); }

inline void boys_func_exact_simd(double T, int max_m, double* __restrict__ F_out) noexcept
{
    boys_func_exact_scalar(T, max_m, F_out);
}
inline void boys_func_exact_simd(Vec4d T_v, int max_m, Vec4d* __restrict__ F_out) noexcept
{
    boys_func_exact_vec4(T_v, max_m, F_out);
}

}  // namespace libaoint::engine
