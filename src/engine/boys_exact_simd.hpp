// SPDX-License-Identifier: Apache-2.0

#pragma once

// 8-lane SIMD Boys function evaluators (`boys_func_vec8`,
// `boys_func_exact_vec8`), unified range-separated Coulomb (RSH) operator
// normalizer (`NormalizedRshOp`), and SimdReal-generic Hermite Coulomb seed
// builder (`eval_rsh_boys_scaled`).
// Scalar / 4-lane exact Boys evaluation lives in `boys_eval.hpp`, while pure
// 4/8-lane SIMD primitives live in `simd.hpp` and `simd512.hpp`.

#include "boys_eval.hpp"
#include "engine_types.hpp"
#include "simd512.hpp"

namespace libaoint::engine {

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

inline void boys_func_exact_simd(Vec8d T_v, int max_m, Vec8d* __restrict__ F_out) noexcept
{
    boys_func_exact_vec8(T_v, max_m, F_out);
}

// Pre-normalized range-separated Coulomb operator parameters:
//   full_scale / r + erf_scale * erf(sqrt(omega2) * r) / r
// handling negative, zero, infinite, and omega^2-overflowing omega once.
struct NormalizedRshOp {
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega2 = 0.0;
    bool has_full = true;
    bool has_lr = false;

    static NormalizedRshOp from_scales(double full_s, double erf_s, double omega) noexcept
    {
        NormalizedRshOp op{};
        op.omega2 = normalize_rsh_scales(full_s, erf_s, omega);
        op.full_scale = full_s;
        op.erf_scale = erf_s;
        op.has_full = (op.full_scale != 0.0);
        op.has_lr = (op.erf_scale != 0.0 && op.omega2 > 0.0);
        return op;
    }

    static NormalizedRshOp from_config(const QuartetConfig& cfg) noexcept
    {
        return from_scales(cfg.full_scale, cfg.erf_scale, cfg.omega);
    }

    constexpr bool is_zero() const noexcept { return !has_full && !has_lr; }
};

// Evaluates Hermite Coulomb seed vector across `double`, `Vec4d`, or `Vec8d`:
//   G_out[m] = pref_v * (full_scale * (-2 rho)^m F_m(T)
//                      + erf_scale * theta * (-2 rho theta^2)^m F_m(theta^2 T))
// for m = 0..L (L <= kBoysMaxM) with full double precision across all T >= 0.
template <SimdReal V>
inline void eval_rsh_boys_scaled(
    int L,
    V rho_v,
    V T_v,
    V pref_v,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    V* __restrict__ G_out) noexcept
{
    const V neg2r_v = V(-2.0) * rho_v;
    V F_v[kBoysMaxM + 1];

    if (has_full) {
        boys_func_exact_simd(T_v, L, F_v);
        V fac = pref_v * V(full_scale);
        for (int m = 0; m <= L; ++m) {
            G_out[m] = fac * F_v[m];
            fac *= neg2r_v;
        }
    } else {
        for (int m = 0; m <= L; ++m) G_out[m] = V(0.0);
    }
    if (has_lr) {
        const V omega2_v(omega2);
        const V theta2_v = omega2_v / (omega2_v + rho_v);
        boys_func_exact_simd(theta2_v * T_v, L, F_v);
        V fac = pref_v * V(erf_scale) * simd_sqrt(theta2_v);
        const V step_v = neg2r_v * theta2_v;
        for (int m = 0; m <= L; ++m) {
            G_out[m] = simd_fmadd(fac, F_v[m], G_out[m]);
            fac *= step_v;
        }
    }
}

template <SimdReal V>
inline void eval_rsh_boys_scaled(
    int L, V rho_v, V T_v, V pref_v, const NormalizedRshOp& op, V* __restrict__ G_out) noexcept
{
    eval_rsh_boys_scaled<V>(
        L, rho_v, T_v, pref_v,
        op.has_full, op.full_scale, op.has_lr, op.erf_scale, op.omega2, G_out);
}

inline void eval_rsh_boys_scaled_vec4(
    int L,
    Vec4d rho_v,
    Vec4d T_v,
    Vec4d pref_v,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    Vec4d* __restrict__ G_out) noexcept
{
    eval_rsh_boys_scaled<Vec4d>(
        L, rho_v, T_v, pref_v, has_full, full_scale, has_lr, erf_scale, omega2, G_out);
}

}  // namespace libaoint::engine
