// SPDX-License-Identifier: Apache-2.0
//
// Core integrals G_n(rho, T) of the two-body kernels (Coulomb / Boys, erf,
// Gaussian geminals, delta, r12, Yukawa, Slater) for both scalar evaluation
// (`boys_core_integrals`, `yukawa_core_integrals`, `kernel_core_integrals`)
// and 4-lane SIMD evaluation (`kernel_core_integrals_phmd4`).
//
// Yukawa core integrals:
//     G_m(T, U) = int_0^1 t^(2m) exp(-T t^2 + U (1 - 1/t^2)) dt,
// satisfying the three-term recurrence
//     2U G_(k-1) + (2k + 1) G_k - 2T G_(k+1) = exp(-T)                    (*)
// with closed forms for G_-1 and G_0 in terms of erfcx.
//
// Regimes:
//   * T - U >= mmax + 12: upwards recurrence from closed forms.
//   * U - T <= 2.8: boundary value problem from G_-1 (division-free
//     projective recurrence for T <= 30, mmax <= 20; unconditionally stable
//     Thomas tridiagonal elimination for large T or mmax > 20).
//   * U - T > 2.8: 28-point Gauss-Legendre quadrature at K = min(floor(U-T-1/2), mmax),
//     downwards recurrence to k = 0, and BVP above K + 1 if K + 1 <= mmax.

#include "two_body_core.hpp"
#include "boys_exact_simd.hpp"
#include "engine_scratch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr double kSqrtPi = 1.772453850905516027298167483341145182798;
constexpr double kInvLn2 = 1.442695040888963407359924681001892137427;
constexpr double kLn2HiS = 0.69314718055966295651160180568695068359375;
constexpr double kLn2LoS = 2.8235290563031577122588448175013436025525e-13;

#include "generated/fast_yukawa_tables.inc"

// ---------------------------------------------------------------------------
// Generic small helpers shared by scalar and Vec4d paths
// ---------------------------------------------------------------------------
template <class T>
inline T pow_uint(T base, int exp) noexcept
{
    T res(1.0);
    int e = exp;
    T b = base;
    while (e > 0) {
        if ((e & 1) != 0) res = res * b;
        b = b * b;
        e >>= 1;
    }
    return res;
}

inline double core_fmadd(double a, double b, double c) noexcept { return std::fma(a, b, c); }
inline Vec4d  core_fmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fmadd(a, b, c); }
inline double core_fnmadd(double a, double b, double c) noexcept { return std::fma(-a, b, c); }
inline Vec4d  core_fnmadd(Vec4d  a, Vec4d  b, Vec4d  c) noexcept { return vec4_fnmadd(a, b, c); }

template <int N>
struct GaussLegendreRule {
    alignas(32) double x[N];
    alignas(32) double w[N];
};

template <int N>
inline const GaussLegendreRule<N>& gauss_legendre_rule()
{
    static const GaussLegendreRule<N> rule = [] {
        GaussLegendreRule<N> g{};
        const long double pi = 3.141592653589793238462643383279502884L;
        for (int i = 0; i < N; ++i) {
            long double z = std::cos(pi * (i + 0.75L) / (N + 0.5L));
            long double dp = 0;
            for (int it = 0; it < 100; ++it) {
                long double p0 = 1, p1 = z;
                for (int k = 2; k <= N; ++k) {
                    const long double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = N * (z * p1 - p0) / (z * z - 1);
                const long double dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-19L) break;
            }
            g.x[i] = static_cast<double>(0.5L * (1 + z));
            g.w[i] = static_cast<double>(1 / ((1 - z * z) * dp * dp));
        }
        return g;
    }();
    return rule;
}

inline double exact_pow2_inv_scale(double bound) noexcept
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &bound, 8);
    int exp2 = static_cast<int>((bits >> 52) & 0x7FF) - 1023 + 1;
    if (exp2 < 4) exp2 = 4;
    if (exp2 > 500) exp2 = 500;
    const std::uint64_t inv_bits = static_cast<std::uint64_t>(1023 - exp2) << 52;
    double s = 0.0;
    std::memcpy(&s, &inv_bits, 8);
    return s;
}

// ---------------------------------------------------------------------------
// Fast Chebyshev exp & erfcx (scalar + Vec4d)
// ---------------------------------------------------------------------------
inline double fast_exp_compensated_scalar(double x_hi, double x_lo) noexcept
{
    if (!(x_hi > -745.2)) return std::isnan(x_hi) ? x_hi : 0.0;
    if (x_hi >= 709.782712893384) return std::numeric_limits<double>::infinity();
    const double n_d = std::nearbyint(x_hi * kInvLn2);
    const double r = ((x_hi - n_d * kLn2HiS) + x_lo) - n_d * kLn2LoS;
    const auto* c = kExpPoly;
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

inline double fast_erfcx_scalar(double x) noexcept
{
    if (x >= 0.0 && x < 8.0) {
        const double scaled = x * 16.0;
        const int ig = std::min(static_cast<int>(scaled), 127);
        const double u = scaled - static_cast<double>(ig);
        const double* c = kErfcxGrid[ig];
        double s = c[7];
        s = std::fma(s, u, c[6]);
        s = std::fma(s, u, c[5]);
        s = std::fma(s, u, c[4]);
        s = std::fma(s, u, c[3]);
        s = std::fma(s, u, c[2]);
        s = std::fma(s, u, c[1]);
        s = std::fma(s, u, c[0]);
        return s;
    }
    if (!(x >= 0.0)) {
        return std::isnan(x) ? x : (std::exp(x * x) * std::erfc(x));
    }
    if (x > 1.0e150) return 0.0;
    const double inv_x = 1.0 / x;
    const double t = 8.0 * inv_x;
    const double z = t * t;
    const double* c = kErfcxAsymp;
    double s = c[8];
    s = std::fma(s, z, c[7]);
    s = std::fma(s, z, c[6]);
    s = std::fma(s, z, c[5]);
    s = std::fma(s, z, c[4]);
    s = std::fma(s, z, c[3]);
    s = std::fma(s, z, c[2]);
    s = std::fma(s, z, c[1]);
    s = std::fma(s, z, c[0]);
    return s * inv_x;
}

inline Vec4d fast_exp_compensated_vec4(Vec4d x_hi_v, Vec4d x_lo_v) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    const __m256d x_hi = x_hi_v.raw();
    const __m256d x_lo = x_lo_v.raw();
    const __m256d v_min = _mm256_set1_pd(-745.2);
    const __m256d v_max = _mm256_set1_pd(709.782712893384);
    const __m256d x_clamped = _mm256_min_pd(_mm256_max_pd(x_hi, v_min), v_max);
    const __m256d n_d = _mm256_round_pd(
        _mm256_mul_pd(x_clamped, _mm256_set1_pd(kInvLn2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_add_pd(libaoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kLn2HiS), x_clamped), x_lo);
    r = libaoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kLn2LoS), r);

    __m256d p = _mm256_set1_pd(kExpPoly[11]);
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[10]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[9]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[8]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[7]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[6]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[5]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[4]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[3]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[2]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[1]));
    p = libaoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[0]));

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
    const __m256d underflow_mask = _mm256_cmp_pd(x_hi, v_min, _CMP_GT_OQ);
    __m256d res = _mm256_and_pd(_mm256_mul_pd(_mm256_mul_pd(p, s1), s2), underflow_mask);
    const __m256d ovf_mask = _mm256_cmp_pd(x_hi, v_max, _CMP_GT_OQ);
    const __m256d nan_mask = _mm256_cmp_pd(x_hi, x_hi, _CMP_UNORD_Q);
    if (_mm256_movemask_pd(_mm256_or_pd(ovf_mask, nan_mask)) != 0) [[unlikely]] {
        res = _mm256_blendv_pd(
            res, _mm256_set1_pd(std::numeric_limits<double>::infinity()), ovf_mask);
        res = _mm256_blendv_pd(res, x_hi, nan_mask);
    }
    return Vec4d::from_raw(res);
#else
    alignas(32) double xh[4], xl[4], out[4];
    x_hi_v.store(xh);
    x_lo_v.store(xl);
    for (int i = 0; i < 4; ++i) out[i] = fast_exp_compensated_scalar(xh[i], xl[i]);
    return Vec4d::load(out);
#endif
}

#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)
inline Vec4d fast_erfcx_vec4(Vec4d x_v) noexcept
{
    const __m256d xv = x_v.raw();
    const __m256d in_grid = _mm256_and_pd(
        _mm256_cmp_pd(xv, _mm256_setzero_pd(), _CMP_GE_OQ),
        _mm256_cmp_pd(xv, _mm256_set1_pd(8.0), _CMP_LT_OQ));
    if (_mm256_movemask_pd(in_grid) == 0xF) [[likely]] {
        const __m256d scaled = _mm256_mul_pd(xv, _mm256_set1_pd(16.0));
        const __m128i ig_i32 = _mm256_cvttpd_epi32(scaled);
        const __m256d u = _mm256_sub_pd(scaled, _mm256_cvtepi32_pd(ig_i32));
        alignas(16) int ig[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(ig), ig_i32);
        const double* p0 = kErfcxGrid[ig[0]];
        const double* p1 = kErfcxGrid[ig[1]];
        const double* p2 = kErfcxGrid[ig[2]];
        const double* p3 = kErfcxGrid[ig[3]];

        auto load_pair = [](const double* a, const double* b, const double* c, const double* d,
                            int off, __m256d& lo, __m256d& hi) {
            const __m256d v02 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_load_pd(a + off)), _mm_load_pd(c + off), 1);
            const __m256d v13 = _mm256_insertf128_pd(
                _mm256_castpd128_pd256(_mm_load_pd(b + off)), _mm_load_pd(d + off), 1);
            lo = _mm256_unpacklo_pd(v02, v13);
            hi = _mm256_unpackhi_pd(v02, v13);
        };
        __m256d c0, c1, c2, c3, c4, c5, c6, c7;
        load_pair(p0, p1, p2, p3, 6, c6, c7);
        load_pair(p0, p1, p2, p3, 4, c4, c5);
        load_pair(p0, p1, p2, p3, 2, c2, c3);
        load_pair(p0, p1, p2, p3, 0, c0, c1);

        __m256d s = libaoint_mm256_fmadd_pd(c7, u, c6);
        s = libaoint_mm256_fmadd_pd(s, u, c5);
        s = libaoint_mm256_fmadd_pd(s, u, c4);
        s = libaoint_mm256_fmadd_pd(s, u, c3);
        s = libaoint_mm256_fmadd_pd(s, u, c2);
        s = libaoint_mm256_fmadd_pd(s, u, c1);
        return Vec4d::from_raw(libaoint_mm256_fmadd_pd(s, u, c0));
    }
    if (_mm256_movemask_pd(_mm256_cmp_pd(xv, _mm256_set1_pd(8.0), _CMP_GE_OQ)) == 0xF) {
        const __m256d inv_x = _mm256_div_pd(_mm256_set1_pd(1.0), xv);
        const __m256d t = _mm256_mul_pd(_mm256_set1_pd(8.0), inv_x);
        const __m256d z = _mm256_mul_pd(t, t);
        __m256d s = _mm256_set1_pd(kErfcxAsymp[8]);
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[7]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[6]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[5]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[4]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[3]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[2]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[1]));
        s = libaoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[0]));
        return Vec4d::from_raw(_mm256_mul_pd(s, inv_x));
    }
    alignas(32) double xl[4], yl[4];
    x_v.store(xl);
    for (int i = 0; i < 4; ++i) yl[i] = fast_erfcx_scalar(xl[i]);
    return Vec4d::load(yl);
}
#endif

// ---------------------------------------------------------------------------
// Yukawa BVP solvers:
//   * run_bvp_projective<T>: division-free projective solver shared by scalar
//     (T <= 30, mmax <= 20) and 4-lane SIMD paths.
//   * solve_bvp_tridiagonal: unconditionally stable Thomas tridiagonal solver
//     for arbitrary T and mmax (prevents projective underflow at T ~ U >> 100).
// ---------------------------------------------------------------------------
struct YukawaScratch {
    std::vector<double> d, y;
};

YukawaScratch& yukawa_scratch()
{
    return engine_scratch_slot<ScratchSlot::TwoBodyYukawa, YukawaScratch>();
}

template <class T>
inline void run_bvp_projective(
    T s, T T_v, T U_v, T expT, int N, int k0, T twoU_lower, int kmax,
    T* __restrict__ G) noexcept
{
    const T s_4TU  = (s * s) * (T(4.0) * T_v * U_v);
    const T s_expT = s * expT;
    const T s_2T   = s * (T_v + T_v);
    const T s_2U   = s * (U_v + U_v);

    T D_keep[24];
    T B_keep[24];
    T Dk2 = T(0.0);
    T Dk1 = T(1.0);
    T Bk1 = T(0.0);

    for (int k = N; k > kmax; --k) {
        const T sc_diag = s * T(static_cast<double>(2 * k + 1));
        const T Dk = core_fmadd(sc_diag, Dk1, s_4TU * Dk2);
        const T Bk = core_fmadd(s_expT, Dk1, s_2T * Bk1);
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
    }
    D_keep[kmax - k0 + 1] = Dk1;
    for (int k = kmax; k >= k0; --k) {
        const T sc_diag = s * T(static_cast<double>(2 * k + 1));
        const T Dk = core_fmadd(sc_diag, Dk1, s_4TU * Dk2);
        const T Bk = core_fmadd(s_expT, Dk1, s_2T * Bk1);
        D_keep[k - k0] = Dk;
        B_keep[k - k0] = Bk;
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
    }

    T gk = core_fnmadd(s * D_keep[1], twoU_lower, B_keep[0]) / D_keep[0];
    G[k0 + 1] = gk;
    for (int k = k0 + 1; k <= kmax; ++k) {
        const int idx = k - k0;
        gk = core_fnmadd(s_2U * D_keep[idx + 1], gk, B_keep[idx]) / D_keep[idx];
        G[k + 1] = gk;
    }
}

void solve_bvp_tridiagonal(double T, double U, double expT, double ratio, int k0, double lower,
                           int kmax, double* G)
{
    if (k0 > kmax) return;
    int N = kmax;
    if (T > 0.0) {
        double damping = 1.0;
        const double inv2T = 0.5 / T;
        while (damping < 1e18 && N < kmax + 20000) {
            ++N;
            const double c = (2 * N + 1) * inv2T;
            const double r = std::max(c, 0.5 * c + ratio);
            if (r > 1.0) damping *= r;
        }
    }
    const std::size_t n = static_cast<std::size_t>(N - k0 + 1);
    double d_stk[128];
    double y_stk[128];
    double* d_ptr = d_stk;
    double* y_ptr = y_stk;
    if (n > 128) {
        YukawaScratch& s = yukawa_scratch();
        if (s.d.size() < n) {
            s.d.resize(n);
            s.y.resize(n);
        }
        d_ptr = s.d.data();
        y_ptr = s.y.data();
    }
    // Elimination: d_k G_k - 2T G_(k+1) = y_k
    const double twoU = 2.0 * U;
    const double twoT = 2.0 * T;
    d_ptr[0] = 2 * k0 + 1;
    y_ptr[0] = expT - lower;
    for (std::size_t i = 1; i < n; ++i) {
        const double l = twoU / d_ptr[i - 1];
        d_ptr[i] = (2 * (k0 + static_cast<int>(i)) + 1) + l * twoT;
        y_ptr[i] = expT - l * y_ptr[i - 1];
    }
    double next = 0.0;
    const std::size_t keep = static_cast<std::size_t>(kmax - k0 + 1);
    for (std::size_t i = n; i-- > 0;) {
        next = (y_ptr[i] + twoT * next) / d_ptr[i];
        if (i < keep) G[k0 + static_cast<int>(i) + 1] = next;
    }
}

inline void solve_bvp_scalar(
    double T, double U, double expT, int k0, double twoU_lower, int kmax, double* G)
{
    if (k0 > kmax) return;
    if (T == 0.0) {
        double prev_2U = twoU_lower;
        for (int k = k0; k <= kmax; ++k) {
            const double gk = (1.0 - prev_2U) / static_cast<double>(2 * k + 1);
            G[k + 1] = gk;
            prev_2U = 2.0 * U * gk;
        }
        return;
    }
    // Projective scaling is division-free and guaranteed free of underflow
    // for T <= 30, kmax <= 20 (N <= 103).  Larger T or kmax use Thomas BVP.
    if (T <= 30.0 && kmax <= 20) [[likely]] {
        const int k_start = std::max(kmax, static_cast<int>(T) + 1);
        const int N = k_start + 22 + static_cast<int>(9.0 * std::sqrt(T));
        const double s = exact_pow2_inv_scale(
            static_cast<double>(2 * N + 2) + 4.0 * std::sqrt(T * U));
        run_bvp_projective<double>(s, T, U, expT, N, k0, twoU_lower, kmax, G);
        return;
    }
    solve_bvp_tridiagonal(T, U, expT, std::sqrt(U / T), k0, twoU_lower, kmax, G);
}

// ---------------------------------------------------------------------------
// Unified 28-point Gauss-Legendre quadrature for G_K and G_(K+1) (U - T > 2.8)
// ---------------------------------------------------------------------------
inline void yukawa_quadrature(double T, double U, double expT, int K,
                              double& GK, double& GK1) noexcept
{
    // Analytic upper limit solving w*(U - T + U*w)/(1+w) + K*w/(1+w) = cutoff,
    // which satisfies E(smax) >= cutoff tightly across all (T, U, K).
    constexpr double cutoff = 46.0;
    const double Bq = (U - T + static_cast<double>(K)) - cutoff;
    const double disc = std::hypot(Bq, 2.0 * std::sqrt(U) * std::sqrt(cutoff));
    const double wmax = (Bq >= 0.0) ? (2.0 * cutoff / (Bq + disc))
                                    : ((-Bq + disc) / (2.0 * U));
    const double sq1w = std::sqrt(1.0 + wmax);
    const double smax = std::min(0.999999999, wmax / (sq1w * (1.0 + sq1w)));

    const auto& gl = gauss_legendre_rule<28>();
    const Vec4d v_smax(smax);
    const Vec4d v_one(1.0);
    const Vec4d v_two(2.0);
    const Vec4d v_U(U);
    const Vec4d v_T(T);

    Vec4d acc0(0.0);
    Vec4d acc1(0.0);
    for (int i = 0; i < 28; i += 4) {
        const Vec4d s  = v_smax * Vec4d::load(gl.x + i);
        const Vec4d wv = Vec4d::load(gl.w + i);
        const Vec4d s2 = s * (v_two - s);
        const Vec4d t2 = v_one - s2;
        const Vec4d q  = (v_U * s2) / t2 - v_T * s2;
        const Vec4d ex = vec4_exp(-q);
        const Vec4d tk = pow_uint(t2, K);
        const Vec4d f  = wv * (tk * ex);
        acc0 += f;
        acc1 = vec4_fmadd(f, t2, acc1);
    }
    const double scale = expT * smax;
    GK  = scale * hsum(acc0);
    GK1 = scale * hsum(acc1);
}

// Unified scalar Yukawa evaluator for all mmax >= -1 (arguments pre-validated).
void yukawa_core_integrals_unchecked(double T, double U, int mmax, double* G)
{
    if (!std::isfinite(T) || !std::isfinite(U)) {
        for (int m = 0; m <= mmax + 1; ++m) G[m] = 0.0;
        return;
    }
    const double a = std::sqrt(T);
    const double b = std::sqrt(U);
    const double expT = fast_exp_scalar(-T);

    double E1 = 0.0;
    if (b >= a) {
        E1 = expT * fast_erfcx_scalar(b - a);
    } else {
        const double p_hi = (-2.0 * a) * b;
        const double p_lo = std::fma(-2.0 * a, b, -p_hi);
        const double s_hi = U + p_hi;
        const double v_ts = s_hi - U;
        const double s_lo = (U - (s_hi - v_ts)) + (p_hi - v_ts);
        const double corr = (b / a) * std::fma(-a, a, T) +
                            (b > 0.0 ? (a / b) * std::fma(-b, b, U) : 0.0);
        E1 = 2.0 * fast_exp_compensated_scalar(s_hi, s_lo + p_lo - corr) - expT * fast_erfcx_scalar(a - b);
    }
    const double E2 = expT * fast_erfcx_scalar(a + b);
    const double E_sum = E1 + E2;
    G[0] = (0.25 * kSqrtPi / b) * E_sum;
    const double twoU_Gm1 = 0.5 * kSqrtPi * b * E_sum;
    if (mmax < 0) return;

    if (T - U >= static_cast<double>(mmax) + 12.0) {
        G[1] = (0.25 * kSqrtPi / a) * (E1 - E2);
        const double inv2T = 0.5 / T;
        if (mmax >= 1) G[2] = (G[1] + twoU_Gm1 - expT) * inv2T;
        for (int k = 1; k < mmax; ++k) {
            G[k + 2] = (static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * U * G[k] - expT) * inv2T;
        }
        return;
    }

    if (U - T <= 2.8) {
        solve_bvp_scalar(T, U, expT, 0, twoU_Gm1, mmax, G);
        return;
    }

    const double k_est = std::floor(U - T - 0.5);
    const int K = (k_est >= static_cast<double>(mmax))
                      ? mmax
                      : ((k_est <= 0.0) ? 0 : static_cast<int>(k_est));
    double GK = 0.0, GK1 = 0.0;
    yukawa_quadrature(T, U, expT, K, GK, GK1);
    G[K + 1] = GK;
    double upper = GK1;
    const double inv2U = 0.5 / U;
    for (int k = K; k >= 1; --k) {
        const double below =
            (expT - static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * T * upper) * inv2U;
        upper = G[k + 1];
        G[k] = below;
    }
    if (K + 1 <= mmax) {
        G[K + 2] = GK1;
        solve_bvp_scalar(T, U, expT, K + 2, 2.0 * U * GK1, mmax, G);
    }
}

// 4-lane SIMD Yukawa evaluator for mmax <= 20 (AVX2+FMA fast path with per-lane
// fallback to the unified scalar evaluator).
inline void yukawa_core_integrals_simd4(
    Vec4d T_v, Vec4d U_v, int mmax, Vec4d* __restrict__ G_out)
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX) && defined(LIBAOINT_HAVE_FMA)
    const __m256d diff_UT = (U_v - T_v).raw();
    const __m256d le_bvp = _mm256_cmp_pd(diff_UT, _mm256_set1_pd(2.8), _CMP_LE_OQ);
    const __m256d ok_T = _mm256_and_pd(
        _mm256_cmp_pd(T_v.raw(), _mm256_set1_pd(1.0e-30), _CMP_GT_OQ),
        _mm256_cmp_pd(T_v.raw(), _mm256_set1_pd(1.0e150), _CMP_LT_OQ));
    const __m256d ok_U = _mm256_and_pd(
        _mm256_cmp_pd(U_v.raw(), _mm256_setzero_pd(), _CMP_GT_OQ),
        _mm256_cmp_pd(U_v.raw(), _mm256_set1_pd(1.0e150), _CMP_LT_OQ));

    if (_mm256_movemask_pd(_mm256_and_pd(le_bvp, _mm256_and_pd(ok_T, ok_U))) == 0xF) [[likely]] {
        const Vec4d a = vec4_sqrt(T_v);
        const Vec4d b = vec4_sqrt(U_v);
        const Vec4d expT = vec4_exp(-T_v);

        const Vec4d abs_ba = Vec4d::from_raw(
            _mm256_andnot_pd(_mm256_set1_pd(-0.0), (b - a).raw()));
        const Vec4d term_diff = expT * fast_erfcx_vec4(abs_ba);
        const Vec4d E2        = expT * fast_erfcx_vec4(a + b);

        const __m256d b_lt_a = _mm256_cmp_pd(b.raw(), a.raw(), _CMP_LT_OQ);
        Vec4d E1 = term_diff;
        if (_mm256_movemask_pd(b_lt_a) != 0) {
            const Vec4d err_T = vec4_fnmadd(a, a, T_v);
            const Vec4d err_U = vec4_fnmadd(b, b, U_v);
            const Vec4d corr = (b / a) * err_T + (a / b) * err_U;
            const Vec4d neg2a = Vec4d(-2.0) * a;
            const Vec4d p_hi  = neg2a * b;
            const Vec4d p_lo  = vec4_fmadd(neg2a, b, -p_hi);
            const Vec4d s_hi  = U_v + p_hi;
            const Vec4d v_ts  = s_hi - U_v;
            const Vec4d s_lo  = (U_v - (s_hi - v_ts)) + (p_hi - v_ts);
            const Vec4d tot_lo = (s_lo + p_lo) - corr;
            const Vec4d E1_lt = vec4_fmsub(Vec4d(2.0), fast_exp_compensated_vec4(s_hi, tot_lo), term_diff);
            E1 = Vec4d::from_raw(_mm256_blendv_pd(term_diff.raw(), E1_lt.raw(), b_lt_a));
        }

        const Vec4d E_sum = E1 + E2;
        const Vec4d q_sqrt_pi(0.25 * kSqrtPi);
        G_out[0] = (q_sqrt_pi * E_sum) / b;
        if (mmax < 0) return;

        const Vec4d twoU_Gm1 = Vec4d(0.5 * kSqrtPi) * (b * E_sum);
        const __m256d diff_TU = (T_v - U_v).raw();
        if (_mm256_movemask_pd(_mm256_cmp_pd(
                diff_TU, _mm256_set1_pd(static_cast<double>(mmax) + 12.0), _CMP_GE_OQ)) == 0xF) {
            G_out[1] = (q_sqrt_pi * (E1 - E2)) / a;
            const Vec4d inv2T = Vec4d(0.5) / T_v;
            const Vec4d twoU  = U_v + U_v;
            if (mmax >= 1) G_out[2] = ((G_out[1] + twoU_Gm1) - expT) * inv2T;
            for (int k = 1; k < mmax; ++k) {
                const Vec4d term = vec4_fmadd(
                    Vec4d(static_cast<double>(2 * k + 1)), G_out[k + 1],
                    vec4_fmsub(twoU, G_out[k], expT));
                G_out[k + 2] = term * inv2T;
            }
            return;
        }

        alignas(32) double a_arr[4], b_arr[4], T_arr[4];
        a.store(a_arr);
        b.store(b_arr);
        T_v.store(T_arr);
        const double max_T = std::max(std::max(T_arr[0], T_arr[1]), std::max(T_arr[2], T_arr[3]));
        if (max_T <= 30.0) [[likely]] {
            const double max_a =
                std::max(std::max(a_arr[0], a_arr[1]), std::max(a_arr[2], a_arr[3]));
            const int k_start = std::max(mmax, static_cast<int>(max_T) + 1);
            const int N = k_start + 22 + static_cast<int>(9.0 * max_a);

            alignas(32) double s_arr[4];
            for (int l = 0; l < 4; ++l) {
                s_arr[l] = exact_pow2_inv_scale(
                    static_cast<double>(2 * N + 2) + 4.0 * a_arr[l] * b_arr[l]);
            }
            run_bvp_projective<Vec4d>(
                Vec4d::load(s_arr), T_v, U_v, expT, N, 0, twoU_Gm1, mmax, G_out);
            return;
        }
    }
#endif

    alignas(32) double T_l[4], U_l[4];
    T_v.store(T_l);
    U_v.store(U_l);
    alignas(32) double G_l[4][24];
    for (int l = 0; l < 4; ++l) {
        if (!(T_l[l] >= 0.0) || !(U_l[l] > 0.0)) {
            const double nan_val = std::numeric_limits<double>::quiet_NaN();
            for (int m = 0; m <= mmax + 1; ++m) G_l[l][m] = nan_val;
        } else {
            yukawa_core_integrals_unchecked(T_l[l], U_l[l], mmax, G_l[l]);
        }
    }
    for (int m = 0; m <= mmax + 1; ++m) {
        G_out[m] = Vec4d::make(G_l[0][m], G_l[1][m], G_l[2][m], G_l[3][m]);
    }
}

struct CoreScratch {
    std::vector<double> f, y;
};

CoreScratch& core_scratch()
{
    return engine_scratch_slot<ScratchSlot::TwoBodyCore, CoreScratch>();
}

inline void eval_boys_core(double T, int mmax, double* F)
{
    if (mmax <= kBoysMaxM && T >= 0.0) [[likely]] {
        boys_func_exact_scalar(T, mmax, F);
        return;
    }
    boys_core_integrals(T, mmax, F);
}

inline void eval_boys_core(Vec4d T_v, int mmax, Vec4d* __restrict__ F_out) noexcept
{
    boys_func_exact_vec4(T_v, mmax, F_out);
}

inline void add_yukawa_term_scalar(
    double c, double param, double inv_rho, double T, int nmax,
    double* __restrict__ G_out, double* __restrict__ F_buf, double* __restrict__ Y_buf)
{
    const double U = (0.25 * param * param) * inv_rho;
    if (std::isinf(U)) return;
    if (U == 0.0) {
        eval_boys_core(T, nmax, F_buf);
        for (int n = 0; n <= nmax; ++n) G_out[n] = std::fma(c, F_buf[n], G_out[n]);
        return;
    }
    yukawa_core_integrals(T, U, nmax, Y_buf);
    for (int n = 0; n <= nmax; ++n) G_out[n] = std::fma(c, Y_buf[n + 1], G_out[n]);
}

inline void add_slater_term_scalar(
    double c, double param, double inv_rho, double T, int nmax,
    double* __restrict__ G_out, double* __restrict__ Y_buf)
{
    const double U = (0.25 * param * param) * inv_rho;
    if (std::isinf(U)) return;
    if (U == 0.0) {
        if (!(T >= 0.0)) {
            throw std::invalid_argument("libaoint: Slater core integral needs T >= 0");
        }
        G_out[0] += c * 0.5 * kSqrtPi * std::sqrt(inv_rho);
        return;
    }
    yukawa_core_integrals(T, U, nmax, Y_buf);
    const double scale = (0.5 * c * param) * inv_rho;
    for (int n = 0; n <= nmax; ++n) {
        G_out[n] = std::fma(scale, Y_buf[n] - Y_buf[n + 1], G_out[n]);
    }
}

inline void add_yukawa_term(
    double c, double param, double inv_rho, double T, int nmax,
    double* __restrict__ G_out, double* __restrict__ F_buf, double* __restrict__ Y_buf)
{
    add_yukawa_term_scalar(c, param, inv_rho, T, nmax, G_out, F_buf, Y_buf);
}

inline void add_yukawa_term(
    double c, double param, Vec4d inv_rho_v, Vec4d T_v, int nmax,
    Vec4d* __restrict__ G_out, Vec4d* __restrict__ /*F_buf*/, Vec4d* __restrict__ Y_buf)
{
    const Vec4d U_v = Vec4d(0.25 * param * param) * inv_rho_v;
    alignas(32) double T_l[4], U_l[4];
    T_v.store(T_l);
    U_v.store(U_l);
    bool all_positive_finite = true;
    for (int l = 0; l < 4; ++l) {
        if (!(T_l[l] >= 0.0) || !(U_l[l] > 0.0) || !std::isfinite(U_l[l])) {
            all_positive_finite = false;
            break;
        }
    }
    if (all_positive_finite) [[likely]] {
        yukawa_core_integrals_simd4(T_v, U_v, nmax, Y_buf);
        const Vec4d cv(c);
        for (int n = 0; n <= nmax; ++n) {
            G_out[n] = vec4_fmadd(cv, Y_buf[n + 1], G_out[n]);
        }
        return;
    }
    alignas(32) double inv_r_l[4];
    inv_rho_v.store(inv_r_l);
    double g_lane[4][24]{};
    double f_tmp[24], y_tmp[24];
    for (int l = 0; l < 4; ++l) {
        if (!(T_l[l] >= 0.0) || std::isnan(U_l[l])) {
            const double nan_val = std::numeric_limits<double>::quiet_NaN();
            for (int n = 0; n <= nmax; ++n) g_lane[l][n] = nan_val;
        } else {
            add_yukawa_term_scalar(c, param, inv_r_l[l], T_l[l], nmax, g_lane[l], f_tmp, y_tmp);
        }
    }
    for (int n = 0; n <= nmax; ++n) {
        G_out[n] += Vec4d::make(g_lane[0][n], g_lane[1][n], g_lane[2][n], g_lane[3][n]);
    }
}

inline void add_slater_term(
    double c, double param, double inv_rho, double T, int nmax,
    double* __restrict__ G_out, double* __restrict__ Y_buf)
{
    add_slater_term_scalar(c, param, inv_rho, T, nmax, G_out, Y_buf);
}

inline void add_slater_term(
    double c, double param, Vec4d inv_rho_v, Vec4d T_v, int nmax,
    Vec4d* __restrict__ G_out, Vec4d* __restrict__ Y_buf)
{
    const Vec4d U_v = Vec4d(0.25 * param * param) * inv_rho_v;
    alignas(32) double T_l[4], U_l[4];
    T_v.store(T_l);
    U_v.store(U_l);
    bool all_positive_finite = true;
    for (int l = 0; l < 4; ++l) {
        if (!(T_l[l] >= 0.0) || !(U_l[l] > 0.0) || !std::isfinite(U_l[l])) {
            all_positive_finite = false;
            break;
        }
    }
    if (all_positive_finite) [[likely]] {
        yukawa_core_integrals_simd4(T_v, U_v, nmax, Y_buf);
        const Vec4d scale = Vec4d(0.5 * c * param) * inv_rho_v;
        for (int n = 0; n <= nmax; ++n) {
            G_out[n] = vec4_fmadd(scale, Y_buf[n] - Y_buf[n + 1], G_out[n]);
        }
        return;
    }
    alignas(32) double inv_r_l[4];
    inv_rho_v.store(inv_r_l);
    double g_lane[4][24]{};
    double y_tmp[24];
    for (int l = 0; l < 4; ++l) {
        if (!(T_l[l] >= 0.0) || std::isnan(U_l[l])) {
            const double nan_val = std::numeric_limits<double>::quiet_NaN();
            for (int n = 0; n <= nmax; ++n) g_lane[l][n] = nan_val;
        } else {
            add_slater_term_scalar(c, param, inv_r_l[l], T_l[l], nmax, g_lane[l], y_tmp);
        }
    }
    for (int n = 0; n <= nmax; ++n) {
        G_out[n] += Vec4d::make(g_lane[0][n], g_lane[1][n], g_lane[2][n], g_lane[3][n]);
    }
}

inline void normalize_kernel_term(KernelKind& kind, double& param) noexcept
{
    if (kind == KernelKind::erf_coulomb && !std::isfinite(param * param)) {
        kind = KernelKind::coulomb;
    }
    if (kind == KernelKind::yukawa && 0.25 * param * param == 0.0) {
        kind = KernelKind::coulomb;
    }
    if (kind == KernelKind::slater && 0.25 * param * param == 0.0) {
        kind = KernelKind::gaussian;
        param = 0.0;
    }
}

// Unified scalar (`double`) and 4-lane SIMD (`Vec4d`) evaluator for all 9
// isotropic two-body kernel term types.
template <class Val>
void eval_kernel_terms_core(
    const TwoBodyKernel& kernel,
    Val rho, Val T, int nmax,
    Val* __restrict__ G_out,
    Val* __restrict__ F_buf,
    Val* __restrict__ Y_buf)
{
    for (int n = 0; n <= nmax; ++n) G_out[n] = Val(0.0);

    Val inv_rho(0.0);
    bool have_inv_rho = false;
    auto get_inv_rho = [&]() noexcept -> Val {
        if (!have_inv_rho) {
            inv_rho = Val(1.0) / rho;
            have_inv_rho = true;
        }
        return inv_rho;
    };

    for (const KernelTerm& term : kernel.terms) {
        const double c = term.coef;
        if (c == 0.0) continue;
        KernelKind kind = term.kind;
        double param = term.param;
        normalize_kernel_term(kind, param);

        switch (kind) {
        case KernelKind::coulomb: {
            eval_boys_core(T, nmax, F_buf);
            const Val cv(c);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = simd_fmadd(cv, F_buf[n], G_out[n]);
            }
            break;
        }
        case KernelKind::erf_coulomb: {
            if (param == 0.0) break;
            const Val theta2 =
                Val(1.0) / simd_fmadd(rho, Val(1.0 / (param * param)), Val(1.0));
            eval_boys_core(theta2 * T, nmax, F_buf);
            Val power = Val(c) * simd_sqrt(theta2);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = simd_fmadd(power, F_buf[n], G_out[n]);
                power *= theta2;
            }
            break;
        }
        case KernelKind::gaussian: {
            const Val sum = rho + Val(param);
            const Val inv_sum = Val(1.0) / sum;
            const Val x = Val(param) * inv_sum;
            Val value = (Val(c * 0.5 * kSqrtPi) * rho) *
                        (inv_sum * simd_sqrt(inv_sum)) * simd_exp(-(T * x));
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] += value;
                value *= x;
            }
            break;
        }
        case KernelKind::gaussian_coulomb: {
            const Val sum = rho + Val(param);
            const Val inv_sum = Val(1.0) / sum;
            const Val x = Val(param) * inv_sum;
            const Val y = rho * inv_sum;
            eval_boys_core(T * y, nmax, F_buf);
            Val power(1.0);
            for (int k = 0; k <= nmax; ++k) {
                Y_buf[k] = power * F_buf[k];
                power *= y;
            }
            const Val pref = Val(c) * y * simd_exp(-(T * x));
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = simd_fmadd(pref, Y_buf[0], G_out[n]);
                for (int k = 0; k < nmax - n; ++k) {
                    Y_buf[k] = simd_fmadd(x, Y_buf[k], Y_buf[k + 1]);
                }
            }
            break;
        }
        case KernelKind::r2_gaussian: {
            const Val sum = rho + Val(param);
            const Val inv_sum = Val(1.0) / sum;
            const Val inv_sum2 = inv_sum * inv_sum;
            const Val x = Val(param) * inv_sum;
            const Val y = rho * inv_sum;
            const Val pref = (Val(c * 0.5 * kSqrtPi) * rho) *
                             (inv_sum2 * simd_sqrt(inv_sum)) * simd_exp(-(T * x));
            const Val linear = simd_fmadd(y, T, Val(1.5));
            Val xn(1.0);
            Val xm(0.0);
            for (int n = 0; n <= nmax; ++n) {
                G_out[n] = simd_fmadd(pref, simd_fmsub(xn, linear, xm * y), G_out[n]);
                xm = Val(static_cast<double>(n + 1)) * xn;
                xn *= x;
            }
            break;
        }
        case KernelKind::delta: {
            const Val value = Val(c / (2.0 * kPi)) * rho * simd_exp(-T);
            for (int n = 0; n <= nmax; ++n) G_out[n] += value;
            break;
        }
        case KernelKind::r12: {
            eval_boys_core(T, nmax, F_buf);
            const Val scale = Val(c * 0.5) * get_inv_rho();
            const Val exp_mT = simd_exp(-T);
            G_out[0] = simd_fmadd(
                scale, simd_fmadd(T + T + Val(1.0), F_buf[0], exp_mT), G_out[0]);
            for (int n = 1; n <= nmax; ++n) {
                G_out[n] = simd_fmadd(scale, F_buf[n] - F_buf[n - 1], G_out[n]);
            }
            break;
        }
        case KernelKind::yukawa: {
            add_yukawa_term(c, param, get_inv_rho(), T, nmax, G_out, F_buf, Y_buf);
            break;
        }
        case KernelKind::slater: {
            add_slater_term(c, param, get_inv_rho(), T, nmax, G_out, Y_buf);
            break;
        }
        }
    }
}

}  // namespace

void boys_core_integrals(double T, int mmax, double* F)
{
    if (!(T >= 0.0) || mmax < 0) {
        throw std::invalid_argument("libaoint: the Boys function needs T >= 0 and m >= 0");
    }
    if (mmax <= kBoysMaxM) {
        boys_func_exact_scalar(T, mmax, F);
        return;
    }
    if (T == 0.0) {
        for (int m = 0; m <= mmax; ++m) F[m] = 1.0 / (2 * m + 1);
        return;
    }
    const double expT = std::exp(-T);
    if (T > mmax + 12.0) {
        const double st = std::sqrt(T);
        F[0] = 0.5 * kSqrtPi * std::erf(st) / st;
        const double inv2T = 0.5 / T;
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - expT) * inv2T;
        return;
    }
    double denominator = 2 * mmax + 1;
    double term = 1.0 / denominator;
    double sum = term;
    const double twoT = 2.0 * T;
    for (int k = 0; k < 100000; ++k) {
        denominator += 2.0;
        term *= twoT / denominator;
        sum += term;
        if (term < 1e-17 * sum) break;
    }
    F[mmax] = expT * sum;
    for (int m = mmax; m > 0; --m) F[m - 1] = (twoT * F[m] + expT) / (2 * m - 1);
}

void yukawa_core_integrals(double T, double U, int mmax, double* G)
{
    if (!(T >= 0.0) || !(U > 0.0) || mmax < -1) {
        throw std::invalid_argument(
            "libaoint: the Yukawa core integrals need T >= 0, U > 0 and m >= -1");
    }
    yukawa_core_integrals_unchecked(T, U, mmax, G);
}

void kernel_core_integrals(const TwoBodyKernel& kernel, double rho, double T, int nmax,
                           double* G)
{
    double F_stk[40];
    double Y_stk[40];
    double* F = F_stk;
    double* Y = Y_stk;
    const std::size_t need = static_cast<std::size_t>(nmax) + 3;
    if (need > 40) {
        CoreScratch& scr = core_scratch();
        if (scr.f.size() < need) {
            scr.f.resize(need);
            scr.y.resize(need);
        }
        F = scr.f.data();
        Y = scr.y.data();
    }
    eval_kernel_terms_core<double>(kernel, rho, T, nmax, G, F, Y);
}

void kernel_core_integrals_phmd4(
    const TwoBodyKernel& kernel, Vec4d rho_v, Vec4d T_v, int nmax,
    Vec4d* __restrict__ F_out)
{
    bool can_simd = (nmax >= 0 && nmax <= 20);
    if (can_simd) {
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
        const __m256d ok_rho = _mm256_and_pd(
            _mm256_cmp_pd(rho_v.raw(), _mm256_set1_pd(1.0e-30), _CMP_GT_OQ),
            _mm256_cmp_pd(rho_v.raw(), _mm256_set1_pd(1.0e150), _CMP_LT_OQ));
        const __m256d ok_T = _mm256_and_pd(
            _mm256_cmp_pd(T_v.raw(), _mm256_setzero_pd(), _CMP_GE_OQ),
            _mm256_cmp_pd(T_v.raw(), _mm256_set1_pd(1.0e150), _CMP_LT_OQ));
        if (_mm256_movemask_pd(_mm256_and_pd(ok_rho, ok_T)) != 0xF) {
            can_simd = false;
        }
#else
        alignas(32) double rl[4], tl[4];
        rho_v.store(rl);
        T_v.store(tl);
        for (int l = 0; l < 4; ++l) {
            if (!(rl[l] > 1.0e-30 && rl[l] < 1.0e150 && tl[l] >= 0.0 && tl[l] < 1.0e150)) {
                can_simd = false;
                break;
            }
        }
#endif
    }
    for (const KernelTerm& term : kernel.terms) {
        if (!can_simd) break;
        if (term.coef == 0.0) continue;
        KernelKind kind = term.kind;
        double param = term.param;
        normalize_kernel_term(kind, param);
        if (kind == KernelKind::coulomb || kind == KernelKind::erf_coulomb ||
            kind == KernelKind::gaussian_coulomb || kind == KernelKind::r12) {
            if (nmax > kBoysMaxM) {
                can_simd = false;
                break;
            }
        }
        if ((kind == KernelKind::gaussian || kind == KernelKind::gaussian_coulomb ||
             kind == KernelKind::r2_gaussian) &&
            (!(param >= 0.0) || !std::isfinite(param))) {
            can_simd = false;
            break;
        }
        if ((kind == KernelKind::yukawa || kind == KernelKind::slater ||
             kind == KernelKind::erf_coulomb) &&
            (!std::isfinite(param) || !(std::abs(param) < 1.0e150))) {
            can_simd = false;
            break;
        }
    }

    if (can_simd) [[likely]] {
        Vec4d Fv[kBoysMaxM + 1];
        Vec4d Y[24];
        eval_kernel_terms_core<Vec4d>(kernel, rho_v, T_v, nmax, F_out, Fv, Y);
        return;
    }

    constexpr int kStackN = 24;
    const std::size_t stride = static_cast<std::size_t>(nmax + 1);
    alignas(32) double G_stack[4 * kStackN];
    std::vector<double> G_heap;
    double* G_buf = G_stack;
    if (nmax >= kStackN) [[unlikely]] {
        G_heap.resize(4 * stride);
        G_buf = G_heap.data();
    }
    alignas(32) double T_lanes[4], rho_lanes[4];
    T_v.store(T_lanes);
    rho_v.store(rho_lanes);
    for (int lane = 0; lane < 4; ++lane) {
        kernel_core_integrals(kernel, rho_lanes[lane], T_lanes[lane], nmax,
                              G_buf + static_cast<std::size_t>(lane) * stride);
    }
    for (int m = 0; m <= nmax; ++m) {
        F_out[m] = Vec4d::make(G_buf[0 * stride + m], G_buf[1 * stride + m],
                               G_buf[2 * stride + m], G_buf[3 * stride + m]);
    }
}

}  // namespace libaoint::engine
