// SPDX-License-Identifier: Apache-2.0
//
// General-kernel two-electron integrals by the McMurchie-Davidson scheme
// (see md_general.hpp).
//
// The integral over two primitive pairs with Hermite expansions E^ab, E^cd is
//     (ab|g|cd) = sum_tuv E^ab_tuv sum_t'u'v' (-1)^(t'+u'+v') E^cd_t'u'v'
//                 R_(t+t', u+u', v+v'),
// where R_tuv = d^(t+u+v) / dP_x^t dP_y^u dP_z^v of the integral of the two
// spherical charge distributions.  That integral depends on the distance
// only, so the R_tuv follow from its derivatives with respect to
// T = rho |PQ|^2 by the usual recurrence
//     R^n_(t+1,u,v) = t R^(n+1)_(t-1,u,v) + X_PQ R^(n+1)_(t,u,v),
//     R^n_000 = prefactor (-2 rho)^n G_n(T),
// whatever the kernel: the kernel only enters through the numbers G_n (see
// md_general.hpp).  The G_n used here:
//
//   1/r                  F_n(T)                     (Boys function)
//   erf(w r)/r           th^(2n+1) F_n(th^2 T),     th^2 = w^2 / (w^2 + rho)
//   exp(-g r^2)          (sqrt(pi)/2) rho/(rho+g)^(3/2) x^n exp(-T x),
//                                                   x = g / (rho + g)
//   exp(-g r^2)/r        y exp(-T x) sum_k C(n,k) x^(n-k) y^k F_k(T y),
//                                                   y = rho / (rho + g)
//   r^2 exp(-g r^2)      (sqrt(pi)/2) rho/(rho+g)^(5/2) exp(-T x)
//                        [x^n (3/2 + y T) - n x^(n-1) y]
//   delta(r)             rho / (2 pi) exp(-T)
//   r                    n = 0: [exp(-T) + (2T + 1) F_0] / (2 rho),
//                        n > 0: (F_n - F_(n-1)) / (2 rho)
//   exp(-z r)/r          G_n(T, U),                 U = z^2 / (4 rho)
//   exp(-z r)            (z / (2 rho)) (G_(n-1)(T, U) - G_n(T, U))
//
// Each follows from G_0 = (rho / (2 pi)) int exp(-rho |r - R|^2) g(r) d^3r
// by differentiation; the last two use
//     exp(-z r)/r = (2 / sqrt(pi)) int_0^inf exp(-u^2 r^2 - z^2 / (4 u^2)) du.

#include "md_general.hpp"
#include "md_eri_simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace gtoint::engine {

namespace {

constexpr double kSqrtPi = 1.772453850905516027298167483341145182798;

// ===========================================================================
// Core integrals
// ===========================================================================

// exp(x^2) erfc(x) for x >= 0.
double erfcx_nonneg(double x)
{
    if (x < 25.0) {
        // x^2 = hi + lo exactly, so that the rounding of x^2 is not
        // magnified by the exponential
        const double hi = x * x;
        const double lo = std::fma(x, x, -hi);
        return std::exp(hi) * std::erfc(x) * (1.0 + lo);
    }
    // continued fraction 1 / (sqrt(pi) (x + (1/2) / (x + 1 / (x + (3/2) / ...))))
    double f = x;
    for (int k = 6; k >= 1; --k) f = x + 0.5 * k / f;
    return 1.0 / (kSqrtPi * f);
}

// Gauss-Legendre rule on [0, 1].
struct GaussLegendre {
    static constexpr int n = 24;
    std::array<double, n> x{};
    std::array<double, n> w{};
};

const GaussLegendre& gauss_legendre()
{
    static const GaussLegendre rule = [] {
        GaussLegendre g;
        const int n = GaussLegendre::n;
        const long double pi = 3.141592653589793238462643383279502884L;
        for (int i = 0; i < n; ++i) {
            // root i of the Legendre polynomial P_n by Newton's method
            long double z = std::cos(pi * (i + 0.75L) / (n + 0.5L));
            long double dp = 0;
            for (int it = 0; it < 100; ++it) {
                long double p0 = 1, p1 = z;
                for (int k = 2; k <= n; ++k) {
                    const long double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n * (z * p1 - p0) / (z * z - 1);
                const long double dz = p1 / dp;
                z -= dz;
                if (std::abs(dz) < 1e-19L) break;
            }
            g.x[static_cast<std::size_t>(i)] = static_cast<double>(0.5L * (1 + z));
            g.w[static_cast<std::size_t>(i)] = static_cast<double>(1 / ((1 - z * z) * dp * dp));
        }
        return g;
    }();
    return rule;
}

// ---------------------------------------------------------------------------
// G_m(T, U) = int_0^1 t^(2m) exp(-T t^2 + U (1 - 1/t^2)) dt.
//
// Integration by parts gives the three-term recurrence
//     2U G_(k-1) + (2k + 1) G_k - 2T G_(k+1) = exp(-T),                  (*)
// and G_-1, G_0 have closed forms in erfc.  The two solutions of the
// homogeneous recurrence grow, from one k to the next, by about
//     r+- = [(2k + 1) +- sqrt((2k + 1)^2 + 16 T U)] / (4T),
// and which way (*) can be run depends on how they compare with 1:
//   * 2k + 1 < 2 (T - U): both are below 1, as is G_(k+1) / G_k.  (*) is
//     stable upwards, from the closed forms.
//   * 2k + 1 < 2 (U - T): both are above 1.  (*) is stable downwards.
//   * otherwise r+ > 1 > |r-|: neither direction is stable, but (*) is a
//     well conditioned boundary value problem, with a value given at the
//     lower end and G_(N+1) = 0 at an upper end N chosen so far out that the
//     error of this closure, which decays by r+ per step, has died away.  It
//     is solved as a tridiagonal system without pivoting, which is stable
//     exactly in this case.
// The second case needs values to start from: G_K and G_(K+1) for the
// largest K of that range are computed by Gauss-Legendre quadrature.  There
// the integrand increases monotonically to its maximum at t = 1 and decays
// from it over a short range, so that a fixed rule over that range is
// accurate.  If U exceeds T by little, the lower range is short and the
// boundary value problem is solved from G_-1 instead, at the cost of a few
// digits (the factor is bounded by prod |r-| < 300 for U - T <= 6).
// ---------------------------------------------------------------------------

struct YukawaScratch {
    std::vector<double> d, y, g;
};

YukawaScratch& yukawa_scratch()
{
    static thread_local YukawaScratch s;
    return s;
}

// Solves the rows k = k0..N of (*) for G_k0..G_N, given `lower` = 2U G_(k0-1)
// and the closure G_(N+1) = 0, and writes G_k for k0 <= k <= kmax to
// G[k + 1].  `ratio` = sqrt(U / T) (unused for T = 0).
void solve_boundary_value(double T, double U, double expT, double ratio, int k0, double lower,
                          int kmax, double* G)
{
    if (k0 > kmax) return;
    // upper end: the product of r+ from kmax on must exceed 1e18.  A lower
    // bound of r+ is max((2k+1)/(2T), (2k+1)/(4T) + sqrt(U/T)); factors below
    // 1 (k under the turning point) do not count.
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
    // elimination: d_k G_k - 2T G_(k+1) = y_k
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

inline double pow_uint(double base, int exp) noexcept
{
    double res = 1.0;
    int e = exp;
    double b = base;
    while (e > 0) {
        if ((e & 1) != 0) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

// G_K and G_(K+1) by quadrature, for U - T >= K + 1/2 and K >= 0.  With
// s = 1 - t the integrand is exp(-T) t^(2K) exp(-s (2 - s) (U / t^2 - T)).
void yukawa_quadrature(double T, double U, double expT, int K, double& GK, double& GK1)
{
    const double cutoff = 46.0;  // exp(-46) = 1e-20
    auto exponent_with_deriv = [T, U, K](double s, double& derivative) {
        const double t = 1.0 - s;
        const double inv_t = 1.0 / t;
        const double inv2 = inv_t * inv_t;
        const double q = U * inv2 - T;
        derivative = 2.0 * t * q + s * (2.0 - s) * 2.0 * U * inv2 * inv_t + 2.0 * K * inv_t;
        return s * (2.0 - s) * q - 2.0 * K * std::log1p(-s);
    };
    // upper limit: E(s) = cutoff by Newton's method from above
    double smax = std::min(0.999, cutoff / (2.0 * (U - T + K)));
    for (int it = 0; it < 60; ++it) {
        double dE = 0.0;
        const double E = exponent_with_deriv(smax, dE);
        if (E <= 1.05 * cutoff) break;
        smax -= (E - cutoff) / dE;
    }
    const GaussLegendre& rule = gauss_legendre();
    double sum0 = 0.0, sum1 = 0.0;
    for (std::size_t i = 0; i < rule.x.size(); ++i) {
        const double s = smax * rule.x[i];
        const double t = 1.0 - s;
        const double t2 = t * t;
        const double q = U / t2 - T;
        const double f = rule.w[i] * pow_uint(t2, K) * std::exp(-s * (2.0 - s) * q);
        sum0 += f;
        sum1 += f * t2;
    }
    GK = expT * smax * sum0;
    GK1 = expT * smax * sum1;
}

// ===========================================================================
// Fast division-free projective & 4-lane AVX2 Yukawa / Slater core integrals
// ===========================================================================
#include "fast_yukawa_tables.inc"

constexpr double kInvLn2 = 1.442695040888963407359924681001892137427;
constexpr double kLn2HiS = 0.69314718055966295651160180568695068359375;
constexpr double kLn2LoS = 2.8235290563031577122588448175013436025525e-13;

inline double fast_exp_scalar(double x_hi, double x_lo = 0.0) noexcept
{
    if (x_hi <= -745.2) return 0.0;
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
    if (x < 8.0) {
        const double scaled = x * 16.0;
        const int ig = static_cast<int>(scaled);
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

struct FastGL28 {
    alignas(32) double x[28];
    alignas(32) double w[28];
};

inline const FastGL28& fast_gl28()
{
    static const FastGL28 rule = [] {
        FastGL28 g{};
        constexpr int n = 28;
        const long double pi = 3.141592653589793238462643383279502884L;
        for (int i = 0; i < n; ++i) {
            long double z = std::cos(pi * (i + 0.75L) / (n + 0.5L));
            long double dp = 0;
            for (int it = 0; it < 100; ++it) {
                long double p0 = 1, p1 = z;
                for (int k = 2; k <= n; ++k) {
                    const long double p2 = ((2 * k - 1) * z * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n * (z * p1 - p0) / (z * z - 1);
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

#if defined(__AVX2__)
inline __m256d fast_exp_avx2(__m256d x_hi, __m256d x_lo = _mm256_setzero_pd()) noexcept
{
    const __m256d x_clamped = _mm256_max_pd(x_hi, _mm256_set1_pd(-745.2));
    const __m256d n_d = _mm256_round_pd(
        _mm256_mul_pd(x_clamped, _mm256_set1_pd(kInvLn2)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_add_pd(gtoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kLn2HiS), x_clamped), x_lo);
    r = gtoint_mm256_fnmadd_pd(n_d, _mm256_set1_pd(kLn2LoS), r);

    __m256d p = _mm256_set1_pd(kExpPoly[11]);
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[10]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[9]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[8]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[7]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[6]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[5]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[4]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[3]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[2]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[1]));
    p = gtoint_mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpPoly[0]));

    const __m128i n_i32 = _mm256_cvttpd_epi32(n_d);
    const __m256i n_i64 = _mm256_cvtepi32_epi64(n_i32);
    const __m256i min_exp = _mm256_set1_epi64x(-1022);
    const __m256i lt_mask = _mm256_cmpgt_epi64(min_exp, n_i64);
    const __m256i n1 = _mm256_blendv_epi8(n_i64, min_exp, lt_mask);
    const __m256i n2 = _mm256_sub_epi64(n_i64, n1);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256d s1 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n1, bias), 52));
    const __m256d s2 = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_add_epi64(n2, bias), 52));
    const __m256d underflow_mask = _mm256_cmp_pd(x_hi, _mm256_set1_pd(-745.2), _CMP_GT_OQ);
    return _mm256_and_pd(_mm256_mul_pd(_mm256_mul_pd(p, s1), s2), underflow_mask);
}

inline __m256d fast_erfcx_avx2(__m256d xv) noexcept
{
    const int ge8_mask = _mm256_movemask_pd(_mm256_cmp_pd(xv, _mm256_set1_pd(8.0), _CMP_GE_OQ));
    if (ge8_mask == 0) [[likely]] {
        const __m256d scaled = _mm256_mul_pd(xv, _mm256_set1_pd(16.0));
        const __m128i ig_i32 = _mm256_cvttpd_epi32(scaled);
        const __m256d u = _mm256_sub_pd(scaled, _mm256_cvtepi32_pd(ig_i32));
        alignas(16) int ig[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(ig), ig_i32);
        const double* p0 = kErfcxGrid[ig[0]];
        const double* p1 = kErfcxGrid[ig[1]];
        const double* p2 = kErfcxGrid[ig[2]];
        const double* p3 = kErfcxGrid[ig[3]];

        const __m256d a67_02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p0 + 6)), _mm_load_pd(p2 + 6), 1);
        const __m256d a67_13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p1 + 6)), _mm_load_pd(p3 + 6), 1);
        const __m256d c6 = _mm256_unpacklo_pd(a67_02, a67_13);
        const __m256d c7 = _mm256_unpackhi_pd(a67_02, a67_13);

        const __m256d a45_02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p0 + 4)), _mm_load_pd(p2 + 4), 1);
        const __m256d a45_13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p1 + 4)), _mm_load_pd(p3 + 4), 1);
        const __m256d c4 = _mm256_unpacklo_pd(a45_02, a45_13);
        const __m256d c5 = _mm256_unpackhi_pd(a45_02, a45_13);

        const __m256d a23_02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p0 + 2)), _mm_load_pd(p2 + 2), 1);
        const __m256d a23_13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p1 + 2)), _mm_load_pd(p3 + 2), 1);
        const __m256d c2 = _mm256_unpacklo_pd(a23_02, a23_13);
        const __m256d c3 = _mm256_unpackhi_pd(a23_02, a23_13);

        const __m256d a01_02 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p0)), _mm_load_pd(p2), 1);
        const __m256d a01_13 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_load_pd(p1)), _mm_load_pd(p3), 1);
        const __m256d c0 = _mm256_unpacklo_pd(a01_02, a01_13);
        const __m256d c1 = _mm256_unpackhi_pd(a01_02, a01_13);

        __m256d s = gtoint_mm256_fmadd_pd(c7, u, c6);
        s = gtoint_mm256_fmadd_pd(s, u, c5);
        s = gtoint_mm256_fmadd_pd(s, u, c4);
        s = gtoint_mm256_fmadd_pd(s, u, c3);
        s = gtoint_mm256_fmadd_pd(s, u, c2);
        s = gtoint_mm256_fmadd_pd(s, u, c1);
        return gtoint_mm256_fmadd_pd(s, u, c0);
    }
    if (ge8_mask == 0xF) {
        const __m256d inv_x = _mm256_div_pd(_mm256_set1_pd(1.0), xv);
        const __m256d t = _mm256_mul_pd(_mm256_set1_pd(8.0), inv_x);
        const __m256d z = _mm256_mul_pd(t, t);
        __m256d s = _mm256_set1_pd(kErfcxAsymp[8]);
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[7]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[6]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[5]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[4]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[3]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[2]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[1]));
        s = gtoint_mm256_fmadd_pd(s, z, _mm256_set1_pd(kErfcxAsymp[0]));
        return _mm256_mul_pd(s, inv_x);
    }
    alignas(32) double xl[4], yl[4];
    _mm256_store_pd(xl, xv);
    for (int i = 0; i < 4; ++i) yl[i] = fast_erfcx_scalar(xl[i]);
    return _mm256_load_pd(yl);
}

inline __m256d pow_uint_avx2(__m256d base, int exp) noexcept
{
    __m256d res = _mm256_set1_pd(1.0);
    int e = exp;
    __m256d b = base;
    while (e > 0) {
        if ((e & 1) != 0) res = _mm256_mul_pd(res, b);
        b = _mm256_mul_pd(b, b);
        e >>= 1;
    }
    return res;
}
#endif

inline void yukawa_quadrature_fast(double T, double U, double expT, int K,
                                   double& GK, double& GK1) noexcept
{
    constexpr double cutoff = 42.0;
    const double Bq = (U - T + static_cast<double>(K)) - cutoff;
    const double disc = std::sqrt(Bq * Bq + 4.0 * U * cutoff);
    const double wmax = (Bq >= 0.0) ? (2.0 * cutoff / (Bq + disc))
                                    : ((-Bq + disc) / (2.0 * U));
    const double sq1w = std::sqrt(1.0 + wmax);
    const double smax = std::min(0.999999999, wmax / (sq1w * (1.0 + sq1w)));

    const auto& gl = fast_gl28();
#if defined(__AVX2__)
    const __m256d v_smax = _mm256_set1_pd(smax);
    const __m256d v_one  = _mm256_set1_pd(1.0);
    const __m256d v_two  = _mm256_set1_pd(2.0);
    const __m256d v_U    = _mm256_set1_pd(U);
    const __m256d v_T    = _mm256_set1_pd(T);

    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (int i = 0; i < 28; i += 4) {
        const __m256d s  = _mm256_mul_pd(v_smax, _mm256_load_pd(gl.x + i));
        const __m256d wv = _mm256_load_pd(gl.w + i);
        const __m256d s2 = _mm256_mul_pd(s, _mm256_sub_pd(v_two, s));
        const __m256d t2 = _mm256_sub_pd(v_one, s2);
        const __m256d q  = _mm256_sub_pd(_mm256_div_pd(_mm256_mul_pd(v_U, s2), t2),
                                         _mm256_mul_pd(v_T, s2));
        const __m256d ex = fast_exp_avx2(_mm256_sub_pd(_mm256_setzero_pd(), q));
        const __m256d tk = pow_uint_avx2(t2, K);
        const __m256d f  = _mm256_mul_pd(wv, _mm256_mul_pd(tk, ex));
        acc0 = _mm256_add_pd(acc0, f);
        acc1 = gtoint_mm256_fmadd_pd(f, t2, acc1);
    }
    const __m256d h01 = _mm256_hadd_pd(acc0, acc1);
    const __m128d sum = _mm_add_pd(_mm256_castpd256_pd128(h01), _mm256_extractf128_pd(h01, 1));
    alignas(16) double sums[2];
    _mm_store_pd(sums, sum);
    const double scale = expT * smax;
    GK  = scale * sums[0];
    GK1 = scale * sums[1];
#else
    double sum0 = 0.0, sum1 = 0.0;
    for (int i = 0; i < 28; ++i) {
        const double s = smax * gl.x[i];
        const double s2 = s * (2.0 - s);
        const double t2 = 1.0 - s2;
        const double q = (U * s2) / t2 - T * s2;
        const double f = gl.w[i] * pow_uint(t2, K) * fast_exp_scalar(-q);
        sum0 += f;
        sum1 += f * t2;
    }
    GK  = expT * smax * sum0;
    GK1 = expT * smax * sum1;
#endif
}

inline void solve_bvp_projective_scalar(
    double T, double U, double expT, int k0, double twoU_lower, int kmax, double* G) noexcept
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

    const int k_start = std::max(kmax, static_cast<int>(T) + 1);
    const int N = k_start + 22 + static_cast<int>(9.0 * std::sqrt(T));
    const double s = exact_pow2_inv_scale(static_cast<double>(2 * N + 2) + 4.0 * std::sqrt(T * U));
    const double s_4TU  = (s * s) * (4.0 * T * U);
    const double s_expT = s * expT;
    const double s_2T   = s * (2.0 * T);
    const double s_2U   = s * (2.0 * U);

    double D_keep[32];
    double B_keep[32];
    double Dk2 = 0.0;
    double Dk1 = 1.0;
    double Bk1 = 0.0;

    for (int k = N; k > kmax; --k) {
        const double sc_diag = s * static_cast<double>(2 * k + 1);
        const double Dk = std::fma(sc_diag, Dk1, s_4TU * Dk2);
        const double Bk = std::fma(s_expT, Dk1, s_2T * Bk1);
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
    }
    D_keep[kmax - k0 + 1] = Dk1;
    for (int k = kmax; k >= k0; --k) {
        const double sc_diag = s * static_cast<double>(2 * k + 1);
        const double Dk = std::fma(sc_diag, Dk1, s_4TU * Dk2);
        const double Bk = std::fma(s_expT, Dk1, s_2T * Bk1);
        D_keep[k - k0] = Dk;
        B_keep[k - k0] = Bk;
        Dk2 = Dk1;
        Dk1 = Dk;
        Bk1 = Bk;
    }

    double gk = std::fma(-s * D_keep[1], twoU_lower, B_keep[0]) / D_keep[0];
    G[k0 + 1] = gk;
    for (int k = k0 + 1; k <= kmax; ++k) {
        const int idx = k - k0;
        gk = std::fma(-s_2U * D_keep[idx + 1], gk, B_keep[idx]) / D_keep[idx];
        G[k + 1] = gk;
    }
}

inline void yukawa_core_integrals_fast(double T, double U, int mmax, double* G) noexcept
{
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
        E1 = 2.0 * fast_exp_scalar(s_hi, s_lo + p_lo - corr) - expT * fast_erfcx_scalar(a - b);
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
        solve_bvp_projective_scalar(T, U, expT, 0, twoU_Gm1, mmax, G);
        return;
    }

    const int K = std::min(static_cast<int>(std::floor(U - T - 0.5)), mmax);
    double GK = 0.0, GK1 = 0.0;
    yukawa_quadrature_fast(T, U, expT, K, GK, GK1);
    G[K + 1] = GK;
    double upper = GK1;
    const double inv2U = 0.5 / U;
    for (int k = K; k >= 1; --k) {
        const double below = (expT - static_cast<double>(2 * k + 1) * G[k + 1] + 2.0 * T * upper) * inv2U;
        upper = G[k + 1];
        G[k] = below;
    }
    if (K + 1 <= mmax) {
        G[K + 2] = GK1;
        solve_bvp_projective_scalar(T, U, expT, K + 2, 2.0 * U * GK1, mmax, G);
    }
}

// Uses hardware FMA for Dekker error-free transformations in the b < a branch.
#if defined(__AVX2__) && defined(GTOINT_HAVE_FMA) && defined(GTOINT_HAVE_NATIVE_PHMD_SIMD)
inline void yukawa_core_integrals_simd4(
    __m256d T_v, __m256d U_v, int mmax, __m256d* __restrict__ G_out) noexcept
{
    const __m256d diff_UT = _mm256_sub_pd(U_v, T_v);
    const int gt_bvp_mask = _mm256_movemask_pd(_mm256_cmp_pd(diff_UT, _mm256_set1_pd(2.8), _CMP_GT_OQ));
    const int zeroT_mask = _mm256_movemask_pd(_mm256_cmp_pd(T_v, _mm256_set1_pd(1.0e-30), _CMP_LE_OQ));

    if (gt_bvp_mask == 0 && zeroT_mask == 0) [[likely]] {
        const __m256d a = _mm256_sqrt_pd(T_v);
        const __m256d b = _mm256_sqrt_pd(U_v);
        const __m256d expT = fast_exp_avx2(_mm256_sub_pd(_mm256_setzero_pd(), T_v));

        const __m256d abs_ba = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(b, a));
        const __m256d erfcx_diff = fast_erfcx_avx2(abs_ba);
        const __m256d erfcx_sum  = fast_erfcx_avx2(_mm256_add_pd(a, b));
        const __m256d term_diff  = _mm256_mul_pd(expT, erfcx_diff);
        const __m256d E2         = _mm256_mul_pd(expT, erfcx_sum);

        const __m256d b_lt_a = _mm256_cmp_pd(b, a, _CMP_LT_OQ);
        __m256d E1 = term_diff;
        if (_mm256_movemask_pd(b_lt_a) != 0) {
            const __m256d err_T = _mm256_fnmadd_pd(a, a, T_v);
            const __m256d err_U = _mm256_fnmadd_pd(b, b, U_v);
            const __m256d corr = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(b, a), err_T),
                _mm256_mul_pd(_mm256_div_pd(a, b), err_U));
            const __m256d neg2a = _mm256_mul_pd(_mm256_set1_pd(-2.0), a);
            const __m256d p_hi  = _mm256_mul_pd(neg2a, b);
            const __m256d p_lo  = _mm256_fmadd_pd(neg2a, b, _mm256_sub_pd(_mm256_setzero_pd(), p_hi));
            const __m256d s_hi  = _mm256_add_pd(U_v, p_hi);
            const __m256d v_ts  = _mm256_sub_pd(s_hi, U_v);
            const __m256d s_lo  = _mm256_add_pd(_mm256_sub_pd(U_v, _mm256_sub_pd(s_hi, v_ts)),
                                                _mm256_sub_pd(p_hi, v_ts));
            const __m256d tot_lo = _mm256_sub_pd(_mm256_add_pd(s_lo, p_lo), corr);
            const __m256d E1_lt = _mm256_fmsub_pd(_mm256_set1_pd(2.0), fast_exp_avx2(s_hi, tot_lo), term_diff);
            E1 = _mm256_blendv_pd(term_diff, E1_lt, b_lt_a);
        }

        const __m256d E_sum = _mm256_add_pd(E1, E2);
        const __m256d q_sqrt_pi = _mm256_set1_pd(0.25 * kSqrtPi);
        G_out[0] = _mm256_div_pd(_mm256_mul_pd(q_sqrt_pi, E_sum), b);
        if (mmax < 0) return;

        const __m256d twoU_Gm1 = _mm256_mul_pd(_mm256_set1_pd(0.5 * kSqrtPi), _mm256_mul_pd(b, E_sum));
        const __m256d diff_TU = _mm256_sub_pd(T_v, U_v);
        if (_mm256_movemask_pd(_mm256_cmp_pd(diff_TU, _mm256_set1_pd(static_cast<double>(mmax) + 12.0), _CMP_GE_OQ)) == 0xF) {
            G_out[1] = _mm256_div_pd(_mm256_mul_pd(q_sqrt_pi, _mm256_sub_pd(E1, E2)), a);
            const __m256d inv2T = _mm256_div_pd(_mm256_set1_pd(0.5), T_v);
            const __m256d twoU  = _mm256_add_pd(U_v, U_v);
            if (mmax >= 1) {
                G_out[2] = _mm256_mul_pd(_mm256_sub_pd(_mm256_add_pd(G_out[1], twoU_Gm1), expT), inv2T);
            }
            for (int k = 1; k < mmax; ++k) {
                const __m256d term = _mm256_fmadd_pd(
                    _mm256_set1_pd(static_cast<double>(2 * k + 1)), G_out[k + 1],
                    _mm256_fmsub_pd(twoU, G_out[k], expT));
                G_out[k + 2] = _mm256_mul_pd(term, inv2T);
            }
            return;
        }

        alignas(32) double a_arr[4], b_arr[4], T_arr[4];
        _mm256_store_pd(a_arr, a);
        _mm256_store_pd(b_arr, b);
        _mm256_store_pd(T_arr, T_v);
        const double max_T = std::max(std::max(T_arr[0], T_arr[1]), std::max(T_arr[2], T_arr[3]));
        if (max_T <= 30.0) [[likely]] {
            const double max_a = std::max(std::max(a_arr[0], a_arr[1]), std::max(a_arr[2], a_arr[3]));
            const int k_start = std::max(mmax, static_cast<int>(max_T) + 1);
            const int N = k_start + 22 + static_cast<int>(9.0 * max_a);

            alignas(32) double s_arr[4];
            for (int l = 0; l < 4; ++l) {
                s_arr[l] = exact_pow2_inv_scale(
                    static_cast<double>(2 * N + 2) + 4.0 * a_arr[l] * b_arr[l]);
            }
            const __m256d s_v    = _mm256_load_pd(s_arr);
            const __m256d s_4TU  = _mm256_mul_pd(_mm256_mul_pd(s_v, s_v),
                                                 _mm256_mul_pd(_mm256_set1_pd(4.0), _mm256_mul_pd(T_v, U_v)));
            const __m256d s_expT = _mm256_mul_pd(s_v, expT);
            const __m256d s_2T   = _mm256_mul_pd(s_v, _mm256_add_pd(T_v, T_v));
            const __m256d s_2U   = _mm256_mul_pd(s_v, _mm256_add_pd(U_v, U_v));

            __m256d D_keep[24];
            __m256d B_keep[24];
            __m256d Dk2 = _mm256_setzero_pd();
            __m256d Dk1 = _mm256_set1_pd(1.0);
            __m256d Bk1 = _mm256_setzero_pd();

            for (int k = N; k > mmax; --k) {
                const __m256d sc_diag = _mm256_mul_pd(s_v, _mm256_set1_pd(static_cast<double>(2 * k + 1)));
                const __m256d Dk = _mm256_fmadd_pd(sc_diag, Dk1, _mm256_mul_pd(s_4TU, Dk2));
                const __m256d Bk = _mm256_fmadd_pd(s_expT, Dk1, _mm256_mul_pd(s_2T, Bk1));
                Dk2 = Dk1;
                Dk1 = Dk;
                Bk1 = Bk;
            }
            D_keep[mmax + 1] = Dk1;
            for (int k = mmax; k >= 0; --k) {
                const __m256d sc_diag = _mm256_mul_pd(s_v, _mm256_set1_pd(static_cast<double>(2 * k + 1)));
                const __m256d Dk = _mm256_fmadd_pd(sc_diag, Dk1, _mm256_mul_pd(s_4TU, Dk2));
                const __m256d Bk = _mm256_fmadd_pd(s_expT, Dk1, _mm256_mul_pd(s_2T, Bk1));
                D_keep[k] = Dk;
                B_keep[k] = Bk;
                Dk2 = Dk1;
                Dk1 = Dk;
                Bk1 = Bk;
            }

            __m256d gk = _mm256_div_pd(
                _mm256_fnmadd_pd(_mm256_mul_pd(s_v, D_keep[1]), twoU_Gm1, B_keep[0]),
                D_keep[0]);
            G_out[1] = gk;
            for (int k = 1; k <= mmax; ++k) {
                gk = _mm256_div_pd(
                    _mm256_fnmadd_pd(_mm256_mul_pd(s_2U, D_keep[k + 1]), gk, B_keep[k]),
                    D_keep[k]);
                G_out[k + 1] = gk;
            }
            return;
        }
    }

    alignas(32) double T_l[4], U_l[4];
    _mm256_store_pd(T_l, T_v);
    _mm256_store_pd(U_l, U_v);
    alignas(32) double G_l[4][24];
    for (int l = 0; l < 4; ++l) {
        yukawa_core_integrals_fast(T_l[l], U_l[l], mmax, G_l[l]);
    }
    for (int m = 0; m <= mmax + 1; ++m) {
        G_out[m] = _mm256_set_pd(G_l[3][m], G_l[2][m], G_l[1][m], G_l[0][m]);
    }
}
#endif

}  // namespace

void boys_core_integrals(double T, int mmax, double* F)
{
    if (!(T >= 0.0) || mmax < 0) {
        throw std::invalid_argument("gtoint: the Boys function needs T >= 0 and m >= 0");
    }
    if (mmax <= kBoysMaxM) {
        if (T < kBoysTMax || T >= 72.0) {
            boys_func_scalar(T, mmax, F);
            return;
        }
        const double inv2T = 0.5 / T;
        const double expT = std::exp(-T);
        F[0] = 0.5 * std::sqrt(kPi / T);
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - expT) * inv2T;
        return;
    }
    if (T == 0.0) {
        for (int m = 0; m <= mmax; ++m) F[m] = 1.0 / (2 * m + 1);
        return;
    }
    const double expT = std::exp(-T);
    if (T > mmax + 12.0) {
        // upwards from F_0; exp(-T) is small against (2m + 1) F_m here
        const double st = std::sqrt(T);
        F[0] = 0.5 * kSqrtPi * std::erf(st) / st;
        const double inv2T = 0.5 / T;
        for (int m = 0; m < mmax; ++m) F[m + 1] = ((2 * m + 1) * F[m] - expT) * inv2T;
        return;
    }
    // F_mmax = exp(-T) sum_k (2T)^k / ((2m+1)(2m+3)...(2m+2k+1)), then
    // downwards; all terms are positive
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
            "gtoint: the Yukawa core integrals need T >= 0, U > 0 and m >= -1");
    }
    if (mmax <= 20) {
        yukawa_core_integrals_fast(T, U, mmax, G);
        return;
    }
    const double a = std::sqrt(T);
    const double b = std::sqrt(U);
    const double expT = std::exp(-T);
    // E1 = exp(-T) erfcx(b - a), E2 = exp(-T) erfcx(a + b)
    const double E1 = b >= a ? expT * erfcx_nonneg(b - a)
                             : 2.0 * std::exp(b * (b - 2.0 * a)) - expT * erfcx_nonneg(a - b);
    const double E2 = expT * erfcx_nonneg(a + b);
    G[0] = 0.25 * kSqrtPi / b * (E1 + E2);                 // G_-1
    const double twoU_Gm1 = 0.5 * kSqrtPi * b * (E1 + E2);  // 2U G_-1
    if (mmax < 0) return;

    if (T - U >= mmax + 12.0) {
        // upwards from the closed forms
        G[1] = 0.25 * kSqrtPi / a * (E1 - E2);  // G_0
        const double inv2T = 0.5 / T;
        if (mmax >= 1) G[2] = (G[1] + twoU_Gm1 - expT) * inv2T;
        for (int k = 1; k < mmax; ++k) {
            G[k + 2] = ((2 * k + 1) * G[k + 1] + 2.0 * U * G[k] - expT) * inv2T;
        }
        return;
    }
    const double ratio = T > 0.0 ? b / a : 0.0;
    if (U - T <= 6.0) {
        solve_boundary_value(T, U, expT, ratio, 0, twoU_Gm1, mmax, G);
        return;
    }
    // downwards from the quadrature at K, the boundary value problem above it
    const int K = std::min(static_cast<int>(std::floor(U - T - 0.5)), mmax);
    double GK = 0.0, GK1 = 0.0;
    yukawa_quadrature(T, U, expT, K, GK, GK1);
    G[K + 1] = GK;
    double upper = GK1;  // G_(k+1)
    const double inv2U = 0.5 / U;
    for (int k = K; k >= 1; --k) {
        const double below = (expT - (2 * k + 1) * G[k + 1] + 2.0 * T * upper) * inv2U;
        upper = G[k + 1];
        G[k] = below;
    }
    if (K + 1 <= mmax) {
        G[K + 2] = GK1;
        solve_boundary_value(T, U, expT, ratio, K + 2, 2.0 * U * GK1, mmax, G);
    }
}

namespace {

struct CoreScratch {
    std::vector<double> f, y;
};

CoreScratch& core_scratch()
{
    static thread_local CoreScratch s;
    return s;
}

}  // namespace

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
    for (int n = 0; n <= nmax; ++n) G[n] = 0.0;

    for (const KernelTerm& term : kernel.terms) {
        const double c = term.coef;
        if (c == 0.0) continue;
        KernelKind kind = term.kind;
        double param = term.param;
        // limits that are other kernels
        if (kind == KernelKind::erf_coulomb && std::isinf(param)) kind = KernelKind::coulomb;
        if (kind == KernelKind::yukawa && param == 0.0) kind = KernelKind::coulomb;
        if (kind == KernelKind::slater && param == 0.0) {
            kind = KernelKind::gaussian;
            param = 0.0;
        }
        switch (kind) {
        case KernelKind::coulomb:
            boys_core_integrals(T, nmax, F);
            for (int n = 0; n <= nmax; ++n) G[n] += c * F[n];
            break;
        case KernelKind::erf_coulomb: {
            if (param == 0.0) break;
            const double theta2 = 1.0 / (1.0 + rho / (param * param));
            boys_core_integrals(theta2 * T, nmax, F);
            double power = c * std::sqrt(theta2);
            for (int n = 0; n <= nmax; ++n) {
                G[n] += power * F[n];
                power *= theta2;
            }
            break;
        }
        case KernelKind::gaussian: {
            const double sum = rho + param;
            const double x = param / sum;
            double value = c * 0.5 * kSqrtPi * rho / (sum * std::sqrt(sum)) * std::exp(-T * x);
            for (int n = 0; n <= nmax; ++n) {
                G[n] += value;
                value *= x;
            }
            break;
        }
        case KernelKind::gaussian_coulomb: {
            const double sum = rho + param;
            const double x = param / sum;
            const double y = rho / sum;
            boys_core_integrals(T * y, nmax, F);
            // Y_k = y^k F_k; the binomial sums by repeated  Y_k <- x Y_k + Y_(k+1)
            double power = 1.0;
            for (int k = 0; k <= nmax; ++k) {
                Y[k] = power * F[k];
                power *= y;
            }
            const double pref = c * y * std::exp(-T * x);
            for (int n = 0; n <= nmax; ++n) {
                G[n] += pref * Y[0];
                for (int k = 0; k < nmax - n; ++k) Y[k] = x * Y[k] + Y[k + 1];
            }
            break;
        }
        case KernelKind::r2_gaussian: {
            const double sum = rho + param;
            const double x = param / sum;
            const double y = rho / sum;
            const double pref =
                c * 0.5 * kSqrtPi * rho / (sum * sum * std::sqrt(sum)) * std::exp(-T * x);
            const double linear = 1.5 + y * T;
            double xn = 1.0;   // x^n
            double xm = 0.0;   // n x^(n-1)
            for (int n = 0; n <= nmax; ++n) {
                G[n] += pref * (xn * linear - xm * y);
                xm = (n + 1) * xn;
                xn *= x;
            }
            break;
        }
        case KernelKind::delta: {
            const double value = c * rho / (2.0 * kPi) * std::exp(-T);
            for (int n = 0; n <= nmax; ++n) G[n] += value;
            break;
        }
        case KernelKind::r12: {
            boys_core_integrals(T, nmax, F);
            const double scale = c * 0.5 / rho;
            G[0] += scale * (std::exp(-T) + (2.0 * T + 1.0) * F[0]);
            for (int n = 1; n <= nmax; ++n) G[n] += scale * (F[n] - F[n - 1]);
            break;
        }
        case KernelKind::yukawa: {
            yukawa_core_integrals(T, param * param / (4.0 * rho), nmax, Y);
            for (int n = 0; n <= nmax; ++n) G[n] += c * Y[n + 1];
            break;
        }
        case KernelKind::slater: {
            yukawa_core_integrals(T, param * param / (4.0 * rho), nmax, Y);
            const double scale = c * param / (2.0 * rho);
            for (int n = 0; n <= nmax; ++n) G[n] += scale * (Y[n] - Y[n + 1]);
            break;
        }
        }
    }
}

void kernel_core_integrals_phmd4(
    const TwoBodyKernel& kernel, PhmdSimd rho_v, PhmdSimd T_v, int nmax,
    PhmdSimd* __restrict__ F_out)
{
#if defined(__AVX2__) && defined(GTOINT_HAVE_FMA) && defined(GTOINT_HAVE_NATIVE_PHMD_SIMD)
    if (nmax <= 20 && kernel.terms.size() == 1) [[likely]] {
        const KernelTerm& term = kernel.terms[0];
        const double param = term.param;
        if (term.kind == KernelKind::yukawa && param > 0.0) {
            const __m256d U_v = _mm256_div_pd(_mm256_set1_pd(0.25 * param * param), rho_v);
            __m256d Y[24];
            yukawa_core_integrals_simd4(T_v, U_v, nmax, Y);
            if (term.coef == 1.0) {
                for (int n = 0; n <= nmax; ++n) F_out[n] = Y[n + 1];
            } else {
                const __m256d cv = _mm256_set1_pd(term.coef);
                for (int n = 0; n <= nmax; ++n) F_out[n] = _mm256_mul_pd(cv, Y[n + 1]);
            }
            return;
        }
        if (term.kind == KernelKind::slater && param > 0.0) {
            const __m256d U_v = _mm256_div_pd(_mm256_set1_pd(0.25 * param * param), rho_v);
            __m256d Y[24];
            yukawa_core_integrals_simd4(T_v, U_v, nmax, Y);
            const __m256d scale = _mm256_div_pd(_mm256_set1_pd(0.5 * term.coef * param), rho_v);
            for (int n = 0; n <= nmax; ++n) {
                F_out[n] = _mm256_mul_pd(scale, _mm256_sub_pd(Y[n], Y[n + 1]));
            }
            return;
        }
    }
#endif
    constexpr int kStackN = 24;
    const std::size_t stride = static_cast<std::size_t>(nmax + 1);
    alignas(32) double G_stack[4 * kStackN];
    std::vector<double> G_heap;
    double* G_buf = G_stack;
    if (nmax >= kStackN) [[unlikely]] {
        G_heap.resize(4 * stride);
        G_buf = G_heap.data();
    }
#if defined(GTOINT_HAVE_NATIVE_PHMD_SIMD)
    alignas(32) double T_l[4], rho_l[4];
    _mm256_store_pd(T_l, T_v);
    _mm256_store_pd(rho_l, rho_v);
    for (int l = 0; l < 4; ++l) {
        kernel_core_integrals(kernel, rho_l[l], T_l[l], nmax, G_buf + static_cast<std::size_t>(l) * stride);
    }
    for (int n = 0; n <= nmax; ++n) {
        F_out[n] = _mm256_set_pd(G_buf[3 * stride + n], G_buf[2 * stride + n],
                                 G_buf[1 * stride + n], G_buf[0 * stride + n]);
    }
#else
    alignas(32) double T_lanes[kSimdW], rho_lanes[kSimdW];
    T_v.copy_to(T_lanes, sx::element_aligned);
    rho_v.copy_to(rho_lanes, sx::element_aligned);
    for (int lane = 0; lane < kSimdW; ++lane) {
        kernel_core_integrals(kernel, rho_lanes[lane], T_lanes[lane], nmax,
                              G_buf + static_cast<std::size_t>(lane) * stride);
    }
    for (int m = 0; m <= nmax; ++m) {
        F_out[m] = make_simd4(G_buf[0 * stride + m], G_buf[1 * stride + m],
                              G_buf[2 * stride + m], G_buf[3 * stride + m]);
    }
#endif
}

// ===========================================================================
// Shell quartets
// ===========================================================================

namespace {

constexpr int kMaxPairL = 2 * kGeneralMaxL;

struct Component {
    int x, y, z;
    double correction;  // N(x, y, z) / N(l, 0, 0)
};

double odd_factorial(int n)  // (2n - 1)!!
{
    double f = 1.0;
    for (int k = 2 * n - 1; k > 1; k -= 2) f *= k;
    return f;
}

// The Cartesian functions of a shell in the standard order.
const std::vector<Component>& shell_components(int l)
{
    static const auto table = [] {
        std::array<std::vector<Component>, kGeneralMaxL + 1> t;
        for (int am = 0; am <= kGeneralMaxL; ++am) {
            for (int x = am; x >= 0; --x) {
                for (int y = am - x; y >= 0; --y) {
                    const int z = am - x - y;
                    t[static_cast<std::size_t>(am)].push_back(
                        {x, y, z,
                         std::sqrt(odd_factorial(am) /
                                   (odd_factorial(x) * odd_factorial(y) * odd_factorial(z)))});
                }
            }
        }
        return t;
    }();
    return table[static_cast<std::size_t>(l)];
}

// One term of the Hermite expansion of a product of two Cartesian
// functions: Hermite indices (t, u, v) and where its coefficient
// E_x E_y E_z is found in the tables of a primitive pair.
struct ProductTerm {
    int t, u, v;
    int ex, ey, ez;
    double sign;  // (-1)^(t+u+v)
};

struct PairStructure {
    bool ready = false;
    std::vector<ProductTerm> terms;
    std::vector<std::size_t> first;  // per function pair, into terms; size npair + 1
};

// Terms of all function pairs of shells (l1, l2).  E tables are indexed
// [(i * (l2 + 1) + j) * (l1 + l2 + 1) + t].
const PairStructure& pair_structure(int l1, int l2)
{
    static thread_local std::array<std::array<PairStructure, kGeneralMaxL + 1>, kGeneralMaxL + 1>
        cache;
    PairStructure& s = cache[static_cast<std::size_t>(l1)][static_cast<std::size_t>(l2)];
    if (s.ready) return s;
    const int nt = l1 + l2 + 1;
    const auto& c1 = shell_components(l1);
    const auto& c2 = shell_components(l2);
    for (const Component& f1 : c1) {
        for (const Component& f2 : c2) {
            s.first.push_back(s.terms.size());
            const int bx = (f1.x * (l2 + 1) + f2.x) * nt;
            const int by = (f1.y * (l2 + 1) + f2.y) * nt;
            const int bz = (f1.z * (l2 + 1) + f2.z) * nt;
            for (int t = 0; t <= f1.x + f2.x; ++t) {
                for (int u = 0; u <= f1.y + f2.y; ++u) {
                    for (int v = 0; v <= f1.z + f2.z; ++v) {
                        s.terms.push_back({t, u, v, bx + t, by + u, bz + v,
                                           ((t + u + v) % 2 == 0) ? 1.0 : -1.0});
                    }
                }
            }
        }
    }
    s.first.push_back(s.terms.size());
    s.ready = true;
    return s;
}

// The primitive pairs of two shells: exponent sum, centre, coefficient and
// the Hermite expansion coefficients E[axis][i][j][t] of each.
struct PairExpansion {
    int l1 = 0, l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size = 0;  // (l1 + 1) (l2 + 1) (l1 + l2 + 1)
    std::vector<double> p, coef;
    std::vector<double> centre;  // 3 per pair
    std::vector<double> E;       // 3 * axis_size per pair

    const double* e(std::size_t pair, int axis) const
    {
        return E.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
    }
};

void build_pair_expansion(const md_eri::Shell& s1, const md_eri::Shell& s2, double precision,
                          PairExpansion& out)
{
    const int l1 = s1.l, l2 = s2.l;
    const int nt = l1 + l2 + 1;
    out.l1 = l1;
    out.l2 = l2;
    out.axis_size = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt);
    out.npair = 0;
    out.p.clear();
    out.coef.clear();
    out.centre.clear();
    out.E.clear();
    const std::array<double, 3> AB{s1.center[0] - s2.center[0], s1.center[1] - s2.center[1],
                                   s1.center[2] - s2.center[2]};
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    auto at = [l2, nt](int i, int j, int t) {
        return static_cast<std::size_t>((i * (l2 + 1) + j) * nt + t);
    };
    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
        for (const auto& pb : s2.primitives) {
            const double cb = pb.coefficient;
            const double p = pa.exponent + pb.exponent;
            if (!(p > 0.0)) {
                throw std::invalid_argument(
                    "gtoint: two unit shells cannot form a charge distribution");
            }
            const double mu = pa.exponent * pb.exponent / p;
            if (std::abs(ca * cb) * std::exp(-mu * AB2) < precision) continue;
            const std::size_t base = out.E.size();
            out.E.resize(base + 3 * out.axis_size, 0.0);
            out.p.push_back(p);
            out.coef.push_back(ca * cb);
            const double inv2p = 0.5 / p;
            for (int axis = 0; axis < 3; ++axis) {
                const auto x = static_cast<std::size_t>(axis);
                const double P = (pa.exponent * s1.center[x] + pb.exponent * s2.center[x]) / p;
                out.centre.push_back(P);
                // P - A = -(b / p) (A - B), P - B = (a / p) (A - B)
                const double PA = -pb.exponent / p * AB[x];
                const double PB = pa.exponent / p * AB[x];
                double* E = out.E.data() + base + x * out.axis_size;
                E[at(0, 0, 0)] = std::exp(-mu * AB[x] * AB[x]);
                for (int i = 0; i < l1; ++i) {
                    for (int t = 0; t <= i + 1; ++t) {
                        double v = 0.0;
                        if (t > 0) v += inv2p * E[at(i, 0, t - 1)];
                        if (t <= i) v += PA * E[at(i, 0, t)];
                        if (t + 1 <= i) v += (t + 1) * E[at(i, 0, t + 1)];
                        E[at(i + 1, 0, t)] = v;
                    }
                }
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j < l2; ++j) {
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = 0.0;
                            if (t > 0) v += inv2p * E[at(i, j, t - 1)];
                            if (t <= i + j) v += PB * E[at(i, j, t)];
                            if (t + 1 <= i + j) v += (t + 1) * E[at(i, j, t + 1)];
                            E[at(i, j + 1, t)] = v;
                        }
                    }
                }
            }
            ++out.npair;
        }
    }
}

struct QuartetScratch {
    PairExpansion bra, ket;
    std::vector<double> G, R, Rnext, Y, w, block;
    std::vector<std::size_t> bra_offset, ket_offset, bra_hermite;
    std::vector<int> hermite_index;
};

QuartetScratch& quartet_scratch()
{
    static thread_local QuartetScratch s;
    return s;
}

// R_tuv for t + u + v <= L, stored at [(t * (L + 1) + u) * (L + 1) + v], from
// base[n] = R^n_000.
void build_hermite_integrals(int L, const double* base, const double* PQ, std::vector<double>& R,
                             std::vector<double>& next)
{
    const std::size_t S = static_cast<std::size_t>(L) + 1;
    const std::size_t size = S * S * S;
    if (R.size() < size) {
        R.resize(size);
        next.resize(size);
    }
    auto at = [S](int t, int u, int v) {
        return (static_cast<std::size_t>(t) * S + static_cast<std::size_t>(u)) * S +
               static_cast<std::size_t>(v);
    };
    double* cur = R.data();    // R^(n+1), orders up to L - n - 1
    double* nxt = next.data(); // R^n, orders up to L - n
    cur[0] = base[L];
    for (int n = L - 1; n >= 0; --n) {
        const int order = L - n;
        nxt[0] = base[n];
        for (int v = 0; v < order; ++v) {
            nxt[at(0, 0, v + 1)] = PQ[2] * cur[at(0, 0, v)] + (v > 0 ? v * cur[at(0, 0, v - 1)] : 0.0);
        }
        for (int u = 0; u < order; ++u) {
            for (int v = 0; u + v < order; ++v) {
                nxt[at(0, u + 1, v)] =
                    PQ[1] * cur[at(0, u, v)] + (u > 0 ? u * cur[at(0, u - 1, v)] : 0.0);
            }
        }
        for (int t = 0; t < order; ++t) {
            for (int u = 0; t + u < order; ++u) {
                for (int v = 0; t + u + v < order; ++v) {
                    nxt[at(t + 1, u, v)] =
                        PQ[0] * cur[at(t, u, v)] + (t > 0 ? t * cur[at(t - 1, u, v)] : 0.0);
                }
            }
        }
        std::swap(cur, nxt);
    }
    if (cur != R.data()) R.swap(next);
}

// out[(ab) * ncd + (cd)] += the integrals of all primitive pairs, without
// the component corrections.  The ket is transformed first, inside the loop
// over its primitive pairs; the bra once per bra primitive pair.
void accumulate_quartet(const TwoBodyKernel& kernel, const PairExpansion& bra,
                        const PairExpansion& ket, QuartetScratch& scr, double* out)
{
    const int lab = bra.l1 + bra.l2;
    const int lcd = ket.l1 + ket.l2;
    const int L = lab + lcd;
    const std::size_t S = static_cast<std::size_t>(L) + 1;
    const PairStructure& sb = pair_structure(bra.l1, bra.l2);
    const PairStructure& sk = pair_structure(ket.l1, ket.l2);
    const std::size_t nab = sb.first.size() - 1;
    const std::size_t ncd = sk.first.size() - 1;

    // Hermite functions of the bra: t + u + v <= lab
    const std::size_t side = static_cast<std::size_t>(lab) + 1;
    scr.hermite_index.assign(side * side * side, -1);
    scr.bra_offset.clear();
    for (int t = 0; t <= lab; ++t) {
        for (int u = 0; t + u <= lab; ++u) {
            for (int v = 0; t + u + v <= lab; ++v) {
                scr.hermite_index[(static_cast<std::size_t>(t) * side + static_cast<std::size_t>(u)) *
                                      side + static_cast<std::size_t>(v)] =
                    static_cast<int>(scr.bra_offset.size());
                scr.bra_offset.push_back((static_cast<std::size_t>(t) * S +
                                          static_cast<std::size_t>(u)) * S +
                                         static_cast<std::size_t>(v));
            }
        }
    }
    const std::size_t nh = scr.bra_offset.size();
    scr.bra_hermite.resize(sb.terms.size());
    for (std::size_t i = 0; i < sb.terms.size(); ++i) {
        const ProductTerm& term = sb.terms[i];
        scr.bra_hermite[i] = static_cast<std::size_t>(
            scr.hermite_index[(static_cast<std::size_t>(term.t) * side +
                               static_cast<std::size_t>(term.u)) * side +
                              static_cast<std::size_t>(term.v)]);
    }
    scr.ket_offset.resize(sk.terms.size());
    for (std::size_t i = 0; i < sk.terms.size(); ++i) {
        const ProductTerm& term = sk.terms[i];
        scr.ket_offset[i] = (static_cast<std::size_t>(term.t) * S +
                             static_cast<std::size_t>(term.u)) * S +
                            static_cast<std::size_t>(term.v);
    }
    scr.G.resize(static_cast<std::size_t>(L) + 1);
    scr.Y.resize(nh * ncd);
    scr.w.resize(std::max(sb.terms.size(), sk.terms.size()));
    const double two_pi_52 = 2.0 * std::pow(kPi, 2.5);

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        std::fill(scr.Y.begin(), scr.Y.end(), 0.0);
        const double p = bra.p[ib];
        for (std::size_t ik = 0; ik < ket.npair; ++ik) {
            const double q = ket.p[ik];
            const double rho = p * q / (p + q);
            const double PQ[3] = {bra.centre[3 * ib] - ket.centre[3 * ik],
                                  bra.centre[3 * ib + 1] - ket.centre[3 * ik + 1],
                                  bra.centre[3 * ib + 2] - ket.centre[3 * ik + 2]};
            const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
            kernel_core_integrals(kernel, rho, T, L, scr.G.data());
            double scale = two_pi_52 / (p * q * std::sqrt(p + q)) * bra.coef[ib] * ket.coef[ik];
            for (int n = 0; n <= L; ++n) {
                scr.G[static_cast<std::size_t>(n)] *= scale;
                scale *= -2.0 * rho;
            }
            build_hermite_integrals(L, scr.G.data(), PQ, scr.R, scr.Rnext);
            const double* R = scr.R.data();

            const double* Ex = ket.e(ik, 0);
            const double* Ey = ket.e(ik, 1);
            const double* Ez = ket.e(ik, 2);
            for (std::size_t i = 0; i < sk.terms.size(); ++i) {
                const ProductTerm& term = sk.terms[i];
                scr.w[i] = term.sign * Ex[term.ex] * Ey[term.ey] * Ez[term.ez];
            }
            const double* w = scr.w.data();
            const std::size_t* offset = scr.ket_offset.data();
            for (std::size_t h = 0; h < nh; ++h) {
                const double* Rh = R + scr.bra_offset[h];
                double* Yh = scr.Y.data() + h * ncd;
                for (std::size_t cd = 0; cd < ncd; ++cd) {
                    double sum = 0.0;
                    for (std::size_t i = sk.first[cd]; i < sk.first[cd + 1]; ++i) {
                        sum += w[i] * Rh[offset[i]];
                    }
                    Yh[cd] += sum;
                }
            }
        }
        const double* Ex = bra.e(ib, 0);
        const double* Ey = bra.e(ib, 1);
        const double* Ez = bra.e(ib, 2);
        for (std::size_t ab = 0; ab < nab; ++ab) {
            double* row = out + ab * ncd;
            for (std::size_t i = sb.first[ab]; i < sb.first[ab + 1]; ++i) {
                const ProductTerm& term = sb.terms[i];
                const double e = Ex[term.ex] * Ey[term.ey] * Ez[term.ez];
                const double* Yh = scr.Y.data() + scr.bra_hermite[i] * ncd;
                for (std::size_t cd = 0; cd < ncd; ++cd) row[cd] += e * Yh[cd];
            }
        }
    }
}

// Exact 1D-factorized 4-centre Gaussian overlap for KernelKind::delta:
//   (ab|delta(r12)|cd) = int phi_a(r) phi_b(r) phi_c(r) phi_d(r) d^3r.
void compute_quartet_delta_1d(double delta_coef, double precision,
                              const md_eri::Shell& a, const md_eri::Shell& b,
                              const md_eri::Shell& c, const md_eri::Shell& d,
                              double* __restrict__ out)
{
    const auto& ca = shell_components(a.l);
    const auto& cb = shell_components(b.l);
    const auto& cc = shell_components(c.l);
    const auto& cd = shell_components(d.l);
    const std::size_t na = ca.size(), nb = cb.size(), nc = cc.size(), nd = cd.size();
    const std::size_t n_total = na * nb * nc * nd;
    std::fill(out, out + n_total, 0.0);
    if (delta_coef == 0.0) return;

    struct PrimPair4c {
        double zeta;
        double scale;
        double P[3];
    };
    static thread_local std::vector<PrimPair4c> bra_list, ket_list;
    auto build_pairs = [precision](const md_eri::Shell& s1, const md_eri::Shell& s2,
                                   std::vector<PrimPair4c>& dst) {
        dst.clear();
        const double dx = s1.center[0] - s2.center[0];
        const double dy = s1.center[1] - s2.center[1];
        const double dz = s1.center[2] - s2.center[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        for (const auto& p1 : s1.primitives) {
            for (const auto& p2 : s2.primitives) {
                const double p = p1.exponent + p2.exponent;
                if (!(p > 0.0)) {
                    throw std::invalid_argument(
                        "gtoint: two unit shells cannot form a charge distribution");
                }
                const double inv_p = 1.0 / p;
                const double mu = p1.exponent * p2.exponent * inv_p;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-mu * ab2);
                const double c12 = p1.coefficient * p2.coefficient;
                if (std::abs(c12) * exp_ab < precision) continue;
                PrimPair4c pp{};
                pp.zeta = p;
                pp.scale = c12 * exp_ab;
                for (int k = 0; k < 3; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    pp.P[k] = (p1.exponent * s1.center[ks] + p2.exponent * s2.center[ks]) * inv_p;
                }
                dst.push_back(pp);
            }
        }
    };
    build_pairs(a, b, bra_list);
    build_pairs(c, d, ket_list);
    if (bra_list.empty() || ket_list.empty()) return;

    const int la = a.l, lb = b.l, lc = c.l, ld = d.l;
    const int L = la + lb + lc + ld;
    constexpr int kD = kGeneralMaxL + 1;  // 9
    constexpr int kMaxM = 4 * kGeneralMaxL + 1;  // 33
    static thread_local double I_ax[3][kD][kD][kD][kD];

    auto build_axis_1d = [&](int ax, double seed, double half_inv_g, double W) {
        double M[kMaxM]{};
        M[0] = seed;
        for (int m = 2; m <= L; m += 2) {
            M[m] = static_cast<double>(m - 1) * half_inv_g * M[m - 2];
        }
        const auto axs = static_cast<std::size_t>(ax);
        const double d0 = W - a.center[axs];
        const double d1 = W - b.center[axs];
        const double d2 = W - c.center[axs];
        const double d3 = W - d.center[axs];

        // T1[i0][m], m <= L - i0
        double T1[kD][kMaxM];
        for (int m = 0; m <= L; ++m) T1[0][m] = M[m];
        for (int i0 = 1; i0 <= la; ++i0) {
            for (int m = 0; m <= L - i0; ++m) {
                T1[i0][m] = T1[i0 - 1][m + 1] + d0 * T1[i0 - 1][m];
            }
        }
        const int l_bcd = lb + lc + ld;
        double T2[kD][kMaxM];
        double T3[kD][kMaxM];
        double T4[kMaxM];
        for (int i0 = 0; i0 <= la; ++i0) {
            for (int m = 0; m <= l_bcd; ++m) T2[0][m] = T1[i0][m];
            for (int i1 = 1; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_bcd - i1; ++m) {
                    T2[i1][m] = T2[i1 - 1][m + 1] + d1 * T2[i1 - 1][m];
                }
            }
            const int l_cd = lc + ld;
            for (int i1 = 0; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_cd; ++m) T3[0][m] = T2[i1][m];
                for (int i2 = 1; i2 <= lc; ++i2) {
                    for (int m = 0; m <= l_cd - i2; ++m) {
                        T3[i2][m] = T3[i2 - 1][m + 1] + d2 * T3[i2 - 1][m];
                    }
                }
                for (int i2 = 0; i2 <= lc; ++i2) {
                    for (int m = 0; m <= ld; ++m) T4[m] = T3[i2][m];
                    I_ax[ax][i0][i1][i2][0] = T4[0];
                    for (int i3 = 1; i3 <= ld; ++i3) {
                        for (int m = 0; m <= ld - i3; ++m) {
                            T4[m] = T4[m + 1] + d3 * T4[m];
                        }
                        I_ax[ax][i0][i1][i2][i3] = T4[0];
                    }
                }
            }
        }
    };

    for (const auto& bp : bra_list) {
        for (const auto& kp : ket_list) {
            const double gamma = bp.zeta + kp.zeta;
            const double inv_g = 1.0 / gamma;
            const double rho = bp.zeta * kp.zeta * inv_g;
            const double pq0 = bp.P[0] - kp.P[0];
            const double pq1 = bp.P[1] - kp.P[1];
            const double pq2 = bp.P[2] - kp.P[2];
            const double T = rho * (pq0 * pq0 + pq1 * pq1 + pq2 * pq2);
            if (T > 90.0) continue;  // exp(-90) < 1e-39
            const double ratio = kPi * inv_g;
            const double pref =
                delta_coef * bp.scale * kp.scale * std::exp(-T) * ratio * std::sqrt(ratio);
            const double half_inv_g = 0.5 * inv_g;
            build_axis_1d(0, 1.0, half_inv_g, (bp.zeta * bp.P[0] + kp.zeta * kp.P[0]) * inv_g);
            build_axis_1d(1, 1.0, half_inv_g, (bp.zeta * bp.P[1] + kp.zeta * kp.P[1]) * inv_g);
            build_axis_1d(2, pref, half_inv_g, (bp.zeta * bp.P[2] + kp.zeta * kp.P[2]) * inv_g);

            std::size_t dst_idx = 0;
            for (std::size_t i = 0; i < na; ++i) {
                const auto& fai = ca[i];
                for (std::size_t j = 0; j < nb; ++j) {
                    const auto& fbj = cb[j];
                    const auto& ix_ab = I_ax[0][fai.x][fbj.x];
                    const auto& iy_ab = I_ax[1][fai.y][fbj.y];
                    const auto& iz_ab = I_ax[2][fai.z][fbj.z];
                    for (std::size_t k = 0; k < nc; ++k) {
                        const auto& fck = cc[k];
                        const double* ix_abc = ix_ab[fck.x];
                        const double* iy_abc = iy_ab[fck.y];
                        const double* iz_abc = iz_ab[fck.z];
                        for (std::size_t l = 0; l < nd; ++l) {
                            const auto& fdl = cd[l];
                            out[dst_idx++] += ix_abc[fdl.x] * iy_abc[fdl.y] * iz_abc[fdl.z];
                        }
                    }
                }
            }
        }
    }

    std::size_t idx = 0;
    for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < nb; ++j) {
            const double nij = ca[i].correction * cb[j].correction;
            for (std::size_t k = 0; k < nc; ++k) {
                const double nijk = nij * cc[k].correction;
                for (std::size_t l = 0; l < nd; ++l) out[idx++] *= nijk * cd[l].correction;
            }
        }
    }
}

}  // namespace

void compute_quartet_general(const TwoBodyKernel& kernel, double precision,
                             const md_eri::Shell& a, const md_eri::Shell& b,
                             const md_eri::Shell& c, const md_eri::Shell& d, double* out)
{
    const int lmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    if (lmax > kGeneralMaxL || std::min(std::min(a.l, b.l), std::min(c.l, d.l)) < 0) {
        throw std::length_error("gtoint: shell angular momentum exceeds the engine limit " +
                                std::to_string(kGeneralMaxL));
    }
    if (kernel.terms.size() == 1 && kernel.terms[0].kind == KernelKind::delta) {
        compute_quartet_delta_1d(kernel.terms[0].coef, precision, a, b, c, d, out);
        return;
    }
    const auto& ca = shell_components(a.l);
    const auto& cb = shell_components(b.l);
    const auto& cc = shell_components(c.l);
    const auto& cd = shell_components(d.l);
    const std::size_t na = ca.size(), nb = cb.size(), nc = cc.size(), nd = cd.size();
    const std::size_t nab = na * nb, ncd = nc * nd;
    std::fill(out, out + nab * ncd, 0.0);

    QuartetScratch& scr = quartet_scratch();
    build_pair_expansion(a, b, precision, scr.bra);
    build_pair_expansion(c, d, precision, scr.ket);
    if (scr.bra.npair == 0 || scr.ket.npair == 0 || kernel.terms.empty()) return;

    // The side that is transformed inside the loop over primitive quartets
    // costs (Hermite functions of the other side) x (its terms) each time:
    // put the cheaper combination there ((ab|cd) = (cd|ab)).
    const auto hermite_count = [](int l) { return (l + 1.0) * (l + 2.0) * (l + 3.0) / 6.0; };
    const double nquartets = static_cast<double>(scr.bra.npair) * static_cast<double>(scr.ket.npair);
    const double terms_ab = static_cast<double>(pair_structure(a.l, b.l).terms.size());
    const double terms_cd = static_cast<double>(pair_structure(c.l, d.l).terms.size());
    const double cost = nquartets * hermite_count(a.l + b.l) * terms_cd +
                        static_cast<double>(scr.bra.npair) * terms_ab * static_cast<double>(ncd);
    const double cost_swapped =
        nquartets * hermite_count(c.l + d.l) * terms_ab +
        static_cast<double>(scr.ket.npair) * terms_cd * static_cast<double>(nab);
    if (cost <= cost_swapped) {
        accumulate_quartet(kernel, scr.bra, scr.ket, scr, out);
    } else {
        scr.block.assign(nab * ncd, 0.0);
        accumulate_quartet(kernel, scr.ket, scr.bra, scr, scr.block.data());
        for (std::size_t ab = 0; ab < nab; ++ab) {
            for (std::size_t k = 0; k < ncd; ++k) out[ab * ncd + k] = scr.block[k * nab + ab];
        }
    }
    // normalization of the individual components
    std::size_t idx = 0;
    for (std::size_t i = 0; i < na; ++i) {
        for (std::size_t j = 0; j < nb; ++j) {
            const double nij = ca[i].correction * cb[j].correction;
            for (std::size_t k = 0; k < nc; ++k) {
                const double nijk = nij * cc[k].correction;
                for (std::size_t l = 0; l < nd; ++l) out[idx++] *= nijk * cd[l].correction;
            }
        }
    }
}

}  // namespace gtoint::engine
