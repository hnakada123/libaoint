// SPDX-License-Identifier: Apache-2.0

// rys_quad.cpp
//
// Implementation of rys::roots_weights(N, T, t2, W) — branched Hermite /
// Chebyshev evaluation in IEEE double precision, with precomputed M/Tmax
// reciprocals, unrolled Clenshaw recurrences, N = 1..9 compile-time row
// specializations, and 4-wide AVX2 final root division u / (1 + u).

#include "rys_quad.hpp"
#include "rys_cheb_coeffs.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <array>
#include <cassert>
#include <cmath>

namespace gtoint::engine::rys {

namespace {

// Precomputed M_SUB / T_MAX_TABLE[row] so every Chebyshev root replaces a
// 64-bit floating-point division `TM / Tmax` with a single multiply.
const auto kMOverTmax = [] {
    std::array<double, (cheb::N_MAX + 1) * cheb::N_MAX> t{};
    for (int row = 0; row < (cheb::N_MAX + 1) * cheb::N_MAX; ++row) {
        const int tmax = cheb::T_MAX_TABLE[row];
        t[static_cast<std::size_t>(row)] =
            (tmax > 0) ? (static_cast<double>(cheb::M_SUB) / static_cast<double>(tmax)) : 0.0;
    }
    return t;
}();

// Clenshaw evaluation of (1/2) C_0 + sum_{k=1..P} C_k T_k(Y), with Y in [-1, 1].
// `len` = P + 1 (number of stored coefficients).
inline double clenshaw(const double* __restrict__ C, int len, double Y)
{
    if (len <= 0) return 0.0;
    if (len == 1) return 0.5 * C[0];
    double bk1 = 0.0, bk2 = 0.0;
    const double Y2 = 2.0 * Y;
    for (int k = len - 1; k >= 1; --k) {
        const double bk = Y2 * bk1 - bk2 + C[k];
        bk2 = bk1;
        bk1 = bk;
    }
    return Y * bk1 - bk2 + 0.5 * C[0];
}

// Paired Clenshaw when u/w coefficient lengths coincide.  Unrolled across
// len in [2, 12], which covers virtually all sub-intervals across N = 1..13.
inline void clenshaw_pair_same_len(const double* __restrict__ Cu,
                                   const double* __restrict__ Cw,
                                   int len, double Y,
                                   double* u_out, double* w_out)
{
    if (len <= 0) {
        *u_out = 0.0;
        *w_out = 0.0;
        return;
    }
    if (len == 1) {
        *u_out = 0.5 * Cu[0];
        *w_out = 0.5 * Cw[0];
        return;
    }

    double ubk1 = 0.0, ubk2 = 0.0;
    double wbk1 = 0.0, wbk2 = 0.0;
    const double Y2 = 2.0 * Y;

#define CLENSHAW_PAIR_STEP(K)                         \
    do {                                              \
        const double ubk = Y2 * ubk1 - ubk2 + Cu[K];  \
        ubk2 = ubk1;                                  \
        ubk1 = ubk;                                   \
        const double wbk = Y2 * wbk1 - wbk2 + Cw[K];  \
        wbk2 = wbk1;                                  \
        wbk1 = wbk;                                   \
    } while (0)

    switch (len) {
    case 12: CLENSHAW_PAIR_STEP(11); [[fallthrough]];
    case 11: CLENSHAW_PAIR_STEP(10); [[fallthrough]];
    case 10: CLENSHAW_PAIR_STEP(9);  [[fallthrough]];
    case 9:  CLENSHAW_PAIR_STEP(8);  [[fallthrough]];
    case 8:  CLENSHAW_PAIR_STEP(7);  [[fallthrough]];
    case 7:  CLENSHAW_PAIR_STEP(6);  [[fallthrough]];
    case 6:  CLENSHAW_PAIR_STEP(5);  [[fallthrough]];
    case 5:  CLENSHAW_PAIR_STEP(4);  [[fallthrough]];
    case 4:  CLENSHAW_PAIR_STEP(3);  [[fallthrough]];
    case 3:  CLENSHAW_PAIR_STEP(2);  [[fallthrough]];
    case 2:  CLENSHAW_PAIR_STEP(1);  break;
    default:
        for (int k = len - 1; k >= 1; --k) {
            CLENSHAW_PAIR_STEP(k);
        }
        break;
    }

#undef CLENSHAW_PAIR_STEP

    *u_out = Y * ubk1 - ubk2 + 0.5 * Cu[0];
    *w_out = Y * wbk1 - wbk2 + 0.5 * Cw[0];
}

// Evaluates one root row `row` without performing the final `u / (1 + u)`
// division: writes numerator `u_num` and denominator `u_den` (`1 + u` on the
// Chebyshev branch, or `(r2 * inv_T, 1.0)` on the Hermite branch; in IEEE-754
// `x / 1.0 == x` bit-for-bit) so 4 roots can share one SIMD `_mm256_div_pd`.
inline void eval_row_num_den(int row, double T,
                             double& u_num, double& u_den, double& w_out,
                             double& inv_T, double& inv_sqrt_T,
                             bool& have_asymptotic_scale)
{
    constexpr int M = cheb::M_SUB;
    const double Tmax = static_cast<double>(cheb::T_MAX_TABLE[row]);

    if (T >= Tmax) {
        if (!have_asymptotic_scale) {
            inv_T = 1.0 / T;
            inv_sqrt_T = std::sqrt(inv_T);
            have_asymptotic_scale = true;
        }
        u_num = cheb::R2_HERMITE[row] * inv_T;
        u_den = 1.0;
        w_out = cheb::W_HERMITE[row] * inv_sqrt_T;
        return;
    }

    const double scaled = T * kMOverTmax[static_cast<std::size_t>(row)];
    int i = static_cast<int>(scaled) + 1;
    if (i > M) i = M;
    const double Y = 2.0 * scaled - static_cast<double>(2 * i - 1);

    const int off_idx = row * cheb::OFF_ROW + (i - 1);
    const int u_begin = cheb::OFF_U[off_idx];
    const int u_end   = cheb::OFF_U[off_idx + 1];
    const int w_begin = cheb::OFF_W[off_idx];
    const int w_end   = cheb::OFF_W[off_idx + 1];
    const double* Cu = cheb::DAT_U + u_begin;
    const double* Cw = cheb::DAT_W + w_begin;
    const int Lu = u_end - u_begin;
    const int Lw = w_end - w_begin;

    double u = 0.0, W = 0.0;
    if (Lu == Lw) {
        clenshaw_pair_same_len(Cu, Cw, Lu, Y, &u, &W);
    } else {
        u = clenshaw(Cu, Lu, Y);
        W = clenshaw(Cw, Lw, Y);
    }
    u_num = u;
    u_den = 1.0 + u;
    w_out = W;
}

template <int N>
inline void roots_weights_fixed(double T, double* __restrict__ t2_out, double* __restrict__ W_out)
{
    constexpr int row_base = N * cheb::N_MAX;
    double inv_T = 0.0;
    double inv_sqrt_T = 0.0;
    bool have_asymptotic_scale = false;

    if constexpr (N <= 2) {
        for (int a = 0; a < N; ++a) {
            double num = 0.0, den = 1.0;
            eval_row_num_den(row_base + a, T, num, den, W_out[a],
                             inv_T, inv_sqrt_T, have_asymptotic_scale);
            t2_out[a] = (den == 1.0) ? num : (num / den);
        }
        return;
    }

#if defined(__AVX2__)
    constexpr int N_PAD = (N + 3) & ~3;
    alignas(32) double num[N_PAD];
    alignas(32) double den[N_PAD];
    for (int a = 0; a < N; ++a) {
        eval_row_num_den(row_base + a, T, num[a], den[a], W_out[a],
                         inv_T, inv_sqrt_T, have_asymptotic_scale);
    }
    for (int a = N; a < N_PAD; ++a) {
        num[a] = 0.0;
        den[a] = 1.0;
    }
    for (int a = 0; a + 4 <= N; a += 4) {
        const __m256d q = _mm256_div_pd(_mm256_load_pd(num + a), _mm256_load_pd(den + a));
        _mm256_storeu_pd(t2_out + a, q);
    }
    if constexpr ((N & 3) != 0) {
        constexpr int rem_base = N & ~3;
        alignas(32) double tail[4];
        const __m256d q = _mm256_div_pd(_mm256_load_pd(num + rem_base),
                                        _mm256_load_pd(den + rem_base));
        _mm256_store_pd(tail, q);
        for (int r = 0; r < (N & 3); ++r) {
            t2_out[rem_base + r] = tail[r];
        }
    }
#else
    for (int a = 0; a < N; ++a) {
        double num = 0.0, den = 1.0;
        eval_row_num_den(row_base + a, T, num, den, W_out[a],
                         inv_T, inv_sqrt_T, have_asymptotic_scale);
        t2_out[a] = num / den;
    }
#endif
}

}  // namespace

void roots_weights_1(double T, double* t2_out, double* W_out)
{
    roots_weights_fixed<1>(T, t2_out, W_out);
}

void roots_weights_2(double T, double* t2_out, double* W_out)
{
    roots_weights_fixed<2>(T, t2_out, W_out);
}

void roots_weights_3(double T, double* t2_out, double* W_out)
{
    roots_weights_fixed<3>(T, t2_out, W_out);
}

void roots_weights(int N, double T, double* t2_out, double* W_out)
{
    assert(N >= 1 && N <= N_MAX);
    switch (N) {
    case 1: roots_weights_fixed<1>(T, t2_out, W_out); return;
    case 2: roots_weights_fixed<2>(T, t2_out, W_out); return;
    case 3: roots_weights_fixed<3>(T, t2_out, W_out); return;
    case 4: roots_weights_fixed<4>(T, t2_out, W_out); return;
    case 5: roots_weights_fixed<5>(T, t2_out, W_out); return;
    case 6: roots_weights_fixed<6>(T, t2_out, W_out); return;
    case 7: roots_weights_fixed<7>(T, t2_out, W_out); return;
    case 8: roots_weights_fixed<8>(T, t2_out, W_out); return;
    case 9: roots_weights_fixed<9>(T, t2_out, W_out); return;
    default: break;
    }

    const int row_base = N * cheb::N_MAX;
    double inv_T = 0.0;
    double inv_sqrt_T = 0.0;
    bool have_asymptotic_scale = false;

#if defined(__AVX2__)
    alignas(32) double num[16];
    alignas(32) double den[16];
    for (int a = 0; a < N; ++a) {
        eval_row_num_den(row_base + a, T, num[a], den[a], W_out[a],
                         inv_T, inv_sqrt_T, have_asymptotic_scale);
    }
    const int n_pad = (N + 3) & ~3;
    for (int a = N; a < n_pad; ++a) {
        num[a] = 0.0;
        den[a] = 1.0;
    }
    int a = 0;
    for (; a + 4 <= N; a += 4) {
        const __m256d q = _mm256_div_pd(_mm256_load_pd(num + a), _mm256_load_pd(den + a));
        _mm256_storeu_pd(t2_out + a, q);
    }
    if (a < N) {
        alignas(32) double tail[4];
        const __m256d q = _mm256_div_pd(_mm256_load_pd(num + a), _mm256_load_pd(den + a));
        _mm256_store_pd(tail, q);
        for (int r = 0; a + r < N; ++r) t2_out[a + r] = tail[r];
    }
#else
    for (int a = 0; a < N; ++a) {
        double num = 0.0, den = 1.0;
        eval_row_num_den(row_base + a, T, num, den, W_out[a],
                         inv_T, inv_sqrt_T, have_asymptotic_scale);
        t2_out[a] = num / den;
    }
#endif
}

}  // namespace gtoint::engine::rys
