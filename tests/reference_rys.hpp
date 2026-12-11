// SPDX-License-Identifier: Apache-2.0
//
// Quadruple-precision (__float128) Rys roots and weights.
//
// For the weight exp(-T t^2) on [0, 1] and the variable x = t^2, the roots
// x_i and weights w_i of the N-point Gaussian quadrature satisfy
//     sum_i w_i x_i^k = int_0^1 t^(2k) exp(-T t^2) dt = F_k(T),  k = 0 .. 2N-1.
// They are computed here by a method unrelated to the library's Chebyshev
// tables (src/engine/rys_quad.cpp):
//   1. the measure is discretized by a composite Gauss-Legendre rule in t
//      (12 panels of 48 points on [0, min(1, sqrt(250/T))]; the integrand is
//      entire, so the rule is exact far beyond 34 digits, and what is cut off
//      is below exp(-250) times a power of 10 for the moments used);
//   2. the discretized Stieltjes procedure gives the three-term recurrence of
//      the monic orthogonal polynomials in x;
//   3. the roots are found by bisection on the Sturm sequence of the Jacobi
//      matrix, the weights are the Christoffel numbers.
// benchmarks/accuracy_cause.cpp checks the result against the Boys function
// of reference_eri.hpp (moments k = 0 .. 2N-1).

#pragma once

#include "reference_eri.hpp"

#include <quadmath.h>

#include <cstddef>
#include <vector>

namespace ref {

namespace detail {

struct GaussLegendre {
    std::vector<real> x, w;  // nodes and weights on [-1, 1]
};

inline const GaussLegendre& gauss_legendre_48()
{
    static const GaussLegendre rule = [] {
        const int n = 48;
        GaussLegendre g;
        g.x.resize(n);
        g.w.resize(n);
        for (int i = 0; i < n; ++i) {
            real x = cosq(M_PIq * (i + real(0.75)) / (n + real(0.5)));
            real dp = 0;
            for (int it = 0; it < 100; ++it) {
                real p0 = 1, p1 = x;
                for (int k = 2; k <= n; ++k) {
                    const real p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n * (x * p1 - p0) / (x * x - 1);
                const real dx = p1 / dp;
                x -= dx;
                if (fabsq(dx) < real(1e-33Q)) break;
            }
            g.x[static_cast<std::size_t>(i)] = x;
            g.w[static_cast<std::size_t>(i)] = 2 / ((1 - x * x) * dp * dp);
        }
        return g;
    }();
    return rule;
}

}  // namespace detail

// Roots x[i] = t_i^2 (ascending) and weights w[i], i = 0 .. N-1.
inline void rys_roots_weights(int N, real T, real* x, real* w)
{
    const detail::GaussLegendre& gl = detail::gauss_legendre_48();
    const int panels = 12;
    const real tmax = (T > 250) ? sqrtq(real(250) / T) : real(1);
    const std::size_t M = static_cast<std::size_t>(panels) * gl.x.size();
    std::vector<real> xs(M), ws(M);
    std::size_t m = 0;
    for (int p = 0; p < panels; ++p) {
        const real a = tmax * p / panels, b = tmax * (p + 1) / panels;
        for (std::size_t i = 0; i < gl.x.size(); ++i) {
            const real t = (a + b) / 2 + (b - a) / 2 * gl.x[i];
            xs[m] = t * t;
            ws[m] = (b - a) / 2 * gl.w[i] * expq(-T * t * t);
            ++m;
        }
    }
    // Stieltjes: p_(k+1) = (x - alpha_k) p_k - beta_k p_(k-1), h_k = <p_k, p_k>
    const std::size_t n = static_cast<std::size_t>(N);
    std::vector<real> alpha(n), beta(n), h(n);
    std::vector<real> pm(M, real(0)), p0(M, real(1));
    for (std::size_t k = 0; k < n; ++k) {
        real s0 = 0, s1 = 0;
        for (std::size_t j = 0; j < M; ++j) {
            const real q = ws[j] * p0[j] * p0[j];
            s0 += q;
            s1 += q * xs[j];
        }
        h[k] = s0;
        alpha[k] = s1 / s0;
        beta[k] = (k == 0) ? s0 : s0 / h[k - 1];
        for (std::size_t j = 0; j < M; ++j) {
            const real pn = (xs[j] - alpha[k]) * p0[j] - (k == 0 ? real(0) : beta[k] * pm[j]);
            pm[j] = p0[j];
            p0[j] = pn;
        }
    }
    // number of roots of p_N below z (Sturm sequence of the Jacobi matrix)
    const auto below = [&](real z) {
        int count = 0;
        real q = alpha[0] - z;
        if (q < 0) ++count;
        for (std::size_t k = 1; k < n; ++k) {
            if (q == 0) q = real(1e-4000Q);
            q = (alpha[k] - z) - beta[k] / q;
            if (q < 0) ++count;
        }
        return count;
    };
    for (int i = 0; i < N; ++i) {
        real lo = 0, hi = tmax * tmax;
        for (int it = 0; it < 140; ++it) {
            const real mid = (lo + hi) / 2;
            if (mid == lo || mid == hi) break;
            if (below(mid) > i) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        const real z = (lo + hi) / 2;
        x[i] = z;
        real sum = 0, a = 0, b = 1;  // p_(k-1)(z), p_k(z)
        for (std::size_t k = 0; k < n; ++k) {
            sum += b * b / h[k];
            const real c = (z - alpha[k]) * b - (k == 0 ? real(0) : beta[k] * a);
            a = b;
            b = c;
        }
        w[i] = 1 / sum;
    }
}

}  // namespace ref
