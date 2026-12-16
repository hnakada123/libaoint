// SPDX-License-Identifier: Apache-2.0

// rys_quad_quadmath.hpp
//
// Shared IEEE-quad-precision routines for Rys-quadrature analysis.
// Included by rys_tmax.cpp and rys_chebyshev.cpp.
//
// The formal reference for the algorithms here (derivations, T_MAX tables,
// design rationale) is docs/rys-quadrature.html.
//
// All floating-point arithmetic uses __float128 (~34 decimal digits)
// via libquadmath, so that the measurable numerical residual is
// dominated by whatever approximation the caller is investigating
// (Hermite-asymptotic truncation, Chebyshev-interpolation truncation,
// etc.) rather than by arithmetic roundoff.

#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <vector>
#include <algorithm>
#include <quadmath.h>

namespace libaoint::tools::rys_q {

using std::vector;
using quad = __float128;

// Constants -----------------------------------------------------------------
inline const quad QPI        = 3.14159265358979323846264338327950288Q;
inline const quad QSQRTPI    = 1.77245385090551602729816748334114518Q;
inline const quad QINVSQRTPI = 0.564189583547756286948079451560772586Q;
inline const quad QPIM4      = 0.751125544464942682127443125714489554Q; // pi^{-1/4}

// Pretty-print helper for quad (fixed width).
inline void fmt_quad(char* buf, size_t sz, quad x, int prec = 18) {
    char fmt[32];
    std::snprintf(fmt, sizeof(fmt), "%%.%dQe", prec);
    quadmath_snprintf(buf, sz, fmt, x);
}

// ==========================================================================
// Boys function F_m(T) = int_0^1 t^(2m) exp(-T t^2) dt, m = 0..mmax.
// Uses upward recurrence for T > mmax+2, otherwise a series-anchored
// downward recurrence (rescaled to the exact F_0).
// ==========================================================================
inline vector<quad> boys_q(int mmax, quad T) {
    vector<quad> F(mmax + 1);
    if (T < (quad)1e-30Q) {
        for (int m = 0; m <= mmax; ++m) F[m] = 1.0Q / (2.0Q * m + 1.0Q);
        return F;
    }
    quad sqrtT = sqrtq(T);
    quad F0    = 0.5Q * QSQRTPI / sqrtT * erfq(sqrtT);
    F[0] = F0;
    if (mmax == 0) return F;
    quad eT = expq(-T);
    if (T > (quad)(mmax + 2)) {
        for (int m = 1; m <= mmax; ++m)
            F[m] = ((2.0Q * m - 1.0Q) * F[m-1] - eT) / (2.0Q * T);
    } else {
        int Mstart = mmax + 120;
        quad term = 1.0Q / (2.0Q * Mstart + 1.0Q);
        quad S = term;
        for (int k = 1; k < 4000; ++k) {
            term *= T / (2.0Q * Mstart + 2.0Q * k + 1.0Q);
            S += term;
            if (fabsq(term) < (quad)1e-40Q * fabsq(S)) break;
        }
        quad Fm = S * eT;
        for (int m = Mstart; m >= 1; --m) {
            quad Fm_prev = (2.0Q * T * Fm + eT) / (2.0Q * m - 1.0Q);
            if (m - 1 <= mmax) F[m - 1] = Fm_prev;
            Fm = Fm_prev;
        }
        quad scale = F0 / F[0];
        for (int m = 0; m <= mmax; ++m) F[m] *= scale;
    }
    return F;
}

// ==========================================================================
// Gauss-Hermite positive roots of H_{2N}(x), physicists' convention.
// Normalized recurrence + Newton iteration (NR-style starting guesses).
// r[0] < r[1] < ... < r[N-1].
// ==========================================================================
inline void hermite_pos_roots_q(int N, vector<quad>& r) {
    int n = 2 * N;
    r.assign(N, (quad)0);
    const quad eps = (quad)1e-34Q;
    quad z = 0;
    for (int i = 0; i < N; ++i) {
        if (i == 0) {
            double tn = (double)(2 * n + 1);
            z = (quad)(std::sqrt(tn) - 1.85575 * std::pow(tn, -1.0/6.0));
        } else if (i == 1) {
            z -= (quad)(1.14 * std::pow((double)n, 0.426)) / z;
        } else if (i == 2) {
            z = 1.86Q * z - 0.86Q * r[N - 1];
        } else if (i == 3) {
            z = 1.91Q * z - 0.91Q * r[N - 2];
        } else {
            z = 2.0Q * z - r[N - 1 - (i - 2)];
        }
        for (int it = 0; it < 80; ++it) {
            quad p1 = QPIM4, p2 = 0;
            for (int j = 1; j <= n; ++j) {
                quad p3 = p2;
                p2 = p1;
                p1 = z * sqrtq(2.0Q / (quad)j) * p2
                   - sqrtq((quad)(j - 1) / (quad)j) * p3;
            }
            quad pp = sqrtq((quad)(2 * n)) * p2;
            quad z1 = z;
            z -= p1 / pp;
            if (fabsq(z - z1) <= eps * fabsq(z)) break;
        }
        r[N - 1 - i] = z;
    }
}

// Hermite Rys weight w_alpha:
//   1 / w_alpha = sum_{i=0..N-1} [2 / (sqrt(pi) 2^{2i} (2i)!)] H_{2i}(r_alpha)^2.
inline quad hermite_rys_weight_q(int N, quad r) {
    int max_k = 2 * (N - 1);
    vector<quad> H(std::max(max_k + 1, 2), (quad)0);
    H[0] = 1.0Q;
    H[1] = 2.0Q * r;
    for (int k = 1; k < max_k; ++k)
        H[k + 1] = 2.0Q * r * H[k] - 2.0Q * k * H[k - 1];

    quad inv_w = 0;
    quad fact = 1.0Q, pow4 = 1.0Q;
    for (int i = 0; i < N; ++i) {
        if (i > 0) {
            fact *= (2.0Q * i - 1.0Q) * (2.0Q * i);
            pow4 *= 4.0Q;
        }
        quad coef = 2.0Q * QINVSQRTPI / (pow4 * fact);
        inv_w += coef * H[2 * i] * H[2 * i];
    }
    return 1.0Q / inv_w;
}

// ==========================================================================
// Cholesky of symmetric positive-definite F (nxn) into upper triangular K
// with K^T K = F; inverse of upper triangular K -> C = K^{-1}.
// ==========================================================================
inline bool cholesky_upper_q(const vector<quad>& F, int n, vector<quad>& K) {
    K.assign(n * n, (quad)0);
    for (int j = 0; j < n; ++j) {
        quad s = F[j * n + j];
        for (int k = 0; k < j; ++k) s -= K[k * n + j] * K[k * n + j];
        if (!(s > (quad)0)) return false;
        K[j * n + j] = sqrtq(s);
        for (int i = j + 1; i < n; ++i) {
            quad sij = F[j * n + i];
            for (int k = 0; k < j; ++k) sij -= K[k * n + j] * K[k * n + i];
            K[j * n + i] = sij / K[j * n + j];
        }
    }
    return true;
}

inline void invert_upper_q(const vector<quad>& K, int n, vector<quad>& C) {
    C.assign(n * n, (quad)0);
    for (int j = 0; j < n; ++j) {
        C[j * n + j] = 1.0Q / K[j * n + j];
        for (int i = j - 1; i >= 0; --i) {
            quad s = 0;
            for (int k = i + 1; k <= j; ++k)
                s -= K[i * n + k] * C[k * n + j];
            C[i * n + j] = s / K[i * n + i];
        }
    }
}

// ==========================================================================
// Direct Rys (orthonormal) polynomial state: Cmat upper triangular,
// Ctil the coefficients of the N-th u-polynomial.
// ==========================================================================
struct RysDirectQ {
    int N = 0;
    int M = 0;
    vector<quad> Cmat;
    vector<quad> Ctil;
};

inline bool build_rys_direct_q(int N, quad T, RysDirectQ& rd) {
    rd.N = N;
    rd.M = N + 1;
    int M = rd.M;
    vector<quad> Fm = boys_q(2 * N, T);
    vector<quad> F(M * M);
    for (int k = 0; k < M; ++k)
        for (int l = 0; l < M; ++l)
            F[k * M + l] = Fm[k + l];

    vector<quad> K;
    if (!cholesky_upper_q(F, M, K)) return false;
    invert_upper_q(K, M, rd.Cmat);

    vector<quad> Ck(M);
    for (int k = 0; k < M; ++k) Ck[k] = rd.Cmat[k * M + N];

    vector<quad> fact(M + 1);
    fact[0] = 1.0Q;
    for (int i = 1; i <= M; ++i) fact[i] = fact[i - 1] * (quad)i;

    rd.Ctil.assign(M, (quad)0);
    for (int l = 0; l <= N; ++l) {
        quad sum = 0;
        for (int k = 0; k <= l; ++k)
            sum += (fact[N - k] / fact[l - k]) * Ck[k];
        rd.Ctil[l] = sum / fact[N - l];
    }
    return true;
}

inline void eval_upoly_q(const vector<quad>& Ctil, int N, quad u,
                          quad& p, quad& dp) {
    p = Ctil[N];
    dp = 0;
    for (int l = N - 1; l >= 0; --l) {
        dp = dp * u + p;
        p  = p  * u + Ctil[l];
    }
}

inline quad newton_refine_u_q(const vector<quad>& Ctil, int N, quad u0) {
    quad u = (u0 > (quad)0) ? u0 : (quad)1e-3Q;
    for (int it = 0; it < 400; ++it) {
        quad p, dp;
        eval_upoly_q(Ctil, N, u, p, dp);
        if (fabsq(dp) < (quad)1e-300Q) break;
        quad du = p / dp;
        u -= du;
        if (!(u > (quad)0)) u = (u + du) * 0.5Q;
        if (fabsq(du) <= (quad)1e-34Q * ((quad)1 + fabsq(u))) break;
    }
    return u;
}

// Christoffel-Darboux kernel: sum_{i=0}^{N-1} R_i(t^2)^2 = 1 / W_alpha.
inline quad christoffel_kernel_q(const vector<quad>& Cmat, int N, quad t2) {
    int M = N + 1;
    quad K = 0;
    for (int i = 0; i <= N - 1; ++i) {
        quad P = Cmat[i * M + i];
        for (int k = i - 1; k >= 0; --k)
            P = P * t2 + Cmat[k * M + i];
        K += P * P;
    }
    return K;
}

inline quad compute_W_direct_q(const vector<quad>& Cmat, int N, quad t2) {
    return 1.0Q / christoffel_kernel_q(Cmat, N, t2);
}

// ==========================================================================
// find_tmax (Hermite-asymptotic truncation error crossing a threshold).
// Returns the smallest natural T for which the Hermite approximation agrees
// with the direct-Newton reference to within `tol` for u, t^2 and W.
// Returns -1 if none found in [T_lo, T_hi].
// ==========================================================================
inline int find_tmax(int N, int alpha_idx,
                     const vector<quad>& r_all,
                     const vector<quad>& wh_all,
                     quad tol,
                     int T_hi = 500) {
    quad r  = r_all[alpha_idx];
    quad r2 = r * r;
    quad wh = wh_all[alpha_idx];

    int T_lo = (int)((double)r2) + 1;
    if (T_lo < 1) T_lo = 1;

    for (int T = T_lo; T <= T_hi; ++T) {
        quad Tq = (quad)T;
        if (Tq <= r2) continue;

        quad u_h  = r2 / (Tq - r2);
        quad t2_h = u_h / (1.0Q + u_h);
        quad W_h  = wh / sqrtq(Tq);

        RysDirectQ rd;
        if (!build_rys_direct_q(N, Tq, rd)) continue;
        quad u_d  = newton_refine_u_q(rd.Ctil, N, u_h);
        if (!(u_d > (quad)0)) continue;
        quad t2_d = u_d / (1.0Q + u_d);
        quad W_d  = compute_W_direct_q(rd.Cmat, N, t2_d);

        quad err_u  = fabsq(u_h  - u_d ) / fabsq(u_d );
        quad err_t2 = fabsq(t2_h - t2_d) / fabsq(t2_d);
        quad err_W  = fabsq(W_h  - W_d ) / fabsq(W_d );

        if (err_u <= tol && err_t2 <= tol && err_W <= tol)
            return T;
    }
    return -1;
}

}  // namespace libaoint::tools::rys_q
