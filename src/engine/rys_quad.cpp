// SPDX-License-Identifier: Apache-2.0

// rys_quad.cpp
//
// Implementation of rys::roots_weights(N, T, t2, W) — branched Hermite /
// Chebyshev evaluation, all in IEEE double precision.

#include "rys_quad.hpp"
#include "rys_cheb_coeffs.hpp"

#include <cmath>
#include <cassert>

namespace gtoint::engine::rys {

// Clenshaw evaluation of (1/2) C_0 + sum_{k=1..P} C_k T_k(Y), with Y in [-1, 1].
// `len` = P + 1 (number of stored coefficients).
static inline double clenshaw(const double* C, int len, double Y) {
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

// Paired Clenshaw for the common case where the u/w coefficient lengths
// match. Hot low-order Rys tables use len in [6, 9], so that range gets a
// fully unrolled recurrence; everything else falls back to a shared loop.
static inline void clenshaw_pair_same_len(const double* Cu, const double* Cw,
                                          int len, double Y,
                                          double* u_out, double* w_out) {
    if (len <= 0) {
        *u_out = 0.0;
        *w_out = 0.0;
        return;
    }

    double ubk1 = 0.0, ubk2 = 0.0;
    double wbk1 = 0.0, wbk2 = 0.0;
    const double Y2 = 2.0 * Y;

#define CLENSHAW_PAIR_STEP(K)                                                   \
    do {                                                                        \
        const double ubk = Y2 * ubk1 - ubk2 + Cu[K];                            \
        ubk2 = ubk1;                                                            \
        ubk1 = ubk;                                                             \
        const double wbk = Y2 * wbk1 - wbk2 + Cw[K];                            \
        wbk2 = wbk1;                                                            \
        wbk1 = wbk;                                                             \
    } while (0)

    switch (len) {
        case 9:
            CLENSHAW_PAIR_STEP(8);
            [[fallthrough]];
        case 8:
            CLENSHAW_PAIR_STEP(7);
            [[fallthrough]];
        case 7:
            CLENSHAW_PAIR_STEP(6);
            [[fallthrough]];
        case 6:
            CLENSHAW_PAIR_STEP(5);
            CLENSHAW_PAIR_STEP(4);
            CLENSHAW_PAIR_STEP(3);
            CLENSHAW_PAIR_STEP(2);
            CLENSHAW_PAIR_STEP(1);
            break;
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

template <int ROW>
static inline void roots_weights_row_fixed(double T, double TM,
                                           double* t2_out, double* W_out,
                                           double& inv_T,
                                           double& inv_sqrt_T,
                                           bool& have_asymptotic_scale) {
    constexpr int M = cheb::M_SUB;
    const int Tmax_int = cheb::T_MAX_TABLE[ROW];
    const double Tmax = static_cast<double>(Tmax_int);

    if (T >= Tmax) {
        if (!have_asymptotic_scale) {
            inv_T = 1.0 / T;
            inv_sqrt_T = 1.0 / std::sqrt(T);
            have_asymptotic_scale = true;
        }
        *t2_out = cheb::R2_HERMITE[ROW] * inv_T;
        *W_out  = cheb::W_HERMITE[ROW] * inv_sqrt_T;
        return;
    }

    const double scaled = TM / Tmax;
    int i = static_cast<int>(scaled) + 1;
    if (i > M) i = M;
    const double Y = 2.0 * scaled - static_cast<double>(2 * i - 1);

    const int off_row = ROW * cheb::OFF_ROW;
    const int u_begin = cheb::OFF_U[off_row + (i - 1)];
    const int u_end   = cheb::OFF_U[off_row + i];
    const int w_begin = cheb::OFF_W[off_row + (i - 1)];
    const int w_end   = cheb::OFF_W[off_row + i];
    const double* Cu = cheb::DAT_U + u_begin;
    const double* Cw = cheb::DAT_W + w_begin;
    const int Lu = u_end - u_begin;
    const int Lw = w_end - w_begin;

    double u, W;
    if (Lu == Lw) clenshaw_pair_same_len(Cu, Cw, Lu, Y, &u, &W);
    else {
        u = clenshaw(Cu, Lu, Y);
        W = clenshaw(Cw, Lw, Y);
    }
    *t2_out = u / (1.0 + u);
    *W_out  = W;
}

template <int N>
static inline void roots_weights_fixed(double T, double* t2_out, double* W_out) {
    constexpr int M = cheb::M_SUB;
    constexpr int row_base = N * cheb::N_MAX;
    const double TM = T * static_cast<double>(M);
    double inv_T = 0.0;
    double inv_sqrt_T = 0.0;
    bool have_asymptotic_scale = false;

    roots_weights_row_fixed<row_base + 0>(
        T, TM, t2_out + 0, W_out + 0,
        inv_T, inv_sqrt_T, have_asymptotic_scale);
    if constexpr (N >= 2) {
        roots_weights_row_fixed<row_base + 1>(
            T, TM, t2_out + 1, W_out + 1,
            inv_T, inv_sqrt_T, have_asymptotic_scale);
    }
    if constexpr (N >= 3) {
        roots_weights_row_fixed<row_base + 2>(
            T, TM, t2_out + 2, W_out + 2,
            inv_T, inv_sqrt_T, have_asymptotic_scale);
    }
}

void roots_weights_1(double T, double* t2_out, double* W_out) {
    roots_weights_fixed<1>(T, t2_out, W_out);
}

void roots_weights_2(double T, double* t2_out, double* W_out) {
    roots_weights_fixed<2>(T, t2_out, W_out);
}

void roots_weights_3(double T, double* t2_out, double* W_out) {
    roots_weights_fixed<3>(T, t2_out, W_out);
}

void roots_weights(int N, double T, double* t2_out, double* W_out) {
    assert(N >= 1 && N <= N_MAX);
    switch (N) {
        case 1:
            roots_weights_1(T, t2_out, W_out);
            return;
        case 2:
            roots_weights_2(T, t2_out, W_out);
            return;
        case 3:
            roots_weights_3(T, t2_out, W_out);
            return;
        default:
            break;
    }

    const int M = cheb::M_SUB;
    const int row_base = N * cheb::N_MAX;
    const double TM = T * static_cast<double>(M);
    double inv_T = 0.0;
    double inv_sqrt_T = 0.0;
    bool have_asymptotic_scale = false;

    for (int a = 0; a < N; ++a) {
        const int row = row_base + a;
        const int Tmax_int = cheb::T_MAX_TABLE[row];
        const double Tmax   = (double)Tmax_int;

        if (T >= Tmax) {
            // Hermite-asymptotic branch.
            if (!have_asymptotic_scale) {
                inv_T = 1.0 / T;
                inv_sqrt_T = 1.0 / std::sqrt(T);
                have_asymptotic_scale = true;
            }
            t2_out[a] = cheb::R2_HERMITE[row] * inv_T;
            W_out [a] = cheb::W_HERMITE[row] * inv_sqrt_T;
        } else {
            // Chebyshev-interpolation branch on sub-interval i in 1..M.
            // scaled = T * M / Tmax in [0, M); i = floor(scaled) + 1.
            const double scaled = TM / Tmax;
            int i = static_cast<int>(scaled) + 1;
            if (i > M) i = M;
            const double Y = 2.0 * scaled - static_cast<double>(2 * i - 1);

            const int off_row = row * cheb::OFF_ROW;
            const int u_begin = cheb::OFF_U[off_row + (i - 1)];
            const int u_end   = cheb::OFF_U[off_row + i];
            const int w_begin = cheb::OFF_W[off_row + (i - 1)];
            const int w_end   = cheb::OFF_W[off_row + i];
            const double* Cu = cheb::DAT_U + u_begin;
            const double* Cw = cheb::DAT_W + w_begin;
            const int     Lu = u_end - u_begin;
            const int     Lw = w_end - w_begin;

            double u, W;
            if (Lu == Lw) clenshaw_pair_same_len(Cu, Cw, Lu, Y, &u, &W);
            else {
                u = clenshaw(Cu, Lu, Y);
                W = clenshaw(Cw, Lw, Y);
            }
            t2_out[a] = u / (1.0 + u);
            W_out [a] = W;
        }
    }
}

}  // namespace gtoint::engine::rys
