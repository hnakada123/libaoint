// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified 1D McMurchie-Davidson Hermite expansion `E^{ij}_t` and cancellation-free
// 1st- and 2nd-order nuclear-center derivative recurrences (`double`, `Vec4d`,
// `Vec8d`) shared across `md_1e`, `md_1e_coulomb_internal`, `hermite`, and
// `eri_hermite_ss_deriv`.
//
// Mathematical stability guarantee:
//   Naive upward-shift differentiation `E^{(2,0)}_{i,j,t} = 4*a^2*E_{i+2,j,t}
//   - 2*a*(2*i+1)*E_{i,j,t} + i*(i-1)*E_{i-2,j,t}` suffers O(a / b) digits of
//   catastrophic cancellation whenever `a >> b` and `A ~ B` (e.g. losing >6
//   digits at `a = 1e5, b = 0.1` because `4*a^2*sigma ~ 2*a` cancels `-2*a`).
//
//   Here `E^{(1,0)}`, `E^{(0,1)}`, `E^{(2,0)}`, `E^{(0,2)}`, and `E^{(1,1)}` are
//   evaluated directly from exact O(1)-bounded seeds:
//     E^{(1,0)}_{0,0,0} = g_A,                E^{(1,0)}_{0,0,1} = w_A
//     E^{(2,0)}_{0,0,0} = g_A^2 - 2*mu,       E^{(2,0)}_{0,0,1} = 2*g_A*w_A,  E^{(2,0)}_{0,0,2} = w_A^2
//     E^{(1,1)}_{0,0,0} = 2*mu - g_A^2,       E^{(1,1)}_{0,0,1} = g_A*(w_B - w_A), E^{(1,1)}_{0,0,2} = w_A*w_B
//   followed by the exact differentiation of `(x - A)*phi_i` / `(x - B)*phi_j`:
//     E^{(1,0)}_{i+1, 0, t} = H_A(E^{(1,0)}_{i, 0, .})_t - E_{i, 0, t}
//     E^{(2,0)}_{i+1, 0, t} = H_A(E^{(2,0)}_{i, 0, .})_t - 2 * E^{(1,0)}_{i, 0, t}
//     E^{(d_A,0)}_{i, j+1, t} = H_B(E^{(d_A,0)}_{i, j, .})_t
//   which contains ZERO `alpha^2 - alpha` or `beta^2 - beta` terms at any `(i, j, t)`.

#include "simd512.hpp"

namespace libaoint::engine {

// Base 1D Hermite expansion `E[i * stride_i + j * stride_j + t]` (`0 <= t <= i + j`).
template <class Val>
inline void eval_hermite_e_1d(
    int imax,
    int jmax,
    Val sigma,
    Val xpa,
    Val xpb,
    int stride_i,
    int stride_j,
    Val* __restrict__ E,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [stride_i, stride_j](int i, int j, int t) noexcept {
        return i * stride_i + j * stride_j + t;
    };

    E[idx(0, 0, 0)] = e000;
    for (int i = 0; i < imax; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * E[idx(i, 0, t - 1)];
            if (t <= i) v += xpa * E[idx(i, 0, t)];
            if (t + 1 <= i) v += Val(static_cast<double>(t + 1)) * E[idx(i, 0, t + 1)];
            E[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= imax; ++i) {
        for (int j = 0; j < jmax; ++j) {
            const int lsum = i + j;
            for (int t = 0; t <= lsum + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * E[idx(i, j, t - 1)];
                if (t <= lsum) v += xpb * E[idx(i, j, t)];
                if (t + 1 <= lsum) v += Val(static_cast<double>(t + 1)) * E[idx(i, j, t + 1)];
                E[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Cancellation-free 1st derivative w.r.t. center A (`0 <= t <= i + j + 1`).
// Requires `E` populated for `0 <= i <= la` (`j == 0` is sufficient!).
template <class Val>
inline void eval_hermite_e_deriv1_a_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wa,
    Val ga,
    int e_si,
    const Val* __restrict__ E,
    int out_si,
    int out_sj,
    Val* __restrict__ EA,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    EA[idx(0, 0, 0)] = ga * e000;
    EA[idx(0, 0, 1)] = wa * e000;

    for (int i = 0; i < la; ++i) {
        const int deg = i + 1;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * EA[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * EA[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EA[idx(i, 0, t + 1)];
            if (t <= i) v -= E[i * e_si + t];
            EA[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + 1;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * EA[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * EA[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EA[idx(i, j, t + 1)];
                EA[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Cancellation-free 1st derivative w.r.t. center B (`0 <= t <= i + j + 1`).
// Requires `E` populated for `0 <= i <= la, 0 <= j <= lb`.
template <class Val>
inline void eval_hermite_e_deriv1_b_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wb,
    Val gb,
    int e_si,
    int e_sj,
    const Val* __restrict__ E,
    int out_si,
    int out_sj,
    Val* __restrict__ EB,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    EB[idx(0, 0, 0)] = gb * e000;
    EB[idx(0, 0, 1)] = wb * e000;

    for (int i = 0; i < la; ++i) {
        const int deg = i + 1;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * EB[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * EB[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EB[idx(i, 0, t + 1)];
            EB[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + 1;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * EB[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * EB[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EB[idx(i, j, t + 1)];
                if (t <= i + j) v -= E[i * e_si + j * e_sj + t];
                EB[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Cancellation-free 2nd derivative w.r.t. center A (`0 <= t <= i + j + 2`).
// Requires `EA` populated for `0 <= i <= la` (`j == 0` is sufficient!).
template <class Val>
inline void eval_hermite_e_deriv2_aa_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wa,
    Val ga,
    Val two_mu,
    int ea_si,
    const Val* __restrict__ EA,
    int out_si,
    int out_sj,
    Val* __restrict__ EAA,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    EAA[idx(0, 0, 0)] = (ga * ga - two_mu) * e000;
    EAA[idx(0, 0, 1)] = (Val(2.0) * ga * wa) * e000;
    EAA[idx(0, 0, 2)] = (wa * wa) * e000;

    for (int i = 0; i < la; ++i) {
        const int deg = i + 2;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * EAA[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * EAA[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EAA[idx(i, 0, t + 1)];
            if (t <= i + 1) v -= Val(2.0) * EA[i * ea_si + t];
            EAA[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + 2;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * EAA[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * EAA[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EAA[idx(i, j, t + 1)];
                EAA[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Cancellation-free 2nd derivative w.r.t. center B (`0 <= t <= i + j + 2`).
// Requires `EB` populated for `0 <= i <= la, 0 <= j <= lb`.
template <class Val>
inline void eval_hermite_e_deriv2_bb_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wb,
    Val gb,
    Val two_mu,
    int eb_si,
    int eb_sj,
    const Val* __restrict__ EB,
    int out_si,
    int out_sj,
    Val* __restrict__ EBB,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    EBB[idx(0, 0, 0)] = (gb * gb - two_mu) * e000;
    EBB[idx(0, 0, 1)] = (Val(2.0) * gb * wb) * e000;
    EBB[idx(0, 0, 2)] = (wb * wb) * e000;

    for (int i = 0; i < la; ++i) {
        const int deg = i + 2;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * EBB[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * EBB[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EBB[idx(i, 0, t + 1)];
            EBB[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + 2;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * EBB[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * EBB[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EBB[idx(i, j, t + 1)];
                if (t <= i + j + 1) v -= Val(2.0) * EB[i * eb_si + j * eb_sj + t];
                EBB[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Cancellation-free mixed 2nd derivative d^2/(dA dB) (`0 <= t <= i + j + 2`).
// Requires `EB` populated for `0 <= i <= la` (`j == 0`) and `EA` for `0 <= i <= la, 0 <= j <= lb`.
template <class Val>
inline void eval_hermite_e_mixed_ab_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wa,
    Val wb,
    Val ga,
    Val two_mu,
    int ea_si,
    int ea_sj,
    const Val* __restrict__ EA,
    int eb_si,
    const Val* __restrict__ EB,
    int out_si,
    int out_sj,
    Val* __restrict__ EAB,
    Val e000 = Val(1.0)) noexcept
{
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    EAB[idx(0, 0, 0)] = (two_mu - ga * ga) * e000;
    EAB[idx(0, 0, 1)] = (ga * (wb - wa)) * e000;
    EAB[idx(0, 0, 2)] = (wa * wb) * e000;

    for (int i = 0; i < la; ++i) {
        const int deg = i + 2;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * EAB[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * EAB[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EAB[idx(i, 0, t + 1)];
            if (t <= i + 1) v -= EB[i * eb_si + t];
            EAB[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + 2;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * EAB[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * EAB[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * EAB[idx(i, j, t + 1)];
                if (t <= i + j + 1) v -= EA[i * ea_si + j * ea_sj + t];
                EAB[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Generic upward `(i, j)` propagator for `E^{(P, Q)}_{i, j, t}` (`0 <= t <= i + j + P + Q`)
// given pre-seeded `out[0, 0, 0..P+Q]`, `prev_p = E^{(P-1, Q)}` (when `P > 0`), and
// `prev_q = E^{(P, Q-1)}` (when `Q > 0`).
template <int P, int Q, class Val>
inline void propagate_hermite_pq_1d(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    int prev_p_si,
    const Val* __restrict__ prev_p,
    int prev_q_si,
    int prev_q_sj,
    const Val* __restrict__ prev_q,
    int out_si,
    int out_sj,
    Val* __restrict__ out) noexcept
{
    constexpr int kOrd = P + Q;
    auto idx = [out_si, out_sj](int i, int j, int t) noexcept {
        return i * out_si + j * out_sj + t;
    };

    for (int i = 0; i < la; ++i) {
        const int deg = i + kOrd;
        for (int t = 0; t <= deg + 1; ++t) {
            Val v(0.0);
            if (t > 0) v += sigma * out[idx(i, 0, t - 1)];
            if (t <= deg) v += xpa * out[idx(i, 0, t)];
            if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * out[idx(i, 0, t + 1)];
            if constexpr (P > 0) {
                if (t <= deg - 1) {
                    v -= Val(static_cast<double>(P)) * prev_p[i * prev_p_si + t];
                }
            }
            out[idx(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j < lb; ++j) {
            const int deg = i + j + kOrd;
            for (int t = 0; t <= deg + 1; ++t) {
                Val v(0.0);
                if (t > 0) v += sigma * out[idx(i, j, t - 1)];
                if (t <= deg) v += xpb * out[idx(i, j, t)];
                if (t + 1 <= deg) v += Val(static_cast<double>(t + 1)) * out[idx(i, j, t + 1)];
                if constexpr (Q > 0) {
                    if (t <= deg - 1) {
                        v -= Val(static_cast<double>(Q)) *
                             prev_q[i * prev_q_si + j * prev_q_sj + t];
                    }
                }
                out[idx(i, j + 1, t)] = v;
            }
        }
    }
}

// Scratch buffers for `eval_ovlp_kin_1d_a_tables`, sized strictly to the tables
// needed by `(IsKinetic, DerivOrder)` so callers can host large high-L / higher-
// derivative instances in `ScratchArena` instead of the thread stack.
template <bool IsKinetic, int DerivOrder, int MaxDim, class Val>
struct OvlpKin1dEScratch {
    static constexpr int kMaxT = 2 * MaxDim + 5;
    static constexpr int kSJ = kMaxT;
    static constexpr int kSI = (MaxDim + 1) * kSJ;
    static constexpr int kBufSz = (MaxDim + 1) * kSI;

    struct UnusedBuf {};

    Val E00[kBufSz];
    std::conditional_t<(DerivOrder >= 1 || IsKinetic), Val[kBufSz], UnusedBuf> E10;
    std::conditional_t<(DerivOrder >= 2 || (IsKinetic && DerivOrder >= 1)), Val[kBufSz], UnusedBuf>
        E20;
    std::conditional_t<IsKinetic, Val[kBufSz], UnusedBuf> E01;
    std::conditional_t<IsKinetic, Val[kBufSz], UnusedBuf> E11;
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Val[kBufSz], UnusedBuf> E21;
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Val[kBufSz], UnusedBuf> E30;
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Val[kBufSz], UnusedBuf> E31;
};

// Cancellation-free 1D overlap (`S0, S1, S2`) and optional kinetic (`D0, D1, D2`)
// tables differentiated up to `DerivOrder` (`0..2`) with respect to center `A`
// (`X == 0`; for `X == 1`, swap `(la, lb)`, `(xpa, xpb)`, `(wa, wb)`, `(ga, gb)`
// and transpose `[j][i] -> [i][j]`).
template <bool IsKinetic, int DerivOrder, int MaxDim, class Val, class UnusedTbl>
inline void eval_ovlp_kin_1d_a_tables(
    int la,
    int lb,
    Val sigma,
    Val xpa,
    Val xpb,
    Val wa,
    Val wb,
    Val ga,
    Val gb,
    Val two_mu,
    OvlpKin1dEScratch<IsKinetic, DerivOrder, MaxDim, Val>& work,
    Val (&S0)[MaxDim + 1][MaxDim + 1],
    std::conditional_t<(DerivOrder >= 1), Val[MaxDim + 1][MaxDim + 1], UnusedTbl>& S1,
    std::conditional_t<(DerivOrder >= 2), Val[MaxDim + 1][MaxDim + 1], UnusedTbl>& S2,
    std::conditional_t<IsKinetic, Val[MaxDim + 1][MaxDim + 1], UnusedTbl>& D0,
    std::conditional_t<(IsKinetic && DerivOrder >= 1), Val[MaxDim + 1][MaxDim + 1], UnusedTbl>& D1,
    std::conditional_t<(IsKinetic && DerivOrder >= 2), Val[MaxDim + 1][MaxDim + 1], UnusedTbl>& D2) noexcept
{
    using Scratch = OvlpKin1dEScratch<IsKinetic, DerivOrder, MaxDim, Val>;
    constexpr int kSJ = Scratch::kSJ;
    constexpr int kSI = Scratch::kSI;

    eval_hermite_e_1d(la, lb, sigma, xpa, xpb, kSI, kSJ, work.E00);
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            S0[i][j] = work.E00[i * kSI + j * kSJ];
        }
    }

    if constexpr (DerivOrder >= 1 || IsKinetic) {
        eval_hermite_e_deriv1_a_1d(
            la, lb, sigma, xpa, xpb, wa, ga, kSI, work.E00, kSI, kSJ, work.E10);
        if constexpr (DerivOrder >= 1) {
            for (int i = 0; i <= la; ++i) {
                for (int j = 0; j <= lb; ++j) {
                    S1[i][j] = work.E10[i * kSI + j * kSJ];
                }
            }
        }
    }

    if constexpr (DerivOrder >= 2 || (IsKinetic && DerivOrder >= 1)) {
        eval_hermite_e_deriv2_aa_1d(
            la, lb, sigma, xpa, xpb, wa, ga, two_mu, kSI, work.E10, kSI, kSJ, work.E20);
        if constexpr (DerivOrder >= 2) {
            for (int i = 0; i <= la; ++i) {
                for (int j = 0; j <= lb; ++j) {
                    S2[i][j] = work.E20[i * kSI + j * kSJ];
                }
            }
        }
    }

    if constexpr (IsKinetic) {
        eval_hermite_e_deriv1_b_1d(
            la, 0, sigma, xpa, xpb, wb, gb, kSI, kSJ, work.E00, kSI, kSJ, work.E01);

        eval_hermite_e_mixed_ab_1d(
            la, lb, sigma, xpa, xpb, wa, wb, ga, two_mu,
            kSI, kSJ, work.E10, kSI, work.E01, kSI, kSJ, work.E11);
        for (int i = 0; i <= la; ++i) {
            for (int j = 0; j <= lb; ++j) {
                D0[i][j] = work.E11[i * kSI + j * kSJ];
            }
        }

        if constexpr (DerivOrder >= 1) {
            const Val ga2 = ga * ga;
            const Val wa2 = wa * wa;
            work.E21[0] = ga * (Val(3.0) * two_mu - ga2);
            work.E21[1] = (ga2 - two_mu) * (wb - Val(2.0) * wa);
            work.E21[2] = ga * wa * (Val(2.0) * wb - wa);
            work.E21[3] = wa2 * wb;
            propagate_hermite_pq_1d<2, 1>(
                la, lb, sigma, xpa, xpb, kSI, work.E11, kSI, kSJ, work.E20, kSI, kSJ, work.E21);
            for (int i = 0; i <= la; ++i) {
                for (int j = 0; j <= lb; ++j) {
                    D1[i][j] = work.E21[i * kSI + j * kSJ];
                }
            }

            if constexpr (DerivOrder >= 2) {
                const Val three_2mu = Val(3.0) * two_mu;
                work.E30[0] = ga * (ga2 - three_2mu);
                work.E30[1] = Val(3.0) * wa * (ga2 - two_mu);
                work.E30[2] = Val(3.0) * ga * wa2;
                work.E30[3] = wa2 * wa;
                propagate_hermite_pq_1d<3, 0, Val>(
                    la, lb, sigma, xpa, xpb, kSI, work.E20, 0, 0,
                    static_cast<const Val*>(nullptr), kSI, kSJ, work.E30);

                work.E31[0] = (Val(6.0) * two_mu - ga2) * ga2 - Val(3.0) * (two_mu * two_mu);
                work.E31[1] = ga * (ga2 - three_2mu) * (wb - Val(3.0) * wa);
                work.E31[2] = Val(3.0) * wa * (ga2 - two_mu) * (wb - wa);
                work.E31[3] = ga * wa2 * (Val(3.0) * wb - wa);
                work.E31[4] = (wa2 * wa) * wb;
                propagate_hermite_pq_1d<3, 1>(
                    la, lb, sigma, xpa, xpb, kSI, work.E21, kSI, kSJ, work.E30, kSI, kSJ, work.E31);
                for (int i = 0; i <= la; ++i) {
                    for (int j = 0; j <= lb; ++j) {
                        D2[i][j] = work.E31[i * kSI + j * kSJ];
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::engine
