// SPDX-License-Identifier: Apache-2.0

// rys_eri.hpp
//
// Two-electron repulsion integral engine using Rys quadrature (HGP + HRR).
// Supports any angular momentum la, lb, lc, ld in [0, L_MAX] = [0, 6]
// (i.e. up to (ii|ii)).

#pragma once

namespace gtoint::engine::rys {

inline constexpr int L_MAX = 6;                    // i shells supported
inline constexpr int LSUM_MAX = 4 * L_MAX;         // 24
inline constexpr int N_RYS_MAX = LSUM_MAX / 2 + 1; // 13

// Number of Cartesian components for a shell of angular momentum L:
// ncart(L) = (L+1)(L+2)/2.
constexpr int ncart(int L) { return (L + 1) * (L + 2) / 2; }

// Primitive-pair data for the contracted Rys+HRR entry point.
// For a pair (x, y):
//   zeta      = exponent sum
//   center    = weighted product center P or Q
//   shift     = center - first_center (PA on bra, QC on ket)
//   exp_scale = exp(-ax*ay/zeta * |X - Y|^2)
struct PrimitivePairData {
    double zeta;
    double center[3];
    double shift[3];
    double exp_scale;
};

// Primitive-pair data plus its contraction coefficient (and optional primitive
// exponents used by direct Rys derivative evaluators).
struct PrimitivePairContraction {
    PrimitivePairData pair;
    double coef = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

// Contracted primitive-pair Rys+HRR evaluator: accumulates the HGP ladder over
// all primitive pair products (supporting 1-pass range-separated Coulomb
// `full_scale / r12 + erf_scale * erf(omega * r12) / r12`), then applies HRR
// once to the contracted ladder.
void contracted_eri_pair_hrr(int la, int lb,
                             const PrimitivePairContraction* bra_pairs,
                             int n_bra_pairs,
                             int lc, int ld,
                             const PrimitivePairContraction* ket_pairs,
                             int n_ket_pairs,
                             const double AB[3], const double CD[3],
                             double* eri,
                             double full_scale = 1.0,
                             double erf_scale = 0.0,
                             double omega = 0.0);

}  // namespace gtoint::engine::rys
