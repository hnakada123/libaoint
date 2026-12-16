// SPDX-License-Identifier: Apache-2.0

#pragma once

// Exact diagonal self-quartet Cauchy-Schwarz upper-bound kernels (undifferentiated,
// 1st-derivative, and same-shell / cross-shell 2nd-derivative) in the target
// `ShellAxisMode` basis. Encapsulates `FusedTransformTables` and
// `DerivativeShiftSource` internals inside `libaoint::engine`.

#include "engine_types.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace libaoint::engine {

struct SparseShiftTerm {
    int kind = 0;  // d1: 0=l+1, 1=l-1;  d2: 0=l+2, 1=l, 2=l-2
    int idx = 0;   // Cartesian component index in shifted shell
    double weight = 0.0;
};

using ShellDerivBasis = std::array<std::vector<std::vector<SparseShiftTerm>>, 3>;
using ShellDeriv2Basis = std::array<std::vector<std::vector<SparseShiftTerm>>, 6>;

struct SinglePairDerivWork {
    md_eri::Shell up;
    md_eri::Shell dn;
    std::vector<double> m_uu;
    std::vector<double> m_ud;
    std::vector<double> m_dd;
};

struct SameShellDeriv2PairWork {
    md_eri::Shell up1_fallback;
    md_eri::Shell dn1_fallback;
    std::array<md_eri::Shell, 3> sh_fallback;
    std::array<std::array<std::vector<double>, 3>, 3> mat;
};

struct CrossShellDeriv2PairWork {
    std::array<md_eri::Shell, 2> sha;
    std::array<md_eri::Shell, 2> shb;
    std::array<std::array<std::vector<double>, 4>, 4> q;
    struct ProdTerm {
        int pk = 0;
        std::size_t off = 0;
        double weight = 0.0;
    };
    std::vector<ProdTerm> prod;
};

// Cached immutable sparse mappings from target basis functions `mu in [0, dim_out)`
// of a shell `(l, mode)` to uniform-Cartesian components of its order-1 (`l+1`, `l-1`)
// or order-2 (`l+2`, `l`, `l-2`) derivative-shifted shells.
const ShellDerivBasis& shell_deriv_basis(int l, ShellAxisMode mode);
const ShellDeriv2Basis& shell_deriv2_basis(int l, ShellAxisMode mode);

// Compute `max_{mu in a, nu in b} |(mu nu | mu nu)|` in `(mode_a, mode_b)`.
double compute_self_quartet_max_diag(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    ShellAxisMode mode_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    std::vector<double>& work_buf);

// Compute exact `max_{mu in a, nu in b} |(d_u mu  nu | d_u mu  nu)|` for all 3
// axes `u in {0, 1, 2}` from at most 3 axis-independent shifted self-quartets.
std::array<double, 3> compute_exact_single_deriv_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDerivBasis& basis_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    SinglePairDerivWork& work);

// Compute exact `max_{mu in a, nu in b} |(d_u d_v mu  nu | d_u d_v mu  nu)|` for
// all 6 upper-triangle axis pairs `0 <= u <= v < 3`.
std::array<double, 6> compute_exact_same_shell_deriv2_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDeriv2Basis& basis2_a,
    const md_eri::Shell& sh_b,
    ShellAxisMode mode_b,
    SameShellDeriv2PairWork& work);

// Compute exact `max_{mu in a, nu in b} |(d_{A_u} mu  d_{B_v} nu | d_{A_u} mu  d_{B_v} nu)|`
// for all 9 axis pairs `(u, v) in {0, 1, 2}^2`.
std::array<double, 9> compute_exact_cross_deriv2_pair_bounds(
    const QuartetConfig& base_cfg,
    const md_eri::Shell& sh_a,
    const ShellDerivBasis& basis1_a,
    const md_eri::Shell& sh_b,
    const ShellDerivBasis& basis1_b,
    CrossShellDeriv2PairWork& work);

}  // namespace libaoint::engine
