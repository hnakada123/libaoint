// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated direct density-matrix Fock (`J` / `K`) contraction drivers
// over 4-centre two-electron Coulomb and range-separated Coulomb integrals
// (`BraKet::xx_xx`, `deriv_order == 0`).

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

#include <cstddef>

namespace libaoint {
struct ShellBlockNorms;
}

namespace libaoint::gpu {

/// Contracts 4-centre 2-body Coulomb-family integrals (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`) on the GPU
/// directly with an `nbf x nbf` row-major host density matrix `D` into host
/// Coulomb matrix `J` and/or Exchange matrix `K`, exploiting 8-fold permutation
/// symmetry, angular-momentum pair bucketing, and density-weighted Schwarz screening.
///
/// If `ev.oper()` is not a Coulomb-family operator (`coulomb`, `erf_coulomb`,
/// `erfc_coulomb`, `erfx_coulomb`), throws `gpu::unsupported_operation` when
/// `ws.fallback_policy() == FallbackPolicy::error`, or delegates to CPU
/// `libaoint::contract_fock` when `ws.fallback_policy() == FallbackPolicy::cpu_fallback`.
void contract_fock(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned GPU `contract_fock` over canonical bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)` (`0 <= bra_pair_begin <= bra_pair_end <= ev.num_bra_pairs()`).
void contract_fock_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

}  // namespace libaoint::gpu
