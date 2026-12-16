// SPDX-License-Identifier: Apache-2.0
//
// Direct density-matrix contraction drivers over 4-centre two-electron
// integrals (`BraKet::xx_xx`):
//   - Coulomb (`J`) and Exchange (`K`) Fock-matrix builds (`deriv_order == 0`)
//   - Two-electron nuclear energy gradient (`deriv_order == 1`)
//   - Two-electron nuclear energy Hessian (`deriv_order == 2`)
//
// Separated from `Evaluator`'s core shell-set evaluation responsibilities so
// SCF / response contraction policies remain orthogonal to integral kernels.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/workspace.h"

#include <cstddef>

namespace libaoint {

struct ShellBlockNorms;

/// Contracts 4-centre 2-body integrals (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`) directly
/// with an `nbf x nbf` row-major density matrix `D` into Coulomb matrix `J`
/// and/or Exchange matrix `K`, exploiting 8-fold permutation symmetry and
/// density-weighted Schwarz screening.
void contract_fock(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_fock` over bra shell-pair indices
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

/// Contracts 1st nuclear derivatives of 4-centre 2-body integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`) with `D` into
/// `grad_out` (`3 * natoms` elements, zero-initialized by this call).
void contract_2body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_2body_deriv1` over bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv1_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 2nd nuclear derivatives of 4-centre 2-body integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 2`) with `D` into
/// symmetric row-major `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// zero-initialized by this call).
void contract_2body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned `contract_2body_deriv2` over bra shell-pair indices
/// `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv2_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

}  // namespace libaoint
