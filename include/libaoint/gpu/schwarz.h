// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated diagonal Cauchy-Schwarz self-integral bound builders
// (`compute_pair_schwarz_norms`, `compute_aux_schwarz_norms`).

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

namespace libaoint::gpu {

/// Evaluates `N * (N + 1) / 2` (`N = ev.bra_basis().nshells()`) canonical
/// triangular (`i * (i + 1) / 2 + j`, `0 <= j <= i < N`) unprescaled diagonal
/// Cauchy-Schwarz shell-pair self-bounds
/// `upper_sqrt(max_{mu in i, nu in j} |(mu nu | mu nu)|)` on the GPU for any
/// definite-sign 4-centre two-body operator (`coulomb`, `erf_coulomb`,
/// `erfc_coulomb`, same-sign `erfx_coulomb`, `delta`, `stg`, `stg_x_coulomb` /
/// `yukawa`, same-sign `cgtg`, same-sign `cgtg_x_coulomb`; `BraKet::xx_xx`,
/// matching `bra_basis()` and `ket_basis()`, `l <= 6`), writing host
/// `pair_norms_out` matching `SchwarzBounds::schwarz_norm(i, j)`.
/// Throws `std::invalid_argument` if the operator/parameters do not define a
/// definite-sign Cauchy-Schwarz kernel.
void compute_pair_schwarz_norms(
    const Evaluator& ev,
    double* pair_norms_out,
    Workspace& ws);

/// Evaluates `naux_shells` (`aux_basis = (ev.braket() == BraKet::xx_xs) ? ev.ket_basis() : ev.bra_basis()`)
/// unprescaled diagonal 2-centre auxiliary Cauchy-Schwarz shell self-bounds
/// `upper_sqrt(max_{P_a in P} |(P_a | P_a)|)` on the GPU for any definite-sign
/// two-body operator (`ev.braket()` in `{BraKet::xs_xs, BraKet::xs_xx, BraKet::xx_xs}`,
/// `l <= 7`), writing host `aux_norms_out` matching
/// `SchwarzBounds::aux_schwarz_norm(P)`.
/// Throws `std::invalid_argument` if the operator/parameters do not define a
/// definite-sign Cauchy-Schwarz kernel.
void compute_aux_schwarz_norms(
    const Evaluator& ev,
    double* aux_norms_out,
    Workspace& ws);


}  // namespace libaoint::gpu
