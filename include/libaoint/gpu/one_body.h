// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated 1-electron (`BraKet::x_x`, all 11 one-body `libaoint::Operator`s)
// nuclear derivative contractions (`d1` gradient, `d2` Hessian) and CPHF/CPKS
// 1st-derivative AO matrix builders.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

#include <cstddef>

namespace libaoint::gpu {


/// Contracts 1st nuclear derivatives of a 1-electron operator (`ev.braket() == BraKet::x_x`,
/// `ev.deriv_order() == 1`, matching `bra_basis()` and `ket_basis()` including `shell2atom()`)
/// on the GPU directly with a host density / weight matrix `D` of shape
/// `[ncomp, nbf, nbf]` (`ncomp = 1` for `overlap`, `kinetic`, `nuclear`-family;
/// `4` for `emultipole1` and `opVop`; `10` for `emultipole2`; `20` for `emultipole3`;
/// `25` for `sphemultipole`) into host `grad_out` (`3 * natoms` elements,
/// zero-initialized by this call):
///   `grad_out[3*A + ax] = sum_{m, mu, nu} D[m, mu, nu] * d O_{m,mu,nu} / d R_{A,ax}`.
///
/// For charge-dependent operators (`nuclear`, `erf_nuclear`, `erfc_nuclear`,
/// `erfx_nuclear`, `opVop`), moving atom `A` displaces both the shells on `A`
/// (`basis.shell_atom(s) == A`) and any point / Gaussian charges belonging to `A`:
///   - If `charge_atoms != nullptr`, `charge_atoms[c]` (`0 <= c < ncharges`) maps
///     charge `c` to atom `0 <= charge_atoms[c] < natoms`, or `< 0` for external
///     (e.g. QM/MM) charges omitted from `grad_out`.
///   - If `charge_atoms == nullptr`, requires `ncharges == 0` or `ncharges == natoms`
///     (mapping charge `c` to atom `c`, matching `make_point_charges(atoms)`).
void contract_1body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    const int* charge_atoms = nullptr);

/// Contracts 2nd nuclear derivatives of a 1-electron operator (`ev.braket() == BraKet::x_x`,
/// `ev.deriv_order() == 2`, matching `bra_basis()` and `ket_basis()` including `shell2atom()`)
/// on the GPU directly with `[ncomp, nbf, nbf]` host matrix `D` into symmetric
/// row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// zero-initialized by this call):
///   `hess_out[(3*A+ax)*(3*natoms) + (3*B+bx)] = sum_{m,mu,nu} D[m,mu,nu] * d^2 O_{m,mu,nu} / (d R_{A,ax} d R_{B,bx})`.
void contract_1body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    const int* charge_atoms = nullptr);

// ---------------------------------------------------------------------------
// 1st nuclear derivative skeleton AO matrices (CPHF / CPKS & vibrational Hessian)
// ---------------------------------------------------------------------------

/// Evaluates all 1st nuclear derivative AO matrices of a 1-electron operator
/// (`ev.braket() == BraKet::x_x`, `ev.deriv_order() == 1`, matching bra and ket
/// basis, `natoms = ev.bra_basis().natoms()`, `nbf = ev.bra_basis().nbf()`,
/// `ncomp` in `{1, 4, 10, 20, 25}`) directly on the GPU into
/// zero-initialized row-major host `deriv_matrices_out` of shape
/// `[3 * natoms, ncomp, nbf, nbf]`:
///   `deriv_matrices_out[((x * ncomp + m) * nbf + mu) * nbf + nu] = d <mu | o_{1,m} | nu> / d R_x`,
/// including both orbital-centre (Pulay) and nuclear-charge (Hellmann--Feynman)
/// contributions across all 11 one-body operators (`l <= 5`, `opVop` `l <= 4`).
///
/// For charge-dependent operators (`nuclear`-family and `opVop`):
///   - If `charge_atoms != nullptr`, charge `c` (`0 <= c < ncharges`) maps to
///     nuclear atom `charge_atoms[c]` (`0 <= charge_atoms[c] < natoms`, or `< 0`
///     for external QM/MM charges whose nuclear-charge derivative is omitted).
///   - If `charge_atoms == nullptr`: requires `ncharges == 0` or
///     `ncharges == natoms` (identity mapping `charge_atoms[c] = c`).
void compute_1body_deriv1_matrices(
    const Evaluator& ev,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms = nullptr);

/// Nuclear-coordinate-slice partitioned `compute_1body_deriv1_matrices` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `deriv_matrices_out` of shape
/// `[coord_end - coord_begin, ncomp, nbf, nbf]`:
///   `deriv_matrices_out[(((x - coord_begin) * ncomp + m) * nbf + mu) * nbf + nu] = d <mu | o_{1,m} | nu> / d R_x`.
void compute_1body_deriv1_matrices_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms = nullptr);

/// Evaluates 4-centre 2-electron 1st nuclear derivative skeleton Coulomb and/or

}  // namespace libaoint::gpu
