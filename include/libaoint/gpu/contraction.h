// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated direct density-matrix contraction drivers:
//   - 4-centre two-electron Coulomb / RSH (`BraKet::xx_xx`):
//       Fock (`J`/`K`, single-density & multi-density batch `d0`),
//       nuclear gradient (`d1`, closed-shell / general & open-shell UHF),
//       nuclear Hessian (`d2`, closed-shell / general & open-shell UHF)
//   - 1-electron operators (`BraKet::x_x`, all 11 one-body operators):
//       nuclear gradient (`d1`) and nuclear Hessian (`d2`)
//   - 2-centre density-fitting metric (`BraKet::xs_xs`, Coulomb / RSH):
//       nuclear gradient (`d1`) and nuclear Hessian (`d2`)
//   - 3-centre density-fitting (`BraKet::xs_xx`, `BraKet::xx_xs`, Coulomb / RSH):
//       RI-J auxiliary projection & Coulomb assembly (`d0`),
//       nuclear gradient (`d1`), and nuclear Hessian (`d2`)

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include <cstddef>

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

/// Precomputes elementwise-maximum envelope `ShellBlockNorms` across `ndens`
/// packed `nbf x nbf` row-major host density matrices `D_batch`
/// (`[ndens, nbf, nbf]`) on `basis`, for reuse across `contract_fock_batch`
/// and multi-GPU / multi-stream `contract_fock_batch_range` calls.
ShellBlockNorms compute_batch_shell_block_norms(
    const BasisContext& basis,
    std::size_t ndens,
    const double* D_batch);

/// Contracts 4-centre 2-body Coulomb-family integrals (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`) on the GPU
/// simultaneously with `ndens` packed `nbf x nbf` row-major host density matrices
/// `D_batch` (`[ndens, nbf, nbf]`, each individually symmetric or general) into
/// optional packed host Coulomb matrices `J_batch` (`[ndens, nbf, nbf]`, may be
/// `nullptr`) and/or Exchange matrices `K_batch` (`[ndens, nbf, nbf]`, may be
/// `nullptr`), amortizing 4-centre Rys quadrature and 4-axis transformations across
/// the density batch.
///
/// Non-null `J_batch` and `K_batch` buffers are zero-initialized by this call.
/// If `dnorms_envelope != nullptr`, it must be an envelope `ShellBlockNorms`
/// bounding all `ndens` density matrices (e.g. from `compute_batch_shell_block_norms`).
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void contract_fock_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Range-partitioned GPU `contract_fock_batch` over canonical bra shell-pair
/// indices `[bra_pair_begin, bra_pair_end)`
/// (`0 <= bra_pair_begin <= bra_pair_end <= ev.num_bra_pairs()`).
void contract_fock_batch_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Contracts 1st nuclear derivatives of 4-centre 2-body Coulomb-family integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`, matching `bra_basis()`
/// and `ket_basis()` including `shell2atom()`) on the GPU directly with an
/// `nbf x nbf` row-major host density matrix `D` into host `grad_out`
/// (`3 * natoms` elements, zero-initialized by this call).
///
/// If `ev.oper()` is not a Coulomb-family operator, throws `gpu::unsupported_operation`
/// when `ws.fallback_policy() == FallbackPolicy::error`, or delegates to CPU
/// `libaoint::contract_2body_deriv1` when
/// `ws.fallback_policy() == FallbackPolicy::cpu_fallback`.
void contract_2body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned GPU `contract_2body_deriv1` over canonical bra shell-pair indices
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

/// Contracts 2nd nuclear derivatives of 4-centre 2-body Coulomb-family integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 2`, matching `bra_basis()`
/// and `ket_basis()` including `shell2atom()`) on the GPU directly with an
/// `nbf x nbf` row-major host density matrix `D` into symmetric row-major host
/// `hess_out` (`(3 * natoms) x (3 * natoms)` elements, zero-initialized by this call).
///
/// If `ev.oper()` is not a Coulomb-family operator, throws `gpu::unsupported_operation`
/// when `ws.fallback_policy() == FallbackPolicy::error`, or delegates to CPU
/// `libaoint::contract_2body_deriv2` when
/// `ws.fallback_policy() == FallbackPolicy::cpu_fallback`.
void contract_2body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Range-partitioned GPU `contract_2body_deriv2` over canonical bra shell-pair indices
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

/// Contracts 1st nuclear derivatives of 4-centre 2-body Coulomb-family integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`, matching `bra_basis()`
/// and `ket_basis()` including `shell2atom()`) on the GPU in a single pass with
/// spin-resolved `nbf x nbf` row-major host density matrices `D_alpha` and `D_beta`
/// (each symmetric or general, `D_tot = D_alpha + D_beta`) into host `grad_out`
/// (`3 * natoms` elements, zero-initialized by this call) for the open-shell
/// UHF / UKS two-electron functional:
///   `E_2e^UHF(D_a, D_b) = 0.5 * j_scale * Tr[D_tot * J(D_tot)]`
///   `                   - 0.5 * k_scale * (Tr[D_a * K(D_a)] + Tr[D_b * K(D_b)])`.
///
/// Default `(j_scale = 1.0, k_scale = 1.0)` corresponds to standard pure UHF
/// (use `k_scale = 0.0` for pure UKS and `k_scale = c_x` for hybrid UKS; in the
/// closed-shell limit `D_a = D_b = 0.5 * D`, `(1.0, 1.0)` matches closed-shell
/// RHF `contract_2body_deriv1(ev, D, ..., 1.0, 0.5)`).
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void contract_2body_deriv1_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 1.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_alpha = nullptr,
    const ShellBlockNorms* dnorms_beta = nullptr);

/// Range-partitioned GPU `contract_2body_deriv1_uhf` over canonical bra
/// shell-pair indices `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv1_uhf_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 1.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_alpha = nullptr,
    const ShellBlockNorms* dnorms_beta = nullptr);

/// Contracts 2nd nuclear derivatives of 4-centre 2-body Coulomb-family integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 2`, matching `bra_basis()`
/// and `ket_basis()` including `shell2atom()`) on the GPU in a single pass with
/// spin-resolved `nbf x nbf` row-major host density matrices `D_alpha` and `D_beta`
/// into symmetric row-major host `hess_out` (`(3 * natoms) x (3 * natoms)`
/// elements, zero-initialized by this call) for the open-shell UHF / UKS
/// two-electron functional `E_2e^UHF(D_a, D_b)`.
///
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void contract_2body_deriv2_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 1.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_alpha = nullptr,
    const ShellBlockNorms* dnorms_beta = nullptr);

/// Range-partitioned GPU `contract_2body_deriv2_uhf` over canonical bra
/// shell-pair indices `[bra_pair_begin, bra_pair_end)`.
void contract_2body_deriv2_uhf_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 1.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_alpha = nullptr,
    const ShellBlockNorms* dnorms_beta = nullptr);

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

/// Contracts 1st nuclear derivatives of 2-centre DF integrals (`ev.braket() == BraKet::xs_xs`,
/// `ev.deriv_order() == 1`, matching `bra_basis()` and `ket_basis()` including `shell2atom()`)
/// on the GPU directly with an `naux x naux` row-major host matrix `D_aux` into
/// host `grad_out` (`3 * natoms` elements, zero-initialized by this call):
///   `grad_out[3*A + ax] = sum_{P, Q} D_aux[P, Q] * d (P | Q) / d R_{A,ax}`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l <= 6`);
/// for non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void contract_2c_deriv1(
    const Evaluator& ev,
    const double* D_aux,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 2nd nuclear derivatives of 2-centre DF integrals (`ev.braket() == BraKet::xs_xs`,
/// `ev.deriv_order() == 2`, matching `bra_basis()` and `ket_basis()` including `shell2atom()`)
/// on the GPU directly with an `naux x naux` row-major host matrix `D_aux` into
/// symmetric row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// zero-initialized by this call).
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l <= 5`);
/// for non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void contract_2c_deriv2(
    const Evaluator& ev,
    const double* D_aux,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Projects an `nbf x nbf` row-major orbital density matrix `D` onto the
/// auxiliary fitting basis using 3-centre DF integrals (`ev.deriv_order() == 0`,
/// `ev.braket() == BraKet::xs_xx` for `(P | mu nu)` or `BraKet::xx_xs` for
/// `(mu nu | P)`), writing host `v_aux_out` (`naux` elements, zero-initialized
/// by this call):
///   `v_aux_out[P] = sum_{mu, nu} (P | mu nu) * D[mu, nu]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_to_aux(
    const Evaluator& ev,
    const double* D,
    double* v_aux_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Assembles the symmetric `nbf x nbf` row-major orbital Coulomb matrix `J_out`
/// (zero-initialized by this call) from a length-`naux` auxiliary fitting
/// coefficient vector `c_aux` using 3-centre DF integrals (`ev.deriv_order() == 0`,
/// `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`):
///   `J_out[mu * nbf + nu] = sum_{P} c_aux[P] * (P | mu nu)`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_from_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Contracts 1st nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`)
/// on the GPU directly with auxiliary vector `c_aux` (`naux` elements) and
/// `nbf x nbf` row-major orbital density matrix `D` into host `grad_out`
/// (`3 * natoms` elements, `natoms = max(obs_basis.natoms(), aux_basis.natoms())`,
/// zero-initialized by this call):
///   `grad_out[3*A + ax] = sum_{P, mu, nu} c_aux[P] * D[mu, nu] * d (P | mu nu) / d R_{A,ax}`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_deriv1(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 2nd nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 2`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`)
/// on the GPU directly with auxiliary vector `c_aux` (`naux` elements) and
/// `nbf x nbf` row-major orbital density matrix `D` into symmetric row-major
/// host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// `natoms = max(obs_basis.natoms(), aux_basis.natoms())`, zero-initialized by
/// this call).
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 5`,
/// `l_obs <= 4`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_deriv2(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

}  // namespace libaoint::gpu
