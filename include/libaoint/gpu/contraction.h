// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated direct density-matrix & MO contraction drivers across all 22
// `libaoint::Operator`s (11 one-body + 11 two-body operators):
//   - 4-centre two-electron (`BraKet::xx_xx`, all 11 two-body operators):
//       Fock (`J`/`K`, single-density & multi-density batch `d0`),
//       1st-derivative skeleton Fock (`d1`, single-density & multi-density batch),
//       nuclear gradient (`d1`, closed-shell / general & open-shell UHF),
//       nuclear Hessian (`d2`, closed-shell / general & open-shell UHF),
//       2-index / 4-index AO->MO transformations (`d0`)
//   - 1-electron operators (`BraKet::x_x`, all 11 one-body operators):
//       nuclear gradient (`d1`), nuclear Hessian (`d2`), 1st-derivative matrices
//   - 2-centre density-fitting metric (`BraKet::xs_xs`, all 11 two-body operators):
//       nuclear gradient (`d1`), nuclear Hessian (`d2`), skeleton 1st-derivative
//   - 3-centre density-fitting (`BraKet::xs_xx`, `BraKet::xx_xs`, all 11 two-body):
//       RI-J auxiliary projection & Coulomb assembly (`d0`, single & multi-density
//       batch), MO half/full transformation (`d0`, `d1`), RI-K exchange (`d0`, `d1`),
//       nuclear gradient (`d1`), and nuclear Hessian (`d2`)

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include <cstddef>

namespace libaoint::gpu {

/// Contracts 4-centre 2-body integrals (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`, matching `bra_basis()` and `ket_basis()`) on the GPU
/// directly with an `nbf x nbf` row-major host density matrix `D` into host
/// Coulomb matrix `J` and/or Exchange matrix `K`, exploiting 8-fold permutation
/// symmetry, angular-momentum pair bucketing, and density-weighted Schwarz
/// screening across all 11 two-body operators (`coulomb`, `erf_coulomb`,
/// `erfc_coulomb`, `erfx_coulomb`, `delta`, `cgtg`, `cgtg_x_coulomb`,
/// `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`).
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

/// Projects `ndens` packed `nbf x nbf` row-major orbital density matrices
/// `D_batch` (`[ndens, nbf, nbf]`, each individually symmetric or general)
/// simultaneously onto the auxiliary fitting basis using 3-centre DF integrals
/// (`ev.deriv_order() == 0`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`),
/// writing host `v_aux_batch_out` (`[ndens, naux]`, zero-initialized by this call):
///   `v_aux_batch_out[d * naux + P] = sum_{mu, nu} (P | mu nu) * D_batch[d * nbf^2 + mu * nbf + nu]`.
///
/// If `dnorms_envelope != nullptr`, it must be an envelope `ShellBlockNorms` on
/// the orbital basis bounding all `ndens` density matrices (e.g. from
/// `compute_batch_shell_block_norms`).
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_to_aux_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* v_aux_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Assembles `nvecs` packed symmetric `nbf x nbf` row-major orbital Coulomb
/// matrices `J_batch_out` (`[nvecs, nbf, nbf]`, zero-initialized by this call)
/// simultaneously from `nvecs` packed length-`naux` auxiliary fitting vectors
/// `c_aux_batch` (`[nvecs, naux]`) using 3-centre DF integrals
/// (`ev.deriv_order() == 0`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`):
///   `J_batch_out[v * nbf^2 + mu * nbf + nu] = sum_{P} c_aux_batch[v * naux + P] * (P | mu nu)`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_from_aux_batch(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch,
    double* J_batch_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Half-transforms 3-centre DF integrals (`ev.deriv_order() == 0`,
/// `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`) directly on the GPU with
/// an `nbf x nmo` row-major orbital coefficient matrix `C_mo` (`C_mo[nu * nmo + m]`)
/// into row-major host `B_out` of shape `[naux, nbf, nmo]` (zero-initialized by
/// this call), for RI-K exchange, RI-MP2 / RI-RPA / GW, and RI-TDDFT:
///   `B_out[(P * nbf + mu) * nmo + m] = sum_{nu = 0..nbf-1} (P | mu nu) * C_mo[nu * nmo + m]`.
///
/// Exploits `<P | mu nu> == <P | nu mu>` over canonical orbital shell pairs
/// `(i >= j)`. Natively accelerated on the GPU for Coulomb-family operators
/// (`l_aux <= 7`, `l_obs <= 6`); for non-Coulomb-family two-body operators,
/// obeys `ws.fallback_policy()`.
void contract_3c_half_transform(
    const Evaluator& ev,
    const double* C_mo,
    std::size_t nmo,
    double* B_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Auxiliary-shell-slice partitioned `contract_3c_half_transform` over
/// `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= aux_basis.nshells()`),
/// writing row-major host `B_out` of shape `[naux_sub, nbf, nmo]`
/// (`naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end)`,
/// zero-initialized by this call) so large systems can stream or distribute
/// auxiliary shell slices across GPUs in bounded memory.
void contract_3c_half_transform_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Transforms both orbital indices of 3-centre DF integrals (`ev.deriv_order() == 0`,
/// `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`) directly on the GPU in a
/// single fused pass without materializing `[naux, nbf, nmo]` AO-MO intermediates,
/// contracting `nbf x nmo_bra` row-major `C_bra_mo` (`C_bra_mo[mu * nmo_bra + p]`)
/// and `nbf x nmo_ket` row-major `C_ket_mo` (`C_ket_mo[nu * nmo_ket + q]`, which
/// may alias `C_bra_mo` when `nmo_bra == nmo_ket`) into zero-initialized row-major
/// host `B_mo_out` of shape `[naux, nmo_bra, nmo_ket]`:
///   `B_mo_out[(P * nmo_bra + p) * nmo_ket + q] = sum_{mu, nu = 0..nbf-1} (P | mu nu) * C_bra_mo[mu, p] * C_ket_mo[nu, q]`.
///
/// Exploits `<P | mu nu> == <P | nu mu>` over canonical orbital shell pairs
/// `(i >= j)`. Natively accelerated on the GPU for Coulomb-family operators
/// (`l_aux <= 7`, `l_obs <= 6`); for non-Coulomb-family two-body operators,
/// obeys `ws.fallback_policy()`.
void contract_3c_mo_transform(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Auxiliary-shell-slice partitioned `contract_3c_mo_transform` over
/// `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= aux_basis.nshells()`),
/// writing zero-initialized row-major host `B_mo_out` of shape
/// `[naux_sub, nmo_bra, nmo_ket]`
/// (`naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end)`).
void contract_3c_mo_transform_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Assembles the `nbf x nbf` row-major RI-K orbital exchange matrix `K_out`
/// (zero-initialized by this call) directly on the GPU in bounded VRAM without
/// materializing `[naux, nbf, nmo]` on the host, given 3-centre DF integrals
/// (`ev.deriv_order() == 0`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`),
/// an `naux x naux` row-major auxiliary metric coupling matrix `metric_inv_aux`
/// (typically `(V^{-1})_{P,Q}`), and an `nbf x nmo` row-major orbital coefficient
/// matrix `C_mo` (`C_mo[sigma * nmo + m]`):
///   `K_out[mu * nbf + nu] = sum_{P, Q = 0..naux-1} sum_{m = 0..nmo-1} B_{P,mu,m} * metric_inv_aux[P * naux + Q] * B_{Q,nu,m}`,
/// where `B_{P,mu,m} = sum_{sigma = 0..nbf-1} (P | mu sigma) * C_mo[sigma * nmo + m]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); for non-Coulomb-family two-body operators, obeys
/// `ws.fallback_policy()`.
void contract_3c_ri_exchange(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Multi-set (e.g. open-shell UHF `(alpha, beta)` with arbitrary unequal
/// `nmo_per_set[s]`, including `nmo_per_set[s] == 0`) fused GPU RI-K exchange
/// matrix assembly writing zero-initialized row-major host `K_batch_out` of
/// shape `[nsets, nbf, nbf]`:
///   `K_batch_out[s * nbf^2 + mu * nbf + nu] = sum_{P, Q = 0..naux-1} sum_{m = 0..nmo_per_set[s]-1} B^{(s)}_{P,mu,m} * metric_inv_aux[P * naux + Q] * B^{(s)}_{Q,nu,m}`.
///
/// Horizontally fuses all active MO sets so 3-centre DF integrals and auxiliary
/// metric multiplications are evaluated in a single shared GPU pass across sets.
void contract_3c_ri_exchange_batch(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    Workspace& ws,
    double cutoff = -1.0);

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
/// Exchange AO matrices (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`,
/// matching bra and ket basis, `natoms = ev.bra_basis().natoms()`,
/// `nbf = ev.bra_basis().nbf()`) directly on the GPU with an `nbf x nbf`
/// row-major host density matrix `D` (symmetric or general) into
/// zero-initialized row-major host `J_deriv_out` and/or `K_deriv_out`, each of
/// shape `[3 * natoms, nbf, nbf]`:
///   `J_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D[kap * nbf + lam]`,
///   `K_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{kap, lam} (d(mu kap | nu lam)/dR_x) * D[kap * nbf + lam]`.
///
/// Either `J_deriv_out` or `K_deriv_out` may be `nullptr` (requiring at least
/// one non-null when `3 * natoms > 0 && nbf > 0`).
/// Natively accelerated on the GPU for Coulomb-family operators (`l <= 5`);
/// non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_fock_deriv1(
    const Evaluator& ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Nuclear-coordinate-slice partitioned `contract_fock_deriv1` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `J_deriv_out` and/or `K_deriv_out`
/// of shape `[coord_end - coord_begin, nbf, nbf]`.
void contract_fock_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Multi-density batched 4-centre 1st nuclear derivative skeleton Fock builder
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`, matching
/// `bra_basis()` and `ket_basis()`, `nbf = ev.bra_basis().nbf()`,
/// `natoms = max(0, ev.bra_basis().natoms())`) across all 11 two-body operators
/// (`l <= 5`). Evaluates 1st-derivative quartet integrals once per unique
/// quartet and contracts simultaneously against `ndens` packed `[nbf, nbf]`
/// row-major density matrices `D_batch` (`[ndens, nbf, nbf]`, each individually
/// symmetric or non-symmetric, e.g. UHF `(D_alpha, D_beta)` or CPHF/TDDFT trial
/// batches), writing zero-initialized row-major host `J_deriv_batch_out` and/or
/// `K_deriv_batch_out` of shape `[ndens, 3 * natoms, nbf, nbf]` (at least one
/// non-null when `ndens * natoms * nbf > 0`):
///   `J_deriv_batch_out[((d * (3*natoms) + x) * nbf + mu) * nbf + nu] =`
///   `    sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D_batch[d, kap, lam]`,
///   `K_deriv_batch_out[((d * (3*natoms) + x) * nbf + mu) * nbf + kap] =`
///   `    sum_{nu, lam}  (d(mu nu | kap lam)/dR_x) * D_batch[d, nu, lam]`.
void contract_fock_deriv1_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Nuclear-coordinate-slice partitioned `contract_fock_deriv1_batch` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `J_deriv_batch_out` and/or
/// `K_deriv_batch_out` of shape `[ndens, coord_end - coord_begin, nbf, nbf]`.
void contract_fock_deriv1_batch_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Directional 1st nuclear derivative 4-centre 2-electron Fock contraction
/// (vector-Jacobian product / VJP, `ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 1`, matching `bra_basis()` and `ket_basis()` including
/// `shell2atom()`, `nbf = ev.bra_basis().nbf()`,
/// `natoms = max(0, ev.bra_basis().natoms())`) across all 11 two-body operators
/// (`l <= 5`). Contracts 1st-derivative quartet integrals directly in bounded
/// `O(nbf^2)` memory with an `nbf x nbf` row-major host density matrix `D`
/// (symmetric or general) and a length-`3 * natoms` host nuclear-coordinate
/// perturbation / cotangent vector `v_coords`, without materializing
/// `[3 * natoms, nbf, nbf]` intermediate tensors, writing zero-initialized
/// row-major host `J_vjp_out` and/or `K_vjp_out` (`[nbf, nbf]`, at least one
/// non-null when `nbf > 0`):
///   `J_vjp_out[mu * nbf + nu] = sum_{x = 0..3*natoms-1} v_coords[x] *`
///   `    sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D[kap * nbf + lam]`,
///   `K_vjp_out[mu * nbf + nu] = sum_{x = 0..3*natoms-1} v_coords[x] *`
///   `    sum_{kap, lam} (d(mu kap | nu lam)/dR_x) * D[kap * nbf + lam]`.
void contract_fock_deriv1_vjp(
    const Evaluator& ev,
    const double* D,
    const double* v_coords,
    double* J_vjp_out,
    double* K_vjp_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Multi-density batched directional 1st nuclear derivative 4-centre Fock
/// contraction (VJP, `ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 1`,
/// matching `bra_basis()` and `ket_basis()`, across all 11 two-body operators,
/// `l <= 5`). Evaluates 1st-derivative quartet integrals once per surviving
/// quartet and contracts simultaneously against `ndens` packed `[nbf, nbf]`
/// row-major host density matrices `D_batch` (`[ndens, nbf, nbf]`) and `ndens`
/// packed `[3 * natoms]` host nuclear-coordinate vectors `v_coords_batch`
/// (`[ndens, 3 * natoms]`), writing zero-initialized row-major host
/// `J_vjp_batch_out` and/or `K_vjp_batch_out` of shape `[ndens, nbf, nbf]`
/// (at least one non-null when `ndens * nbf > 0`):
///   `J_vjp_batch_out[(d * nbf + mu) * nbf + nu] = sum_{x = 0..3*natoms-1}`
///   `    v_coords_batch[d * (3*natoms) + x] * sum_{kap, lam} (d(mu nu | kap lam)/dR_x) * D_batch[d, kap, lam]`,
///   `K_vjp_batch_out[(d * nbf + mu) * nbf + nu] = sum_{x = 0..3*natoms-1}`
///   `    v_coords_batch[d * (3*natoms) + x] * sum_{kap, lam} (d(mu kap | nu lam)/dR_x) * D_batch[d, kap, lam]`.
void contract_fock_deriv1_vjp_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    const double* v_coords_batch,
    double* J_vjp_batch_out,
    double* K_vjp_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

// ---------------------------------------------------------------------------
// 2-centre & 3-centre DF 1st nuclear derivative skeleton contractions
// (RI-CPHF / RI-CPKS & analytical RI-Hessian)
// ---------------------------------------------------------------------------

/// Contracts 1st nuclear derivatives of 2-centre DF integrals
/// (`ev.braket() == BraKet::xs_xs`, `ev.deriv_order() == 1`, matching bra and ket
/// auxiliary basis, `naux = ev.bra_basis().nbf()`,
/// `natoms = max(0, ev.bra_basis().natoms())`) directly on the GPU with a
/// length-`naux` auxiliary fitting vector `c_aux` into zero-initialized
/// row-major host `w_aux_deriv_out` of shape `[3 * natoms, naux]`:
///   `w_aux_deriv_out[x * naux + P] = sum_{Q = 0..naux-1} (d(P | Q)/dR_x) * c_aux[Q]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`);
/// non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_2c_deriv1_to_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Nuclear-coordinate-slice partitioned `contract_2c_deriv1_to_aux` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `w_aux_deriv_out` of shape
/// `[coord_end - coord_begin, naux]`.
void contract_2c_deriv1_to_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Projects an `nbf x nbf` row-major orbital density matrix `D` (symmetric or
/// general) onto the auxiliary fitting basis using 1st nuclear derivatives of
/// 3-centre DF integrals (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx`
/// or `BraKet::xx_xs`, `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`)
/// directly on the GPU without materializing 4D intermediate tensors, writing
/// zero-initialized row-major host `v_aux_deriv_out` of shape `[3 * natoms, naux]`:
///   `v_aux_deriv_out[x * naux + P] = sum_{mu, nu = 0..nbf-1} (d(P | mu nu)/dR_x) * D[mu * nbf + nu]`.
///
/// Optional `dnorms` (may be `nullptr`) must match the orbital basis.
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_deriv1_to_aux(
    const Evaluator& ev,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Nuclear-coordinate-slice partitioned `contract_3c_deriv1_to_aux` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `v_aux_deriv_out` of shape
/// `[coord_end - coord_begin, naux]`.
void contract_3c_deriv1_to_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Assembles symmetric `nbf x nbf` 3-centre 1st nuclear derivative orbital
/// matrices directly on the GPU from a length-`naux` auxiliary fitting vector
/// `c_aux` using 1st nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`,
/// `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`), writing
/// zero-initialized row-major host `J_3c_deriv_out` of shape
/// `[3 * natoms, nbf, nbf]`:
///   `J_3c_deriv_out[(x * nbf + mu) * nbf + nu] = sum_{P = 0..naux-1} c_aux[P] * (d(P | mu nu)/dR_x)`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_deriv1_from_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Nuclear-coordinate-slice partitioned `contract_3c_deriv1_from_aux` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `J_3c_deriv_out` of shape
/// `[coord_end - coord_begin, nbf, nbf]`.
void contract_3c_deriv1_from_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// 3-centre DF MO-space 1st / 2nd nuclear derivative contractions &
// 1st nuclear derivative 2-index MO transformations
// (RI-K / RI-MP2 / double-hybrid DFT / RI-TDDFT / RI-CPHF & RI-Hessian)
// ---------------------------------------------------------------------------

/// Contracts 1st nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`,
/// `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`) directly on
/// the GPU in bounded VRAM without materializing 4D AO derivative tensors,
/// given `nbf x nmo_bra` row-major `C_bra_mo` (`C_bra_mo[mu * nmo_bra + p]`),
/// `nbf x nmo_ket` row-major `C_ket_mo` (`C_ket_mo[nu * nmo_ket + q]`, which may
/// alias `C_bra_mo` when `nmo_bra == nmo_ket`), and row-major 3-centre MO-space
/// two-particle density tensor `Gamma_mo` of shape `[naux, nmo_bra, nmo_ket]`,
/// writing zero-initialized host `grad_out` (`3 * natoms` elements):
///   `grad_out[x] = sum_{P, mu, nu} (sum_{p, q} C_bra_mo[mu, p] * Gamma_mo[P, p, q] * C_ket_mo[nu, q]) * (d(P | mu nu)/dR_x)`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_mo_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Auxiliary-shell-slice partitioned `contract_3c_mo_deriv1` over
/// `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= aux_basis.nshells()`),
/// contracting `Gamma_mo` of shape `[naux_sub, nmo_bra, nmo_ket]`
/// (`naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end)`) into
/// zero-initialized host `grad_out` (`3 * natoms` elements).
void contract_3c_mo_deriv1_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Contracts 2nd nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 2`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`,
/// `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`) directly on
/// the GPU in bounded VRAM without materializing 4D AO derivative tensors,
/// given `nbf x nmo_bra` row-major `C_bra_mo`, `nbf x nmo_ket` row-major
/// `C_ket_mo` (may alias `C_bra_mo`), and row-major `Gamma_mo` of shape
/// `[naux, nmo_bra, nmo_ket]`, writing zero-initialized symmetric row-major
/// host `hess_out` (`(3 * natoms) x (3 * natoms)` elements):
///   `hess_out[x * (3*natoms) + y] = sum_{P, mu, nu} (sum_{p, q} C_bra_mo[mu, p] * Gamma_mo[P, p, q] * C_ket_mo[nu, q]) * (d^2(P | mu nu)/(dR_x dR_y))`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 5`,
/// `l_obs <= 4`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_mo_deriv2(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Auxiliary-shell-slice partitioned `contract_3c_mo_deriv2` over
/// `[aux_sh_begin, aux_sh_end)` (`0 <= aux_sh_begin <= aux_sh_end <= aux_basis.nshells()`),
/// contracting `Gamma_mo` of shape `[naux_sub, nmo_bra, nmo_ket]` into
/// zero-initialized symmetric row-major host `hess_out`
/// (`(3 * natoms) x (3 * natoms)` elements).
void contract_3c_mo_deriv2_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Transforms both orbital indices of 1st nuclear derivatives of 3-centre DF
/// integrals (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx` or
/// `BraKet::xx_xs`, `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`)
/// directly on the GPU in a single fused pass without materializing
/// `[3 * natoms, naux, nbf, nmo]` AO-MO intermediates, contracting
/// `nbf x nmo_bra` row-major `C_bra_mo` and `nbf x nmo_ket` row-major
/// `C_ket_mo` (may alias `C_bra_mo` when `nmo_bra == nmo_ket`) into
/// zero-initialized row-major host `B_mo_deriv_out` of shape
/// `[3 * natoms, naux, nmo_bra, nmo_ket]`:
///   `B_mo_deriv_out[((x * naux + P) * nmo_bra + p) * nmo_ket + q] = sum_{mu, nu} (d(P | mu nu)/dR_x) * C_bra_mo[mu, p] * C_ket_mo[nu, q]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_mo_transform_deriv1(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Nuclear-coordinate-slice partitioned `contract_3c_mo_transform_deriv1` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `B_mo_deriv_out` of shape
/// `[coord_end - coord_begin, naux, nmo_bra, nmo_ket]`.
void contract_3c_mo_transform_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// Direct bounded-VRAM RI-K response exchange (`d0`) & 1st nuclear derivative
// half-transformation / skeleton RI-K exchange matrices (`d1`)
// (RI-CPHF / RI-CPKS / RI-TDDFT & analytical RI-Hessian)
// ---------------------------------------------------------------------------

/// Assembles a general (potentially non-symmetric) `nbf x nbf` row-major
/// bilinear RI-K exchange matrix `K_out` (zero-initialized by this call)
/// directly on the GPU in bounded VRAM without materializing `[naux, nbf, nmo]`
/// on the host, given 3-centre DF integrals (`ev.deriv_order() == 0`,
/// `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`), an `naux x naux`
/// row-major auxiliary metric coupling matrix `metric_inv_aux` (symmetric or
/// general), and `nbf x nmo` row-major orbital factor matrices `C_left_mo` and
/// `C_right_mo` (`C_right_mo` may alias `C_left_mo`):
///   `K_out[mu * nbf + nu] = sum_{P, Q = 0..naux-1} sum_{m = 0..nmo-1} B_left[P, mu, m] * metric_inv_aux[P * naux + Q] * B_right[Q, nu, m]`,
/// where `B_left[P, mu, m] = sum_{sigma} (P | mu sigma) * C_left_mo[sigma * nmo + m]`
/// and `B_right[Q, nu, m] = sum_{lambda} (Q | nu lambda) * C_right_mo[lambda * nmo + m]`,
/// corresponding to the RI-K action on the factorized transition / response
/// density `D = C_left_mo * C_right_mo^T`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_ri_exchange_asymmetric(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_mo,
    std::size_t nmo,
    double* K_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Batched bilinear asymmetric / transition-density RI-K exchange matrix
/// assembly (`ev.deriv_order() == 0`, `ev.braket() == BraKet::xs_xx` or
/// `BraKet::xx_xs`), evaluating `nvecs` general `nbf x nbf` row-major exchange
/// matrices `K_batch_out` of shape `[nvecs, nbf, nbf]` (zero-initialized by this
/// call) for `nvecs` packed right-hand orbital factor matrices `C_right_batch`
/// of shape `[nvecs, nbf, nmo]` sharing a common `nbf x nmo` left-hand factor
/// `C_left_mo` (e.g. `C_occ` in iterative RI-CPHF / RI-CPKS / RI-TDDFT):
///   `K_batch_out[(b * nbf + mu) * nbf + nu] = sum_{P, Q = 0..naux-1} sum_{m = 0..nmo-1} B_left[P, mu, m] * metric_inv_aux[P * naux + Q] * B_right_b[Q, nu, m]`.
///
/// Precomputes metric-dressed `B_tilde_left = metric_inv_aux^T * B_left` once per
/// bounded MO/auxiliary window and reuses it across all `nvecs` response vectors.
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 7`,
/// `l_obs <= 6`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_ri_exchange_asymmetric_batch(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch,
    double* K_batch_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Half-transforms 1st nuclear derivatives of 3-centre DF integrals
/// (`ev.deriv_order() == 1`, `ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`,
/// `natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`) directly on
/// the GPU in a single pass with an `nbf x nmo` row-major orbital coefficient
/// matrix `C_mo` (`C_mo[sigma * nmo + m]`), writing zero-initialized row-major
/// host `B_half_deriv_out` of shape `[3 * natoms, naux, nbf, nmo]`:
///   `B_half_deriv_out[((x * naux + P) * nbf + mu) * nmo + m] = sum_{sigma = 0..nbf-1} (d(P | mu sigma)/dR_x) * C_mo[sigma * nmo + m]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_half_transform_deriv1(
    const Evaluator& ev,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Nuclear-coordinate-slice partitioned `contract_3c_half_transform_deriv1` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `B_half_deriv_out` of shape
/// `[coord_end - coord_begin, naux, nbf, nmo]`.
void contract_3c_half_transform_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Assembles 1st nuclear derivative RI-K skeleton exchange AO matrices directly
/// on the GPU in bounded VRAM without materializing 4D `[3 * natoms, naux, nbf, nmo]`
/// intermediate tensors, given:
///   - `ev_3c_d0`: 3-centre `deriv_order == 0` evaluator (`BraKet::xs_xx` or `BraKet::xx_xs`),
///   - `ev_3c_d1`: 3-centre `deriv_order == 1` evaluator on the same `(aux_basis, obs_basis)`,
///   - `ev_2c_d1`: optional 2-centre `deriv_order == 1` evaluator (`BraKet::xs_xs`) on
///                 `aux_basis` (pass `&ev_2c_d1` to include the 2-centre metric
///                 derivative term for full translationally invariant `K^{RI,(x)}`,
///                 or `nullptr` for the 3-centre derivative term alone),
///   - `metric_inv_aux`: `naux x naux` row-major auxiliary metric coupling matrix
///                       `M` (typically `V^{-1}`, symmetric or general),
///   - `C_mo`: `nbf x nmo` row-major orbital coefficient matrix (`C_mo[sigma * nmo + m]`),
/// writing zero-initialized row-major host `K_deriv_out` of shape
/// `[3 * natoms, nbf, nbf]` (`natoms = max(0, max(obs_basis.natoms(), aux_basis.natoms()))`):
///   `K_deriv_out[(x * nbf + mu) * nbf + nu] =`
///   `    sum_{P, m} (B^{(x)}[P, mu, m] * B_tilde_R[P, nu, m] + B_tilde_L[P, mu, m] * B^{(x)}[P, nu, m])`
///   `  - sum_{R, S, m} B_tilde_L[R, mu, m] * V^{(x)}[R, S] * B_tilde_R[S, nu, m]`,
/// where `B_tilde_R[P, nu, m] = sum_Q M[P, Q] * B[Q, nu, m]`,
/// `B_tilde_L[R, mu, m] = sum_P B[P, mu, m] * M[P, R]`, and the 2-centre term is
/// evaluated in `O(N^4)` via exact atom-partitioned sparsity when `ev_2c_d1 != nullptr`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l_aux <= 6`,
/// `l_obs <= 5`); non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_3c_ri_exchange_deriv1(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Nuclear-coordinate-slice partitioned `contract_3c_ri_exchange_deriv1` over
/// `[coord_begin, coord_end)` (`0 <= coord_begin <= coord_end <= 3 * natoms`),
/// writing zero-initialized row-major host `K_deriv_out` of shape
/// `[coord_end - coord_begin, nbf, nbf]`.
void contract_3c_ri_exchange_deriv1_coord_range(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// 4-centre non-RI AO -> MO 2-index half-transformation & 4-index full MO
// integral transformation (`O(N^5)` bounded-VRAM Yoshimine pipeline for exact
// MP2 / double-hybrid DFT / CCSD / CASSCF)
// ---------------------------------------------------------------------------

/// Half-transforms the two ket indices of 4-centre two-electron integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 0`, matching
/// `bra_basis()` and `ket_basis()`, `nbf = ev.bra_basis().nbf()`) directly on
/// the GPU in bounded VRAM without materializing `O(nbf^4)` AO tensors,
/// contracting `nbf x nmo_ket1` row-major `C_ket1_mo`
/// (`C_ket1_mo[kap * nmo_ket1 + r]`) and `nbf x nmo_ket2` row-major
/// `C_ket2_mo` (`C_ket2_mo[lam * nmo_ket2 + s]`, which may alias `C_ket1_mo`)
/// into zero-initialized row-major host `half_out` of shape
/// `[nbf, nbf, nmo_ket1, nmo_ket2]`:
///   `half_out[((mu * nbf + nu) * nmo_ket1 + r) * nmo_ket2 + s] =`
///   `    sum_{kap, lam = 0..nbf-1} (mu nu | kap lam) * C_ket1_mo[kap, r] * C_ket2_mo[lam, s]`.
///
/// Exploits 4-fold AO permutation symmetry `(i >= j, k >= l)` and two-stage
/// `O(N^5)` quarter-transformations. Natively accelerated on the GPU for
/// Coulomb-family operators (`l <= 6`); non-Coulomb two-body operators obey
/// `ws.fallback_policy()`.
void contract_4c_half_transform(
    const Evaluator& ev,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Bra-shell-slice partitioned `contract_4c_half_transform` over first AO
/// shell range `[bra_sh_begin, bra_sh_end)`
/// (`0 <= bra_sh_begin <= bra_sh_end <= ev.bra_basis().nshells()`), writing
/// zero-initialized row-major host `half_out` of shape
/// `[nbf_bra_sub, nbf, nmo_ket1, nmo_ket2]`
/// (`nbf_bra_sub = ev.bra_basis().shell_range_nbf(bra_sh_begin, bra_sh_end)`).
void contract_4c_half_transform_bra_shell_range(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Transforms all four indices of 4-centre two-electron integrals
/// (`ev.braket() == BraKet::xx_xx`, `ev.deriv_order() == 0`, matching
/// `bra_basis()` and `ket_basis()`, `nbf = ev.bra_basis().nbf()`) directly on
/// the GPU in `O(N^5)` operations and bounded VRAM without materializing
/// `O(nbf^4)` AO tensors, given four row-major orbital coefficient matrices
/// `C1_mo [nbf, nmo_1]`, `C2_mo [nbf, nmo_2]`, `C3_mo [nbf, nmo_3]`, and
/// `C4_mo [nbf, nmo_4]` (any subset of `C1_mo..C4_mo` may alias one another),
/// writing zero-initialized row-major host `eri_mo_out` of shape
/// `[nmo_1, nmo_2, nmo_3, nmo_4]`:
///   `eri_mo_out[((p * nmo_2 + q) * nmo_3 + r) * nmo_4 + s] =`
///   `    sum_{mu, nu, kap, lam = 0..nbf-1} C1_mo[mu, p] * C2_mo[nu, q] * (mu nu | kap lam) * C3_mo[kap, r] * C4_mo[lam, s]`.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`l <= 6`);
/// non-Coulomb two-body operators obey `ws.fallback_policy()`.
void contract_4c_mo_transform(
    const Evaluator& ev,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

/// First-MO-index range-partitioned `contract_4c_mo_transform` over
/// `[p_begin, p_end)` (`0 <= p_begin <= p_end <= nmo_1`) for out-of-core and
/// multi-GPU MP2 / CCSD pipelines, writing zero-initialized row-major host
/// `eri_mo_out` of shape `[p_end - p_begin, nmo_2, nmo_3, nmo_4]`:
///   `eri_mo_out[(((p - p_begin) * nmo_2 + q) * nmo_3 + r) * nmo_4 + s] = (p q | r s)`.
void contract_4c_mo_transform_bra_mo_range(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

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

// ---------------------------------------------------------------------------
// Unified Options / Descriptor v2 API (host & zero-copy device, full & range,
// single & multi-density / multi-vector batch)
// ---------------------------------------------------------------------------

/// Memory space of input and output tensor pointer arguments passed to the
/// unified `*_ex` and `contract_2body_deriv*` GPU contraction entry points.
enum class MemorySpace {
    host = 0,
    device = 1,
};

/// Optional half-open index subrange `[begin, end)` (`is_subrange == true`),
/// or the full canonical domain (`is_subrange == false`).
struct IndexRange {
    std::size_t begin = 0;
    std::size_t end = 0;
    bool is_subrange = false;

    static constexpr IndexRange full() noexcept
    {
        return IndexRange{0u, 0u, false};
    }

    static constexpr IndexRange slice(std::size_t b, std::size_t e) noexcept
    {
        return IndexRange{b, e, true};
    }
};

/// Options for unified 4-centre Fock contraction `contract_fock_ex`.
struct FockOptions {
    MemorySpace memory_space = MemorySpace::host;
    IndexRange bra_pair_range = IndexRange::full();
    std::size_t ndens = 1;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
};

/// Options for unified 4-centre nuclear energy derivative contractions
/// `contract_2body_deriv` (`ev.deriv_order() == 1` or `2`) and
/// `contract_2body_deriv_uhf` (spin-resolved UHF / UKS).
struct EnergyDerivOptions {
    MemorySpace memory_space = MemorySpace::host;
    IndexRange bra_pair_range = IndexRange::full();
    double j_scale = 1.0;
    double k_scale = 0.0;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
    const ShellBlockNorms* dnorms_beta = nullptr;

    /// Returns default options for pure open-shell UHF (`j_scale = 1.0`,
    /// `k_scale = 1.0`).
    static constexpr EnergyDerivOptions uhf_defaults() noexcept
    {
        EnergyDerivOptions opts{};
        opts.j_scale = 1.0;
        opts.k_scale = 1.0;
        return opts;
    }
};

/// Options for unified 3-centre RI-J auxiliary projections and Coulomb
/// assemblies (`contract_3c_to_aux_ex` and `contract_3c_from_aux_ex`).
struct DfAuxOptions {
    MemorySpace memory_space = MemorySpace::host;
    std::size_t nvecs = 1;
    double cutoff = -1.0;
    const ShellBlockNorms* dnorms = nullptr;
};

/// Options for unified 3-centre RI-K exchange assembly
/// `contract_3c_ri_exchange_ex`.
struct RiExchangeOptions {
    MemorySpace memory_space = MemorySpace::host;
    std::size_t nvecs = 1;
    double cutoff = -1.0;
};

/// Unified 4-centre Fock builder (`ev.braket() == BraKet::xx_xx`,
/// `ev.deriv_order() == 0`) dispatching single- or multi-density (`opts.ndens`),
/// full-basis or canonical bra-pair subrange (`opts.bra_pair_range`), and host
/// or zero-copy async device pointers (`opts.memory_space`).
void contract_fock_ex(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    const FockOptions& opts = FockOptions{});

/// Unified 4-centre nuclear gradient (`ev.deriv_order() == 1`, `3 * natoms`
/// output) and nuclear Hessian (`ev.deriv_order() == 2`, `(3 * natoms)^2`
/// output) contraction dispatching full-basis or `opts.bra_pair_range` and
/// host or zero-copy async device pointers (`opts.memory_space`).
void contract_2body_deriv(
    const Evaluator& ev,
    const double* D,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts = EnergyDerivOptions{});

/// Unified spin-resolved open-shell UHF / UKS 4-centre nuclear gradient
/// (`ev.deriv_order() == 1`) and nuclear Hessian (`ev.deriv_order() == 2`)
/// contraction (`opts` defaults to `EnergyDerivOptions::uhf_defaults()`).
void contract_2body_deriv_uhf(
    const Evaluator& ev,
    const double* D_alpha,
    const double* D_beta,
    double* deriv_out,
    Workspace& ws,
    const EnergyDerivOptions& opts = EnergyDerivOptions::uhf_defaults());

/// Unified 3-centre DF auxiliary projection (`[opts.nvecs, nbf, nbf]` ->
/// `[opts.nvecs, naux]`, host or zero-copy async device pointers).
void contract_3c_to_aux_ex(
    const Evaluator& ev,
    const double* D,
    double* v_aux_out,
    Workspace& ws,
    const DfAuxOptions& opts = DfAuxOptions{});

/// Unified 3-centre DF Coulomb matrix assembly (`[opts.nvecs, naux]` ->
/// `[opts.nvecs, nbf, nbf]`, host or zero-copy async device pointers; ignores
/// `opts.dnorms`).
void contract_3c_from_aux_ex(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    const DfAuxOptions& opts = DfAuxOptions{});

/// Unified 3-centre RI-K orbital exchange assembly (`ev.deriv_order() == 0`,
/// `BraKet::xs_xx` or `BraKet::xx_xs`, host or zero-copy async device pointers).
/// Pass `C_right_batch == nullptr` (or `C_right_batch == C_left_mo`) with
/// `opts.nvecs == 1` for symmetric single-set RI-K, or non-null packed
/// `[opts.nvecs, nbf, nmo]` `C_right_batch` for general asymmetric / response
/// RI-K batches writing `[opts.nvecs, nbf, nbf]` `K_batch_out`.
void contract_3c_ri_exchange_ex(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_batch,
    std::size_t nmo,
    double* K_batch_out,
    Workspace& ws,
    const RiExchangeOptions& opts = RiExchangeOptions{});

}  // namespace libaoint::gpu
