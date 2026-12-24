// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated 4-centre two-electron direct contraction & AO->MO
// transformation drivers (`BraKet::xx_xx`, all 11 two-body `libaoint::Operator`s):
//   - Fock `J`/`K` (`d0`, single & multi-density batch, full & range-partitioned)
//   - Closed-shell & open-shell UHF nuclear gradients (`d1`) and Hessians (`d2`)
//   - CPHF/CPKS 1st-derivative skeleton Fock matrices and directional VJPs
//   - Bounded-VRAM `O(N^5)` 2-index and 4-index AO->MO transformations (`d0`)

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include <cstddef>

namespace libaoint::gpu {

// Re-export the CPU host helper `libaoint::compute_batch_shell_block_norms` in
// `libaoint::gpu` for backward compatibility without ADL ambiguity.
using ::libaoint::compute_batch_shell_block_norms;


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

}  // namespace libaoint::gpu
