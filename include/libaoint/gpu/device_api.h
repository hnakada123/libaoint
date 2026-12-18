// SPDX-License-Identifier: Apache-2.0
//
// Zero-copy device-resident pointer API (`libaoint::gpu::*_device`) for GPU-native
// SCF, density-fitting, and post-HF pipelines (PyTorch / CuPy / Thrust / cuBLAS /
// cuSOLVER interoperability).
//
// All pointer parameters prefixed with `d_` MUST reside on the CUDA device
// `ws.device_id()` (or CUDA managed / unified memory accessible on that device).
// Work is enqueued on `ws.cuda_stream()` without host buffer round-trips.
// Strictly ISO C++17: does not include `<cuda_runtime.h>`.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include <cstddef>

namespace libaoint::gpu {

// ---------------------------------------------------------------------------
// 1. Device-resident whole-matrix & shell-slice block evaluation
// ---------------------------------------------------------------------------

/// Evaluates the full `[ev.nshellsets(), bra_nbf, ket_nbf]` row-major matrix of
/// `ev` (`deriv_order == 0`, `BraKet::x_x` across all 11 one-body operators or
/// `BraKet::xs_xs` across all 11 two-body operators) directly into caller-owned
/// device buffer `d_out` on `ws.cuda_stream()`.
void compute_matrix_device(
    const Evaluator& ev,
    double* d_out,
    Workspace& ws);

/// Evaluates the 1-electron shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`BraKet::x_x`, all 11 one-body operators, `deriv_order` in `{0, 1, 2}`,
/// single or dual basis) directly into caller-owned device buffer `d_out` of
/// shape `[ev.nshellsets(), nbf_sub_bra, nbf_sub_ket]`.
void compute1e_block_device(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    Workspace& ws);

/// Evaluates the 2-centre two-body shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`BraKet::xs_xs`, all 11 two-body operators, `deriv_order` in `{0, 1, 2}`)
/// directly into caller-owned device buffer `d_out` of shape
/// `[ev.nshellsets(), nbf_sub_bra, nbf_sub_ket]`.
void compute2c_block_device(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Evaluates the 3-centre two-body shell-slice block
/// `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)` of `ev`
/// (`BraKet::xs_xx` or `BraKet::xx_xs`, all 11 two-body operators,
/// `deriv_order` in `{0, 1, 2}`) directly into caller-owned device buffer
/// `d_out` of shape `[ev.nshellsets(), n1, n2, n3]`.
void compute3c_block_device(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* d_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Evaluates the 4-centre two-body shell-slice block
/// `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end) x [s4_begin, s4_end)`
/// of `ev` (`BraKet::xx_xx`, all 11 two-body operators, `deriv_order` in
/// `{0, 1, 2}`) directly into caller-owned device buffer `d_out` of shape
/// `[ev.nshellsets(), n1, n2, n3, n4]`.
void compute4c_block_device(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* d_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// 2. Device-resident 4-centre Fock & nuclear derivative contractions
// ---------------------------------------------------------------------------

/// Contracts 4-centre two-body integrals (`BraKet::xx_xx`, `deriv_order == 0`,
/// all 11 two-body operators) directly with device-resident `nbf x nbf`
/// row-major density matrix `d_D` into optional device-resident `d_J_out`
/// and/or `d_K_out` (zero-initialized on `ws.cuda_stream()`).
void contract_fock_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_J_out,
    double* d_K_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Multi-density device-resident `contract_fock_batch` contracting `ndens`
/// packed device-resident `nbf x nbf` density matrices `d_D_batch`
/// (`[ndens, nbf, nbf]`) into optional device-resident `d_J_batch_out` and/or
/// `d_K_batch_out` (`[ndens, nbf, nbf]`, zero-initialized on `ws.cuda_stream()`).
void contract_fock_batch_device(
    const Evaluator& ev,
    std::size_t ndens,
    const double* d_D_batch,
    double* d_J_batch_out,
    double* d_K_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Contracts 1st nuclear derivatives of 4-centre two-body integrals
/// (`BraKet::xx_xx`, `deriv_order == 1`, all 11 two-body operators) directly
/// with device-resident `nbf x nbf` density matrix `d_D` into zero-initialized
/// device-resident `d_grad_out` (`3 * natoms` doubles).
void contract_2body_deriv1_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_grad_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Contracts 2nd nuclear derivatives of 4-centre two-body integrals
/// (`BraKet::xx_xx`, `deriv_order == 2`, all 11 two-body operators) directly
/// with device-resident `nbf x nbf` density matrix `d_D` into zero-initialized
/// symmetric row-major device-resident `d_hess_out` (`(3 * natoms) x (3 * natoms)`).
void contract_2body_deriv2_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_hess_out,
    Workspace& ws,
    double j_scale = 1.0,
    double k_scale = 0.0,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

// ---------------------------------------------------------------------------
// 3. Device-resident 3-centre DF contractions, MO transforms & RI-K
// ---------------------------------------------------------------------------

/// Projects device-resident `nbf x nbf` orbital density matrix `d_D` onto the
/// auxiliary fitting basis using 3-centre integrals (`deriv_order == 0`,
/// `BraKet::xs_xx` or `BraKet::xx_xs`, all 11 two-body operators), writing
/// zero-initialized device-resident `d_v_aux_out` (`naux` doubles).
void contract_3c_to_aux_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_v_aux_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Batched device-resident `contract_3c_to_aux_batch` (`d_D_batch`:
/// `[ndens, nbf, nbf]` -> `d_v_aux_batch_out`: `[ndens, naux]`).
void contract_3c_to_aux_batch_device(
    const Evaluator& ev,
    std::size_t ndens,
    const double* d_D_batch,
    double* d_v_aux_batch_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms_envelope = nullptr);

/// Assembles symmetric `nbf x nbf` device-resident orbital matrix `d_J_out`
/// from length-`naux` device-resident auxiliary vector `d_c_aux` using 3-centre
/// integrals (`deriv_order == 0`, all 11 two-body operators).
void contract_3c_from_aux_device(
    const Evaluator& ev,
    const double* d_c_aux,
    double* d_J_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Batched device-resident `contract_3c_from_aux_batch` (`d_c_aux_batch`:
/// `[nvecs, naux]` -> `d_J_batch_out`: `[nvecs, nbf, nbf]`).
void contract_3c_from_aux_batch_device(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* d_c_aux_batch,
    double* d_J_batch_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Half-transforms 3-centre integrals (`deriv_order == 0`, all 11 two-body
/// operators) with device-resident `nbf x nmo` `d_C_mo` directly into
/// zero-initialized device-resident `d_B_out` (`[naux, nbf, nmo]`).
void contract_3c_half_transform_device(
    const Evaluator& ev,
    const double* d_C_mo,
    std::size_t nmo,
    double* d_B_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Full 2-orbital-index MO transform of 3-centre integrals (`deriv_order == 0`,
/// all 11 two-body operators) with device-resident `d_C_bra_mo [nbf, nmo_bra]`
/// and `d_C_ket_mo [nbf, nmo_ket]` into zero-initialized device-resident
/// `d_B_mo_out` (`[naux, nmo_bra, nmo_ket]`).
void contract_3c_mo_transform_device(
    const Evaluator& ev,
    const double* d_C_bra_mo,
    std::size_t nmo_bra,
    const double* d_C_ket_mo,
    std::size_t nmo_ket,
    double* d_B_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Assembles `nbf x nbf` device-resident RI-K exchange matrix `d_K_out` directly
/// from device-resident `d_metric_inv_aux [naux, naux]` and `d_C_mo [nbf, nmo]`
/// across all 11 two-body operators.
void contract_3c_ri_exchange_device(
    const Evaluator& ev,
    const double* d_metric_inv_aux,
    const double* d_C_mo,
    std::size_t nmo,
    double* d_K_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Batched asymmetric device-resident RI-K exchange assembly (`d_metric_inv_aux`:
/// `[naux, naux]`, `d_C_left_mo`: `[nbf, nmo]`, `d_C_right_batch`:
/// `[nvecs, nbf, nmo]` -> `d_K_batch_out`: `[nvecs, nbf, nbf]`).
void contract_3c_ri_exchange_asymmetric_batch_device(
    const Evaluator& ev,
    const double* d_metric_inv_aux,
    const double* d_C_left_mo,
    std::size_t nmo,
    std::size_t nvecs,
    const double* d_C_right_batch,
    double* d_K_batch_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// 4. Device-resident 4-centre 2-index & 4-index AO -> MO transforms
// ---------------------------------------------------------------------------

/// 2-index ket AO -> MO half-transform of 4-centre integrals (`BraKet::xx_xx`,
/// `deriv_order == 0`, all 11 two-body operators) with device-resident
/// `d_C_ket1_mo [nbf, nmo_ket1]` and `d_C_ket2_mo [nbf, nmo_ket2]` directly into
/// zero-initialized device-resident `d_half_out` (`[nbf, nbf, nmo_ket1, nmo_ket2]`).
void contract_4c_half_transform_device(
    const Evaluator& ev,
    const double* d_C_ket1_mo,
    std::size_t nmo_ket1,
    const double* d_C_ket2_mo,
    std::size_t nmo_ket2,
    double* d_half_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Full 4-index `O(N^5)` AO -> MO transform of 4-centre integrals
/// (`BraKet::xx_xx`, `deriv_order == 0`, all 11 two-body operators) with
/// device-resident `d_C1_mo..d_C4_mo` directly into zero-initialized
/// device-resident `d_eri_mo_out` (`[nmo_1, nmo_2, nmo_3, nmo_4]`).
void contract_4c_mo_transform_device(
    const Evaluator& ev,
    const double* d_C1_mo,
    std::size_t nmo_1,
    const double* d_C2_mo,
    std::size_t nmo_2,
    const double* d_C3_mo,
    std::size_t nmo_3,
    const double* d_C4_mo,
    std::size_t nmo_4,
    double* d_eri_mo_out,
    Workspace& ws,
    double cutoff = -1.0);

// ---------------------------------------------------------------------------
// 5. Device-resident GPU Cauchy-Schwarz diagonal self-bound construction
// ---------------------------------------------------------------------------

/// Evaluates `N * (N + 1) / 2` (`N = ev.bra_basis().nshells()`) upper-triangle
/// (`i * (i + 1) / 2 + j`, `0 <= j <= i < N`) unprescaled diagonal Cauchy-Schwarz
/// shell-pair bounds `upper_sqrt(max_{a,b} |(i_a j_b | i_a j_b)|)` on the GPU
/// (`ev.braket() == BraKet::xx_xx`, matching `bra_basis` and `ket_basis`, any
/// definite-sign two-body operator) directly into caller-owned device buffer
/// `d_pair_norms_out`.
void compute_pair_schwarz_norms_device(
    const Evaluator& ev,
    double* d_pair_norms_out,
    Workspace& ws);

/// Evaluates `naux_shells` unprescaled diagonal 2-centre auxiliary Cauchy-Schwarz
/// shell bounds `upper_sqrt(max_a |(P_a | P_a)|)` on the GPU
/// (`ev.braket()` in `{BraKet::xs_xs, BraKet::xs_xx, BraKet::xx_xs}`, any
/// definite-sign two-body operator) directly into caller-owned device buffer
/// `d_aux_norms_out`.
void compute_aux_schwarz_norms_device(
    const Evaluator& ev,
    double* d_aux_norms_out,
    Workspace& ws);

}  // namespace libaoint::gpu
