// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal dispatch declarations for all general isotropic
// two-body GPU drivers (`src/gpu/general_2body_*.cu`).
// Deliberately free of heavy `.cuh` device kernel headers so Coulomb/RSH
// drivers calling general fallbacks do not parse general-kernel device code.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include "core/cuda_common.cuh"
#include "core/fock_types.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

void general_compute2c_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta);

void general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta);

void general_contract_fock_deriv1_batch_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_fock_deriv1_vjp_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    const double* v_coords_or_d_v,
    double* J_vjp_or_d_J,
    double* K_vjp_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller);

void general_contract_4c_half_transform_bra_shell_range_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_or_d,
    std::size_t nmo_ket1,
    const double* C_ket2_or_d,
    std::size_t nmo_ket2,
    double* half_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_4c_mo_transform_bra_mo_range_gpu(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_or_d,
    std::size_t nmo_1,
    const double* C2_or_d,
    std::size_t nmo_2,
    const double* C3_or_d,
    std::size_t nmo_3,
    const double* C4_or_d,
    std::size_t nmo_4,
    double* eri_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_2c_deriv1_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_2c_deriv2_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_2c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch_or_d,
    double* v_aux_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch_or_d,
    double* J_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_deriv1_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv2_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv1_from_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_or_d,
    std::size_t nmo_bra,
    const double* C_ket_or_d,
    std::size_t nmo_ket,
    double* B_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_or_d,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_deriv1_aux_range_gpu(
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
    double cutoff);

void general_contract_3c_mo_deriv2_aux_range_gpu(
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
    double cutoff);

void general_contract_3c_mo_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_half_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_deriv1_coord_range_gpu(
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
    double cutoff);

}  // namespace libaoint::gpu::detail
