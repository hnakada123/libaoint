// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for 2-centre (`BraKet::xs_xs`)
// and 3-centre (`BraKet::xs_xx`, `BraKet::xx_xs`) Density-Fitting / RI blocks,
// RI-J/RI-K contractions, and MO transformations.

#pragma once

#include "libaoint/context.h"
#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include "core/fock_types.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

inline int aux_nshells_for_3c(const Evaluator& ev) noexcept
{
    if (ev.braket() == BraKet::xs_xx) return ev.bra_basis().nshells();
    if (ev.braket() == BraKet::xx_xs) return ev.ket_basis().nshells();
    return 0;
}

void rys_or_general_compute2c_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void rys_or_general_compute3c_block_gpu(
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

void launch_df3c_block_deriv_chunk_gpu(
    int deriv,
    bool is_xs_xx,
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_beg,
    int aux_end,
    int aux_full_beg,
    int obs1_beg,
    int obs1_end,
    int obs2_beg,
    int obs2_end,
    std::size_t bf_aux_base,
    std::size_t bf_obs1_base,
    std::size_t bf_obs2_base,
    const SchwarzBounds* sb,
    ScreeningMethod scr_method,
    bool use_ln_scr,
    double eff_cutoff,
    double ln_cut,
    const double* aux_ln_est,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t n2,
    std::size_t n3,
    std::size_t chunk_vol,
    double* d_dst,
    Workspace& ws);

void rys_or_general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    double* v_aux_or_d_v,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller = "libaoint::gpu::contract_3c_to_aux");

void rys_or_general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_or_d_c,
    double* J_or_d_J,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller = "libaoint::gpu::contract_3c_from_aux");

void rys_or_general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller = "libaoint::gpu::contract_3c_half_transform");

void rys_or_general_contract_3c_mo_transform_aux_range_gpu(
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
    double cutoff,
    const char* caller = "libaoint::gpu::contract_3c_mo_transform");

void rys_or_general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_or_d_m,
    std::size_t nsets,
    const double* const* C_mo_sets_or_d,
    const std::size_t* nmo_per_set,
    double* K_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller = "libaoint::gpu::contract_3c_ri_exchange");

void rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_or_d_m,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller = "libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch");

}  // namespace libaoint::gpu::detail
