// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for 4-centre (`BraKet::xx_xx`)
// ERI block evaluation, Fock J/K, nuclear d1/d2 contractions, CPHF VJP, and
// 4-centre AO->MO transformations.

#pragma once

#include "libaoint/context.h"
#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/schwarz.h"

#include "core/cuda_common.cuh"
#include "core/fock_types.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

inline std::size_t obs_canonical_npairs_for_4c(const Evaluator& ev) noexcept
{
    if (ev.braket() != BraKet::xx_xx) return 0u;
    const auto n = static_cast<std::size_t>(ev.bra_basis().nshells());
    return n * (n + 1u) / 2u;
}

void rys_or_general_compute4c_block_gpu(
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

void launch_eri4c_block_deriv_gpu(
    int deriv,
    const BasisContext& bra_basis,
    const BasisContext& ket_basis,
    bool same_ctx,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    std::size_t n1,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t nsets,
    const SchwarzBounds* sb,
    ScreeningMethod scr_method,
    bool use_ln_scr,
    double eff_cutoff,
    double ln_cut,
    const GpuRshParams& rsh,
    double prescale,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws);

void rys_or_general_contract_fock_batch_range_gpu(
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
    const ShellBlockNorms* dnorms_envelope,
    const char* caller = "libaoint::gpu::contract_fock");

void rys_or_general_contract_fock_deriv1_vjp_batch_gpu(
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
    const char* caller = "libaoint::gpu::contract_fock_deriv1_vjp");

#if defined(__CUDACC__) || defined(__CUDA__)
void launch_build_vjp_coord_envelope(
    std::size_t ndens,
    std::size_t ncoords,
    const double* d_v_batch,
    double* d_v_env,
    double* d_v_max,
    cudaStream_t stream);

void launch_eri4c_stage4_permute(
    const double* d_W,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* d_out,
    cudaStream_t stream);
#endif

void rys_or_general_contract_2body_deriv1_uhf_range_gpu(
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
    const ShellBlockNorms* dnorms_beta,
    const char* caller = "libaoint::gpu::contract_2body_deriv1");

void rys_or_general_contract_2body_deriv2_uhf_range_gpu(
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
    const ShellBlockNorms* dnorms_beta,
    const char* caller = "libaoint::gpu::contract_2body_deriv2");

void rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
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
    double cutoff,
    const char* caller = "libaoint::gpu::contract_4c_half_transform");

void rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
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
    double cutoff,
    const char* caller = "libaoint::gpu::contract_4c_mo_transform");

}  // namespace libaoint::gpu::detail
