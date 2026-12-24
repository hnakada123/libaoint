// SPDX-License-Identifier: Apache-2.0
//
// Unified host/device (`io_is_device`) internal entry points for two-body Rys
// + general-operator GPU drivers. Used by both public host-pointer APIs
// (`io_is_device == false`) and zero-copy device-pointer APIs (`*_device`,
// `io_is_device == true`) so Coulomb / range-separated RSH operators always
// execute the fast Tier-1/Tier-2 Rys kernels without host round-trips or
// blocking stream synchronizations.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/grid_potential.h"
#include "libaoint/schwarz.h"

#include "fock_types.cuh"

#include <cstddef>

namespace libaoint::gpu::detail {

inline std::size_t obs_canonical_npairs_for_4c(const Evaluator& ev) noexcept
{
    if (ev.braket() != BraKet::xx_xx) return 0u;
    const auto n = static_cast<std::size_t>(ev.bra_basis().nshells());
    return n * (n + 1u) / 2u;
}

inline int aux_nshells_for_3c(const Evaluator& ev) noexcept
{
    if (ev.braket() == BraKet::xs_xx) return ev.bra_basis().nshells();
    if (ev.braket() == BraKet::xx_xs) return ev.ket_basis().nshells();
    return 0;
}

void run_pair_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

void run_aux_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

void contract_1body_deriv_gpu(
    int required_deriv,
    bool io_is_device,
    const char* caller,
    const Evaluator& ev,
    const double* D,
    double* out_buf,
    Workspace& ws,
    const int* charge_atoms);

void compute_1body_deriv1_matrices_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    bool out_is_device,
    Workspace& ws,
    const int* charge_atoms,
    const char* caller);

void contract_grid_potential_to_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    std::size_t ngrids,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_from_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* V_or_d_V_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_deriv1_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* grad_atoms_or_d_out,
    double* grad_grids_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_deriv2_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* hess_atoms_or_d_out,
    double* hess_grids_diag_or_d_out,
    double* hess_atom_grid_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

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
