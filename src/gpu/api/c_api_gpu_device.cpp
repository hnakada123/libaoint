// SPDX-License-Identifier: Apache-2.0
//
// C99-compatible GPU C ABI implementation (`libaoint_gpu`):
// zero-copy device-resident pointer (`*_device`) and unified options (`*_ex`)
// entry points.

#include "api/c_api_gpu_internal.hpp"

using namespace libaoint::gpu::c_api_detail;

extern "C" {

// ---------------------------------------------------------------------------
// Zero-copy device-resident pointer API (`*_device`)
// ---------------------------------------------------------------------------

int libaoint_gpu_evaluator_compute_matrix_device(
    const libaoint_evaluator_t* ev, double* d_out, libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_matrix_device(e, d_out, w);
    });
}

int libaoint_gpu_evaluator_compute1e_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* d_out, libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute1e_block_device(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, d_out, w);
    });
}

int libaoint_gpu_evaluator_compute2c_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* d_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute2c_block_device(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, d_out, w, cutoff);
    });
}

int libaoint_gpu_evaluator_compute3c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end, int s2_begin, int s2_end, int s3_begin, int s3_end,
    double* d_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute3c_block_device(
            e, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, d_out, w, cutoff);
    });
}

int libaoint_gpu_evaluator_compute4c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end, int s2_begin, int s2_end,
    int s3_begin, int s3_end, int s4_begin, int s4_end,
    double* d_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute4c_block_device(
            e, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
            d_out, w, cutoff);
    });
}

int libaoint_gpu_contract_fock_device(
    const libaoint_evaluator_t* ev, const double* d_D,
    double* d_J_out, double* d_K_out, libaoint_gpu_workspace_t* ws,
    double cutoff, const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_device(
            e, d_D, d_J_out, d_K_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_batch_device(
    const libaoint_evaluator_t* ev, size_t ndens, const double* d_D_batch,
    double* d_J_batch_out, double* d_K_batch_out, libaoint_gpu_workspace_t* ws,
    double cutoff, const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_batch_device(
            e, ndens, d_D_batch, d_J_batch_out, d_K_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_2body_deriv1_device(
    const libaoint_evaluator_t* ev, const double* d_D, double* d_grad_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv1_device(
            e, d_D, d_grad_out, w, j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2body_deriv2_device(
    const libaoint_evaluator_t* ev, const double* d_D, double* d_hess_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv2_device(
            e, d_D, d_hess_out, w, j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_to_aux_device(
    const libaoint_evaluator_t* ev, const double* d_D, double* d_v_aux_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_to_aux_device(
            e, d_D, d_v_aux_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_to_aux_batch_device(
    const libaoint_evaluator_t* ev, size_t ndens, const double* d_D_batch,
    double* d_v_aux_batch_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_to_aux_batch_device(
            e, ndens, d_D_batch, d_v_aux_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_3c_from_aux_device(
    const libaoint_evaluator_t* ev, const double* d_c_aux, double* d_J_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_from_aux_device(e, d_c_aux, d_J_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_from_aux_batch_device(
    const libaoint_evaluator_t* ev, size_t nvecs, const double* d_c_aux_batch,
    double* d_J_batch_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_from_aux_batch_device(
            e, nvecs, d_c_aux_batch, d_J_batch_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_device(
    const libaoint_evaluator_t* ev, const double* d_C_mo, size_t nmo,
    double* d_B_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_half_transform_device(
            e, d_C_mo, nmo, d_B_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_bra_mo, size_t nmo_bra,
    const double* d_C_ket_mo, size_t nmo_ket,
    double* d_B_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_transform_device(
            e, d_C_bra_mo, nmo_bra, d_C_ket_mo, nmo_ket, d_B_mo_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_device(
    const libaoint_evaluator_t* ev, const double* d_metric_inv_aux,
    const double* d_C_mo, size_t nmo, double* d_K_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange_device(
            e, d_metric_inv_aux, d_C_mo, nmo, d_K_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device(
    const libaoint_evaluator_t* ev, const double* d_metric_inv_aux,
    const double* d_C_left_mo, size_t nmo, size_t nvecs,
    const double* d_C_right_batch, double* d_K_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch_device(
            e, d_metric_inv_aux, d_C_left_mo, nmo, nvecs,
            d_C_right_batch, d_K_batch_out, w, cutoff);
    });
}

int libaoint_gpu_contract_4c_half_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_ket1_mo, size_t nmo_ket1,
    const double* d_C_ket2_mo, size_t nmo_ket2,
    double* d_half_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_half_transform_device(
            e, d_C_ket1_mo, nmo_ket1, d_C_ket2_mo, nmo_ket2, d_half_out, w, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C1_mo, size_t nmo_1, const double* d_C2_mo, size_t nmo_2,
    const double* d_C3_mo, size_t nmo_3, const double* d_C4_mo, size_t nmo_4,
    double* d_eri_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_mo_transform_device(
            e, d_C1_mo, nmo_1, d_C2_mo, nmo_2, d_C3_mo, nmo_3, d_C4_mo, nmo_4,
            d_eri_mo_out, w, cutoff);
    });
}

int libaoint_gpu_compute_pair_schwarz_norms_device(
    const libaoint_evaluator_t* ev, double* d_pair_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_pair_schwarz_norms_device(e, d_pair_norms_out, w);
    });
}

int libaoint_gpu_compute_aux_schwarz_norms_device(
    const libaoint_evaluator_t* ev, double* d_aux_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_aux_schwarz_norms_device(e, d_aux_norms_out, w);
    });
}

int libaoint_gpu_contract_fock_deriv1_vjp_device(
    const libaoint_evaluator_t* ev, const double* d_D, const double* d_v_coords,
    double* d_J_vjp_out, double* d_K_vjp_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_vjp_device(
            e, d_D, d_v_coords, d_J_vjp_out, d_K_vjp_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_deriv1_vjp_batch_device(
    const libaoint_evaluator_t* ev, size_t ndens,
    const double* d_D_batch, const double* d_v_coords_batch,
    double* d_J_vjp_batch_out, double* d_K_vjp_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_vjp_batch_device(
            e, ndens, d_D_batch, d_v_coords_batch,
            d_J_vjp_batch_out, d_K_vjp_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_1body_deriv1_device(
    const libaoint_evaluator_t* ev, const double* d_D, double* d_grad_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_1body_deriv1_device(
            e, d_D, d_grad_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_contract_1body_deriv2_device(
    const libaoint_evaluator_t* ev, const double* d_D, double* d_hess_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_1body_deriv2_device(
            e, d_D, d_hess_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_compute_1body_deriv1_matrices_device(
    const libaoint_evaluator_t* ev, double* d_deriv_matrices_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_1body_deriv1_matrices_device(
            e, d_deriv_matrices_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_compute_1body_deriv1_matrices_coord_range_device(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    double* d_deriv_matrices_out, libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_1body_deriv1_matrices_coord_range_device(
            e, coord_begin, coord_end, d_deriv_matrices_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_contract_grid_potential_to_grids_device(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis,
    const double* d_D, size_t ngrids, const double* d_grids_xyz,
    double* d_out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_to_grids_device(
            eng->impl, basis->impl, d_D, d_grids_xyz, ngrids, d_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_from_grids_device(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis,
    size_t ngrids, const double* d_grids_xyz, const double* d_weights,
    double* d_V_out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_from_grids_device(
            eng->impl, basis->impl, d_grids_xyz, d_weights, ngrids, d_V_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv1_device(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis,
    const double* d_D, size_t ngrids, const double* d_grids_xyz, const double* d_weights,
    double* d_grad_atoms_out, double* d_grad_grids_out,
    libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_deriv1_device(
            eng->impl, basis->impl, d_D, d_grids_xyz, d_weights, ngrids,
            d_grad_atoms_out, d_grad_grids_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv2_device(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis,
    const double* d_D, size_t ngrids, const double* d_grids_xyz, const double* d_weights,
    double* d_hess_atoms_out, double* d_hess_grids_diag_out, double* d_hess_atom_grid_out,
    libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_deriv2_device(
            eng->impl, basis->impl, d_D, d_grids_xyz, d_weights, ngrids,
            d_hess_atoms_out, d_hess_grids_diag_out, ws->impl, d_hess_atom_grid_out);
    });
}

// ---------------------------------------------------------------------------
// Unified Descriptor-Based GPU Contraction API (`*_ex`)
// ---------------------------------------------------------------------------

int libaoint_gpu_contract_fock_ex(
    const libaoint_evaluator_t* ev, const double* D, double* J, double* K,
    libaoint_gpu_workspace_t* ws, const libaoint_gpu_fock_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::FockOptions opts{};
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.bra_pair_range = parse_gpu_index_range(desc->bra_pair_range);
            opts.ndens = desc->ndens;
            opts.cutoff = desc->cutoff;
            opts.dnorms = unwrap_norms(desc->dnorms);
        }
        libaoint::gpu::contract_fock_ex(e, D, J, K, w, opts);
    });
}

int libaoint_gpu_contract_2body_deriv_ex(
    const libaoint_evaluator_t* ev, const double* D, double* deriv_out,
    libaoint_gpu_workspace_t* ws, const libaoint_gpu_deriv_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::EnergyDerivOptions opts{};
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.bra_pair_range = parse_gpu_index_range(desc->bra_pair_range);
            opts.j_scale = desc->j_scale;
            opts.k_scale = desc->k_scale;
            opts.cutoff = desc->cutoff;
            opts.dnorms = unwrap_norms(desc->dnorms);
        }
        libaoint::gpu::contract_2body_deriv(e, D, deriv_out, w, opts);
    });
}

int libaoint_gpu_contract_2body_deriv_uhf_ex(
    const libaoint_evaluator_t* ev,
    const double* D_alpha, const double* D_beta, double* deriv_out,
    libaoint_gpu_workspace_t* ws, const libaoint_gpu_deriv_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::EnergyDerivOptions opts =
            libaoint::gpu::EnergyDerivOptions::uhf_defaults();
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.bra_pair_range = parse_gpu_index_range(desc->bra_pair_range);
            opts.j_scale = desc->j_scale;
            opts.k_scale = desc->k_scale;
            opts.cutoff = desc->cutoff;
            opts.dnorms = unwrap_norms(desc->dnorms);
            opts.dnorms_beta = unwrap_norms(desc->dnorms_beta);
        }
        libaoint::gpu::contract_2body_deriv_uhf(e, D_alpha, D_beta, deriv_out, w, opts);
    });
}

int libaoint_gpu_contract_3c_to_aux_ex(
    const libaoint_evaluator_t* ev, const double* D, double* v_aux_out,
    libaoint_gpu_workspace_t* ws, const libaoint_gpu_df_aux_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::DfAuxOptions opts{};
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.nvecs = desc->nvecs;
            opts.cutoff = desc->cutoff;
            opts.dnorms = unwrap_norms(desc->dnorms);
        }
        libaoint::gpu::contract_3c_to_aux_ex(e, D, v_aux_out, w, opts);
    });
}

int libaoint_gpu_contract_3c_from_aux_ex(
    const libaoint_evaluator_t* ev, const double* c_aux, double* J_out,
    libaoint_gpu_workspace_t* ws, const libaoint_gpu_df_aux_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::DfAuxOptions opts{};
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.nvecs = desc->nvecs;
            opts.cutoff = desc->cutoff;
        }
        libaoint::gpu::contract_3c_from_aux_ex(e, c_aux, J_out, w, opts);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_ex(
    const libaoint_evaluator_t* ev, const double* metric_inv_aux,
    const double* C_left_mo, const double* C_right_batch, size_t nmo,
    double* K_batch_out, libaoint_gpu_workspace_t* ws,
    const libaoint_gpu_ri_exchange_desc_t* desc)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::RiExchangeOptions opts{};
        if (desc != nullptr) {
            opts.memory_space = parse_gpu_memory_space(desc->memory_space, caller);
            opts.nvecs = desc->nvecs;
            opts.cutoff = desc->cutoff;
        }
        libaoint::gpu::contract_3c_ri_exchange_ex(
            e, metric_inv_aux, C_left_mo, C_right_batch, nmo, K_batch_out, w, opts);
    });
}

}  // extern "C"
