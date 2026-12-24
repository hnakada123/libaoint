// SPDX-License-Identifier: Apache-2.0
//
// C99-compatible GPU C ABI implementation (`libaoint_gpu`):
// ShellBlockNorms, 4-center Fock, 2-body derivatives, 4-center CPHF/VJP,
// 4-center AO->MO transforms, and Cauchy-Schwarz norms.

#include "api/c_api_gpu_internal.hpp"

using namespace libaoint::gpu::c_api_detail;

extern "C" {

// ---------------------------------------------------------------------------
// ShellBlockNorms & 4-center Fock / nuclear derivative contractions
// ---------------------------------------------------------------------------

libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create(
    const libaoint_basis_t* basis, const double* D)
{
    const char* const caller = __func__;
    libaoint_shell_block_norms_t* result = nullptr;
    const int status = gpu_guard([&] {
        if (!basis) {
            throw std::invalid_argument(std::string(caller) + ": null basis");
        }
        if (basis->impl.nbf() > 0 && D == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + ": D must not be null when nbf > 0");
        }
        result = new libaoint_shell_block_norms(
            libaoint::compute_shell_block_norms(basis->impl, D));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create_batch(
    const libaoint_basis_t* basis, size_t ndens, const double* D_batch)
{
    const char* const caller = __func__;
    libaoint_shell_block_norms_t* result = nullptr;
    const int status = gpu_guard([&] {
        if (!basis) {
            throw std::invalid_argument(std::string(caller) + ": null basis");
        }
        result = new libaoint_shell_block_norms(
            libaoint::gpu::compute_batch_shell_block_norms(basis->impl, ndens, D_batch));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_gpu_shell_block_norms_destroy(libaoint_shell_block_norms_t* norms) { delete norms; }

int libaoint_gpu_contract_fock(
    const libaoint_evaluator_t* ev, const double* D, double* J, double* K,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock(e, D, J, K, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    const double* D, double* J, double* K, libaoint_gpu_workspace_t* ws,
    double cutoff, const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_range(
            e, bra_pair_begin, bra_pair_end, D, J, K, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_batch(
    const libaoint_evaluator_t* ev, size_t ndens, const double* D_batch,
    double* J_batch, double* K_batch, libaoint_gpu_workspace_t* ws,
    double cutoff, const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_batch(
            e, ndens, D_batch, J_batch, K_batch, w, cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_fock_batch_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    size_t ndens, const double* D_batch, double* J_batch, double* K_batch,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_batch_range(
            e, bra_pair_begin, bra_pair_end, ndens, D_batch, J_batch, K_batch,
            w, cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_2body_deriv1(
    const libaoint_evaluator_t* ev, const double* D, double* grad_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv1(
            e, D, grad_out, w, j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2body_deriv1_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    const double* D, double* grad_out, libaoint_gpu_workspace_t* ws,
    double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv1_range(
            e, bra_pair_begin, bra_pair_end, D, grad_out, w,
            j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2body_deriv2(
    const libaoint_evaluator_t* ev, const double* D, double* hess_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv2(
            e, D, hess_out, w, j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2body_deriv2_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    const double* D, double* hess_out, libaoint_gpu_workspace_t* ws,
    double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv2_range(
            e, bra_pair_begin, bra_pair_end, D, hess_out, w,
            j_scale, k_scale, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2body_deriv1_uhf(
    const libaoint_evaluator_t* ev, const double* D_alpha, const double* D_beta,
    double* grad_out, libaoint_gpu_workspace_t* ws,
    double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv1_uhf(
            e, D_alpha, D_beta, grad_out, w, j_scale, k_scale, cutoff,
            unwrap_norms(dnorms_alpha), unwrap_norms(dnorms_beta));
    });
}

int libaoint_gpu_contract_2body_deriv1_uhf_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    const double* D_alpha, const double* D_beta, double* grad_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv1_uhf_range(
            e, bra_pair_begin, bra_pair_end, D_alpha, D_beta, grad_out, w,
            j_scale, k_scale, cutoff,
            unwrap_norms(dnorms_alpha), unwrap_norms(dnorms_beta));
    });
}

int libaoint_gpu_contract_2body_deriv2_uhf(
    const libaoint_evaluator_t* ev, const double* D_alpha, const double* D_beta,
    double* hess_out, libaoint_gpu_workspace_t* ws,
    double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv2_uhf(
            e, D_alpha, D_beta, hess_out, w, j_scale, k_scale, cutoff,
            unwrap_norms(dnorms_alpha), unwrap_norms(dnorms_beta));
    });
}

int libaoint_gpu_contract_2body_deriv2_uhf_range(
    const libaoint_evaluator_t* ev, size_t bra_pair_begin, size_t bra_pair_end,
    const double* D_alpha, const double* D_beta, double* hess_out,
    libaoint_gpu_workspace_t* ws, double j_scale, double k_scale, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2body_deriv2_uhf_range(
            e, bra_pair_begin, bra_pair_end, D_alpha, D_beta, hess_out, w,
            j_scale, k_scale, cutoff,
            unwrap_norms(dnorms_alpha), unwrap_norms(dnorms_beta));
    });
}


int libaoint_gpu_contract_fock_deriv1(
    const libaoint_evaluator_t* ev, const double* D,
    double* J_deriv_out, double* K_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1(
            e, D, J_deriv_out, K_deriv_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_deriv1_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* D, double* J_deriv_out, double* K_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_coord_range(
            e, coord_begin, coord_end, D, J_deriv_out, K_deriv_out, w,
            cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_deriv1_batch(
    const libaoint_evaluator_t* ev, size_t ndens, const double* D_batch,
    double* J_deriv_batch_out, double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_batch(
            e, ndens, D_batch, J_deriv_batch_out, K_deriv_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_fock_deriv1_batch_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    size_t ndens, const double* D_batch,
    double* J_deriv_batch_out, double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_batch_coord_range(
            e, coord_begin, coord_end, ndens, D_batch,
            J_deriv_batch_out, K_deriv_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_fock_deriv1_vjp(
    const libaoint_evaluator_t* ev, const double* D, const double* v_coords,
    double* J_vjp_out, double* K_vjp_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_vjp(
            e, D, v_coords, J_vjp_out, K_vjp_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_fock_deriv1_vjp_batch(
    const libaoint_evaluator_t* ev, size_t ndens,
    const double* D_batch, const double* v_coords_batch,
    double* J_vjp_batch_out, double* K_vjp_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_fock_deriv1_vjp_batch(
            e, ndens, D_batch, v_coords_batch,
            J_vjp_batch_out, K_vjp_batch_out, w,
            cutoff, unwrap_norms(dnorms_envelope));
    });
}


// ---------------------------------------------------------------------------
// 4-center AO -> MO transforms & Cauchy-Schwarz diagonal self-bounds
// ---------------------------------------------------------------------------

int libaoint_gpu_contract_4c_half_transform(
    const libaoint_evaluator_t* ev,
    const double* C_ket1_mo, size_t nmo_ket1,
    const double* C_ket2_mo, size_t nmo_ket2,
    double* half_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_half_transform(
            e, C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2, half_out, w, cutoff);
    });
}

int libaoint_gpu_contract_4c_half_transform_bra_shell_range(
    const libaoint_evaluator_t* ev, int bra_sh_begin, int bra_sh_end,
    const double* C_ket1_mo, size_t nmo_ket1,
    const double* C_ket2_mo, size_t nmo_ket2,
    double* half_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_half_transform_bra_shell_range(
            e, bra_sh_begin, bra_sh_end,
            C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2, half_out, w, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C1_mo, size_t nmo_1, const double* C2_mo, size_t nmo_2,
    const double* C3_mo, size_t nmo_3, const double* C4_mo, size_t nmo_4,
    double* eri_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_mo_transform(
            e, C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
            eri_mo_out, w, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
    const libaoint_evaluator_t* ev, size_t p_begin, size_t p_end,
    const double* C1_mo, size_t nmo_1, const double* C2_mo, size_t nmo_2,
    const double* C3_mo, size_t nmo_3, const double* C4_mo, size_t nmo_4,
    double* eri_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_4c_mo_transform_bra_mo_range(
            e, p_begin, p_end,
            C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
            eri_mo_out, w, cutoff);
    });
}

int libaoint_gpu_compute_pair_schwarz_norms(
    const libaoint_evaluator_t* ev, double* pair_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_pair_schwarz_norms(e, pair_norms_out, w);
    });
}

int libaoint_gpu_compute_aux_schwarz_norms(
    const libaoint_evaluator_t* ev, double* aux_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_aux_schwarz_norms(e, aux_norms_out, w);
    });
}


}  // extern "C"
