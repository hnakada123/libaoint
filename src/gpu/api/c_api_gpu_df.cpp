// SPDX-License-Identifier: Apache-2.0
//
// C99-compatible GPU C ABI implementation (`libaoint_gpu`):
// 2-center and 3-center Density-Fitting (RI-J, RI-K, MO transforms,
// derivatives, and CPHF).

#include "api/c_api_gpu_internal.hpp"

using namespace libaoint::gpu::c_api_detail;

extern "C" {

int libaoint_gpu_contract_2c_deriv1(
    const libaoint_evaluator_t* ev, const double* D_aux, double* grad_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2c_deriv1(
            e, D_aux, grad_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_2c_deriv2(
    const libaoint_evaluator_t* ev, const double* D_aux, double* hess_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2c_deriv2(
            e, D_aux, hess_out, w, cutoff, unwrap_norms(dnorms));
    });
}

// ---------------------------------------------------------------------------
// 3-center DF (xs_xx / xx_xs) RI-J, MO transforms, RI-K & derivatives
// ---------------------------------------------------------------------------

int libaoint_gpu_contract_3c_to_aux(
    const libaoint_evaluator_t* ev, const double* D, double* v_aux_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_to_aux(
            e, D, v_aux_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_from_aux(
    const libaoint_evaluator_t* ev, const double* c_aux, double* J_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_from_aux(e, c_aux, J_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1(
    const libaoint_evaluator_t* ev, const double* c_aux, const double* D,
    double* grad_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv1(
            e, c_aux, D, grad_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_deriv2(
    const libaoint_evaluator_t* ev, const double* c_aux, const double* D,
    double* hess_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv2(
            e, c_aux, D, hess_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_to_aux_batch(
    const libaoint_evaluator_t* ev, size_t ndens, const double* D_batch,
    double* v_aux_batch_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_to_aux_batch(
            e, ndens, D_batch, v_aux_batch_out, w, cutoff, unwrap_norms(dnorms_envelope));
    });
}

int libaoint_gpu_contract_3c_from_aux_batch(
    const libaoint_evaluator_t* ev, size_t nvecs, const double* c_aux_batch,
    double* J_batch_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_from_aux_batch(
            e, nvecs, c_aux_batch, J_batch_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform(
    const libaoint_evaluator_t* ev, const double* C_mo, size_t nmo,
    double* B_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_half_transform(e, C_mo, nmo, B_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_aux_range(
    const libaoint_evaluator_t* ev, int aux_sh_begin, int aux_sh_end,
    const double* C_mo, size_t nmo, double* B_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_half_transform_aux_range(
            e, aux_sh_begin, aux_sh_end, C_mo, nmo, B_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    double* B_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_transform(
            e, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_aux_range(
    const libaoint_evaluator_t* ev, int aux_sh_begin, int aux_sh_end,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    double* B_mo_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_transform_aux_range(
            e, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange(
    const libaoint_evaluator_t* ev, const double* metric_inv_aux,
    const double* C_mo, size_t nmo, double* K_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange(
            e, metric_inv_aux, C_mo, nmo, K_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_batch(
    const libaoint_evaluator_t* ev, const double* metric_inv_aux,
    size_t nsets, const double* const* C_mo_sets, const size_t* nmo_per_set,
    double* K_batch_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange_batch(
            e, metric_inv_aux, nsets, C_mo_sets, nmo_per_set, K_batch_out, w, cutoff);
    });
}


int libaoint_gpu_contract_2c_deriv1_to_aux(
    const libaoint_evaluator_t* ev, const double* c_aux, double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2c_deriv1_to_aux(e, c_aux, w_aux_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* c_aux, double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_2c_deriv1_to_aux_coord_range(
            e, coord_begin, coord_end, c_aux, w_aux_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1_to_aux(
    const libaoint_evaluator_t* ev, const double* D, double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv1_to_aux(
            e, D, v_aux_deriv_out, w, cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* D, double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv1_to_aux_coord_range(
            e, coord_begin, coord_end, D, v_aux_deriv_out, w,
            cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_3c_deriv1_from_aux(
    const libaoint_evaluator_t* ev, const double* c_aux, double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv1_from_aux(e, c_aux, J_3c_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1_from_aux_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* c_aux, double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_deriv1_from_aux_coord_range(
            e, coord_begin, coord_end, c_aux, J_3c_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    const double* Gamma_mo, double* grad_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_deriv1(
            e, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv1_aux_range(
    const libaoint_evaluator_t* ev, int aux_sh_begin, int aux_sh_end,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    const double* Gamma_mo, double* grad_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_deriv1_aux_range(
            e, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, grad_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv2(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    const double* Gamma_mo, double* hess_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_deriv2(
            e, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv2_aux_range(
    const libaoint_evaluator_t* ev, int aux_sh_begin, int aux_sh_end,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    const double* Gamma_mo, double* hess_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_deriv2_aux_range(
            e, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo, hess_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    double* B_mo_deriv_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_transform_deriv1(
            e, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* C_bra_mo, size_t nmo_bra,
    const double* C_ket_mo, size_t nmo_ket,
    double* B_mo_deriv_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_mo_transform_deriv1_coord_range(
            e, coord_begin, coord_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric(
    const libaoint_evaluator_t* ev, const double* metric_inv_aux,
    const double* C_left_mo, const double* C_right_mo, size_t nmo,
    double* K_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange_asymmetric(
            e, metric_inv_aux, C_left_mo, C_right_mo, nmo, K_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
    const libaoint_evaluator_t* ev, const double* metric_inv_aux,
    const double* C_left_mo, size_t nmo, size_t nvecs,
    const double* C_right_batch, double* K_batch_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch(
            e, metric_inv_aux, C_left_mo, nmo, nvecs, C_right_batch, K_batch_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_deriv1(
    const libaoint_evaluator_t* ev, const double* C_mo, size_t nmo,
    double* B_half_deriv_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_half_transform_deriv1(
            e, C_mo, nmo, B_half_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    const double* C_mo, size_t nmo, double* B_half_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_3c_half_transform_deriv1_coord_range(
            e, coord_begin, coord_end, C_mo, nmo, B_half_deriv_out, w, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_deriv1(
    const libaoint_evaluator_t* ev_3c_d0, const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1, const double* metric_inv_aux,
    const double* C_mo, size_t nmo, double* K_deriv_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ev_3c_d0, ev_3c_d1, ws);
        const libaoint::Evaluator* p_ev2 = ev_2c_d1 ? &ev_2c_d1->impl : nullptr;
        libaoint::gpu::contract_3c_ri_exchange_deriv1(
            ev_3c_d0->impl, ev_3c_d1->impl, p_ev2,
            metric_inv_aux, C_mo, nmo, K_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
    const libaoint_evaluator_t* ev_3c_d0, const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1, size_t coord_begin, size_t coord_end,
    const double* metric_inv_aux, const double* C_mo, size_t nmo,
    double* K_deriv_out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ev_3c_d0, ev_3c_d1, ws);
        const libaoint::Evaluator* p_ev2 = ev_2c_d1 ? &ev_2c_d1->impl : nullptr;
        libaoint::gpu::contract_3c_ri_exchange_deriv1_coord_range(
            ev_3c_d0->impl, ev_3c_d1->impl, p_ev2,
            coord_begin, coord_end,
            metric_inv_aux, C_mo, nmo, K_deriv_out, ws->impl, cutoff);
    });
}


}  // extern "C"
