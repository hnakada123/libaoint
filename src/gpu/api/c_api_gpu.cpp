// SPDX-License-Identifier: Apache-2.0
//
// C99-compatible GPU C ABI implementation (`libaoint_gpu`):
// thread-local error buffer, runtime/workspace lifecycle, grid potential,
// 3-center overlap, block/matrix evaluator, and 1-body derivative wrappers.

#include "api/c_api_gpu_internal.hpp"

static_assert(
    static_cast<int>(libaoint::gpu::FallbackPolicy::error) ==
        LIBAOINT_GPU_FALLBACK_ERROR,
    "FallbackPolicy::error mismatch");
static_assert(
    static_cast<int>(libaoint::gpu::FallbackPolicy::cpu_fallback) ==
        LIBAOINT_GPU_FALLBACK_CPU,
    "FallbackPolicy::cpu_fallback mismatch");
static_assert(
    static_cast<int>(libaoint::gpu::MemorySpace::host) == LIBAOINT_GPU_MEM_HOST,
    "MemorySpace::host mismatch");
static_assert(
    static_cast<int>(libaoint::gpu::MemorySpace::device) == LIBAOINT_GPU_MEM_DEVICE,
    "MemorySpace::device mismatch");

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

namespace libaoint::gpu::c_api_detail {

namespace {
thread_local std::string g_gpu_last_error;
}  // namespace

void clear_gpu_last_error() noexcept
{
    g_gpu_last_error.clear();
}

int record_gpu_last_error(int code, const char* msg) noexcept
{
    try {
        g_gpu_last_error =
            (msg != nullptr && msg[0] != '\0') ? msg : "libaoint_gpu error";
    } catch (...) {
        // Keep previous buffer if memory allocation fails while formatting an OOM error.
    }
    return code;
}

const char* gpu_last_error_cstr() noexcept
{
    return g_gpu_last_error.c_str();
}

}  // namespace libaoint::gpu::c_api_detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

using namespace libaoint::gpu::c_api_detail;

extern "C" {

// ---------------------------------------------------------------------------
// Runtime capability queries & workspace lifecycle
// ---------------------------------------------------------------------------

const char* libaoint_gpu_last_error(void) { return gpu_last_error_cstr(); }
int libaoint_gpu_is_available(void) { return libaoint::gpu::is_available() ? 1 : 0; }
int libaoint_gpu_device_count(void) { return libaoint::gpu::device_count(); }

libaoint_gpu_workspace_t* libaoint_gpu_workspace_create(int device_id, int fallback_policy)
{
    const char* const caller = __func__;
    libaoint_gpu_workspace_t* result = nullptr;
    const int status = gpu_guard([&] {
        const auto pol = parse_gpu_fallback_policy(fallback_policy, caller);
        result = new libaoint_gpu_workspace(libaoint::gpu::Workspace(device_id, pol));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_gpu_workspace_t* libaoint_gpu_workspace_create_with_stream(
    int device_id, void* cuda_stream, int fallback_policy)
{
    const char* const caller = __func__;
    libaoint_gpu_workspace_t* result = nullptr;
    const int status = gpu_guard([&] {
        const auto pol = parse_gpu_fallback_policy(fallback_policy, caller);
        result = new libaoint_gpu_workspace(
            libaoint::gpu::Workspace::from_cuda_stream(device_id, cuda_stream, pol));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_gpu_workspace_destroy(libaoint_gpu_workspace_t* ws) { delete ws; }

int libaoint_gpu_workspace_device_id(const libaoint_gpu_workspace_t* ws, int* out_device_id)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws, out_device_id);
        *out_device_id = ws->impl.device_id();
    });
}

int libaoint_gpu_workspace_cuda_stream(const libaoint_gpu_workspace_t* ws, void** out_cuda_stream)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws, out_cuda_stream);
        *out_cuda_stream = ws->impl.cuda_stream();
    });
}

int libaoint_gpu_workspace_set_fallback_policy(libaoint_gpu_workspace_t* ws, int fallback_policy)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws);
        ws->impl.set_fallback_policy(parse_gpu_fallback_policy(fallback_policy, caller));
    });
}

int libaoint_gpu_workspace_fallback_policy(
    const libaoint_gpu_workspace_t* ws, int* out_fallback_policy)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws, out_fallback_policy);
        *out_fallback_policy = static_cast<int>(ws->impl.fallback_policy());
    });
}

int libaoint_gpu_workspace_set_e_tilde_cache_limit_bytes(
    libaoint_gpu_workspace_t* ws, size_t max_bytes)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws);
        ws->impl.set_e_tilde_cache_limit_bytes(max_bytes);
    });
}

int libaoint_gpu_workspace_e_tilde_cache_limit_bytes(
    const libaoint_gpu_workspace_t* ws, size_t* out_max_bytes)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws, out_max_bytes);
        *out_max_bytes = ws->impl.e_tilde_cache_limit_bytes();
    });
}

int libaoint_gpu_workspace_synchronize(libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws);
        ws->impl.synchronize();
    });
}

int libaoint_gpu_workspace_release(libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ws);
        ws->impl.release();
    });
}

// ---------------------------------------------------------------------------
// Arbitrary-grid 1-electron electrostatic potential (d0..d2)
// ---------------------------------------------------------------------------

int libaoint_gpu_grid_engine_compute(
    const libaoint_grid_engine_t* eng, const libaoint_shell_t* s1, const libaoint_shell_t* s2,
    size_t ngrids, const double* grids_xyz, double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, s1, s2, ws);
        libaoint::gpu::compute_grid_potential(
            eng->impl, s1->impl, s2->impl,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), ngrids, out, ws->impl);
    });
}

int libaoint_gpu_grid_engine_compute_basis(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis, int i, int j,
    size_t ngrids, const double* grids_xyz, double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::compute_grid_potential(
            eng->impl, basis->impl, i, j,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), ngrids, out, ws->impl);
    });
}

int libaoint_gpu_grid_engine_compute_dual_basis(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* bra_basis, int i,
    const libaoint_basis_t* ket_basis, int j,
    size_t ngrids, const double* grids_xyz, double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, bra_basis, ws);
        const auto& ket_ctx = ket_basis ? ket_basis->impl : bra_basis->impl;
        libaoint::gpu::compute_grid_potential(
            eng->impl, bra_basis->impl, i, ket_ctx, j,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), ngrids, out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_to_grids(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis, const double* D,
    size_t ngrids, const double* grids_xyz, double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_to_grids(
            eng->impl, basis->impl, D,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), ngrids, out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_from_grids(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis,
    size_t ngrids, const double* grids_xyz, const double* weights,
    double* V_out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_from_grids(
            eng->impl, basis->impl,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), weights, ngrids, V_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv1(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis, const double* D,
    size_t ngrids, const double* grids_xyz, const double* weights,
    double* grad_atoms_out, double* grad_grids_out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_deriv1(
            eng->impl, basis->impl, D,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), weights, ngrids,
            grad_atoms_out, grad_grids_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv2(
    const libaoint_grid_engine_t* eng, const libaoint_basis_t* basis, const double* D,
    size_t ngrids, const double* grids_xyz, const double* weights,
    double* hess_atoms_out, double* hess_grids_diag_out, double* hess_atom_grid_out,
    libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::contract_grid_potential_deriv2(
            eng->impl, basis->impl, D,
            validate_grid_points_ptr(ngrids, grids_xyz, caller), weights, ngrids,
            hess_atoms_out, hess_grids_diag_out, ws->impl, hess_atom_grid_out);
    });
}

// ---------------------------------------------------------------------------
// 3-center 1-electron overlap block evaluation & contractions (d0..d2)
// ---------------------------------------------------------------------------

int libaoint_gpu_overlap3c_compute_block(
    const libaoint_overlap3c_engine_t* eng, const libaoint_basis_t* basis,
    int s1_begin, int s1_end, int s2_begin, int s2_end, int s3_begin, int s3_end,
    double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis, ws);
        libaoint::gpu::compute_overlap_3c_block(
            eng->impl, basis->impl,
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, out, ws->impl);
    });
}

int libaoint_gpu_overlap3c_compute_block_multi(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* basis1, int s1_begin, int s1_end,
    const libaoint_basis_t* basis2, int s2_begin, int s2_end,
    const libaoint_basis_t* basis3, int s3_begin, int s3_end,
    double* out, libaoint_gpu_workspace_t* ws)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, basis1, basis2, basis3, ws);
        libaoint::gpu::compute_overlap_3c_block(
            eng->impl,
            basis1->impl, s1_begin, s1_end,
            basis2->impl, s2_begin, s2_end,
            basis3->impl, s3_begin, s3_end, out, ws->impl);
    });
}

int libaoint_gpu_contract_overlap3c_to_aux(
    const libaoint_overlap3c_engine_t* eng, const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis, const double* D, double* s_aux_out,
    libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, aux_basis, ws);
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_to_aux(
            eng->impl, aux_basis->impl, obs_ctx, D, s_aux_out, ws->impl,
            cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_overlap3c_from_aux(
    const libaoint_overlap3c_engine_t* eng, const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis, const double* c_aux, double* V_out,
    libaoint_gpu_workspace_t* ws, double cutoff)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, aux_basis, ws);
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_from_aux(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, V_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_overlap3c_deriv1(
    const libaoint_overlap3c_engine_t* eng, const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis, const double* c_aux, const double* D,
    double* grad_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, aux_basis, ws);
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_deriv1(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, D, grad_out, ws->impl,
            cutoff, unwrap_norms(dnorms));
    });
}

int libaoint_gpu_contract_overlap3c_deriv2(
    const libaoint_overlap3c_engine_t* eng, const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis, const double* c_aux, const double* D,
    double* hess_out, libaoint_gpu_workspace_t* ws, double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, eng, aux_basis, ws);
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_deriv2(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, D, hess_out, ws->impl,
            cutoff, unwrap_norms(dnorms));
    });
}

// ---------------------------------------------------------------------------
// Whole-matrix & shell-slice block Evaluator drivers (host output)
// ---------------------------------------------------------------------------

int libaoint_gpu_evaluator_num_bra_pairs(
    const libaoint_evaluator_t* ev, size_t* out_num_pairs)
{
    const char* const caller = __func__;
    return gpu_guard([&] {
        require_nonnull(caller, ev, out_num_pairs);
        *out_num_pairs = ev->impl.num_bra_pairs();
    });
}

int libaoint_gpu_evaluator_compute_matrix(
    const libaoint_evaluator_t* ev, double* out, libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_matrix(e, out, w);
    });
}

int libaoint_gpu_evaluator_compute_matrix_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_matrix_block(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, w, cutoff);
    });
}

int libaoint_gpu_evaluator_compute1e_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* out, libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute1e_block(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, w);
    });
}

int libaoint_gpu_evaluator_compute1e_compact_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* out, libaoint_gpu_workspace_t* ws)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute1e_compact_block(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, w);
    });
}

int libaoint_gpu_evaluator_compute2c_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end, int ket_sh_begin, int ket_sh_end,
    double* out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute2c_block(
            e, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, w, cutoff);
    });
}

int libaoint_gpu_evaluator_compute3c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end, int s2_begin, int s2_end, int s3_begin, int s3_end,
    double* out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute3c_block(
            e, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, out, w, cutoff);
    });
}

int libaoint_gpu_evaluator_compute4c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end, int s2_begin, int s2_end,
    int s3_begin, int s3_end, int s4_begin, int s4_end,
    double* out, libaoint_gpu_workspace_t* ws, double cutoff)
{
    return guard_ev_ws(__func__, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute4c_block(
            e, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
            out, w, cutoff);
    });
}


// ---------------------------------------------------------------------------
// 1-electron (x_x) and 2-center DF (xs_xs) nuclear derivative contractions
// ---------------------------------------------------------------------------

int libaoint_gpu_contract_1body_deriv1(
    const libaoint_evaluator_t* ev, const double* D, double* grad_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_1body_deriv1(
            e, D, grad_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_contract_1body_deriv2(
    const libaoint_evaluator_t* ev, const double* D, double* hess_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::contract_1body_deriv2(
            e, D, hess_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}


// ---------------------------------------------------------------------------
// 1st nuclear derivative skeleton AO matrices & DF CPHF / MO derivative drivers
// ---------------------------------------------------------------------------

int libaoint_gpu_compute_1body_deriv1_matrices(
    const libaoint_evaluator_t* ev, double* deriv_matrices_out,
    libaoint_gpu_workspace_t* ws, size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_1body_deriv1_matrices(
            e, deriv_matrices_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}

int libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
    const libaoint_evaluator_t* ev, size_t coord_begin, size_t coord_end,
    double* deriv_matrices_out, libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms, const int* charge_atoms)
{
    const char* const caller = __func__;
    return guard_ev_ws(caller, ev, ws, [&](const auto& e, auto& w) {
        libaoint::gpu::compute_1body_deriv1_matrices_coord_range(
            e, coord_begin, coord_end, deriv_matrices_out, w,
            validate_c_charge_atoms(e, ncharge_atoms, charge_atoms, caller));
    });
}


}  // extern "C"
