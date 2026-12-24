// SPDX-License-Identifier: Apache-2.0
//
// C99-compatible GPU C ABI implementation for `libaoint::gpu` (`libaoint_gpu`).
//
// Compiled as a standard host C++20 translation unit (`.cpp`, free of
// `<cuda_runtime.h>`) with its own thread-local diagnostic buffer so
// `libaoint_gpu` never depends on hidden internal symbols of `libaoint`
// under `BUILD_SHARED_LIBS=ON`.

#include "libaoint/gpu/c_api.h"

#include "c_api_internal.hpp"
#include "libaoint/gpu.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility push(hidden)
#endif

struct libaoint_gpu_workspace {
    libaoint::gpu::Workspace impl;
    explicit libaoint_gpu_workspace(libaoint::gpu::Workspace&& w) noexcept
        : impl(std::move(w))
    {
    }
};

struct libaoint_shell_block_norms {
    libaoint::ShellBlockNorms impl;
    explicit libaoint_shell_block_norms(libaoint::ShellBlockNorms&& n) noexcept
        : impl(std::move(n))
    {
    }
};

namespace {

thread_local std::string g_gpu_last_error;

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

template <class Fn>
int gpu_guard(Fn&& fn) noexcept
{
    try {
        clear_gpu_last_error();
        fn();
        return LIBAOINT_OK;
    } catch (const libaoint::gpu::unsupported_operation& e) {
        return record_gpu_last_error(LIBAOINT_GPU_ERR_UNSUPPORTED, e.what());
    } catch (const libaoint::lmax_exceeded& e) {
        return record_gpu_last_error(LIBAOINT_ERR_LMAX, e.what());
    } catch (const libaoint::bad_params& e) {
        return record_gpu_last_error(LIBAOINT_ERR_BAD_PARAMS, e.what());
    } catch (const std::invalid_argument& e) {
        return record_gpu_last_error(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::out_of_range& e) {
        return record_gpu_last_error(LIBAOINT_ERR_INVALID_ARG, e.what());
    } catch (const std::overflow_error& e) {
        return record_gpu_last_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::length_error& e) {
        return record_gpu_last_error(LIBAOINT_ERR_OVERFLOW, e.what());
    } catch (const std::logic_error& e) {
        return record_gpu_last_error(LIBAOINT_ERR_LOGIC, e.what());
    } catch (const std::bad_alloc& e) {
        return record_gpu_last_error(LIBAOINT_ERR_OOM, e.what());
    } catch (const std::exception& e) {
        return record_gpu_last_error(LIBAOINT_ERR_RUNTIME, e.what());
    } catch (...) {
        return record_gpu_last_error(LIBAOINT_ERR_RUNTIME, "unknown C++ exception");
    }
}

template <typename... Ptrs>
inline void require_nonnull(const char* caller, Ptrs... ptrs)
{
    if ((... || (ptrs == nullptr))) {
        throw std::invalid_argument(std::string(caller) + ": null argument");
    }
}

inline const libaoint::ShellBlockNorms* unwrap_norms(
    const libaoint_shell_block_norms_t* norms) noexcept
{
    return norms ? &norms->impl : nullptr;
}

template <typename Body>
int guard_ev_ws(
    const char* caller,
    const libaoint_evaluator_t* ev,
    libaoint_gpu_workspace_t* ws,
    Body&& body) noexcept
{
    return gpu_guard([&] {
        require_nonnull(caller, ev, ws);
        body(ev->impl, ws->impl);
    });
}

libaoint::gpu::FallbackPolicy parse_gpu_fallback_policy(int policy, const char* caller)
{
    if (policy == LIBAOINT_GPU_FALLBACK_ERROR) {
        return libaoint::gpu::FallbackPolicy::error;
    }
    if (policy == LIBAOINT_GPU_FALLBACK_CPU) {
        return libaoint::gpu::FallbackPolicy::cpu_fallback;
    }
    throw std::invalid_argument(
        std::string(caller) + ": invalid GPU fallback policy code");
}

libaoint::gpu::MemorySpace parse_gpu_memory_space(int space, const char* caller)
{
    if (space == LIBAOINT_GPU_MEM_HOST) {
        return libaoint::gpu::MemorySpace::host;
    }
    if (space == LIBAOINT_GPU_MEM_DEVICE) {
        return libaoint::gpu::MemorySpace::device;
    }
    throw std::invalid_argument(
        std::string(caller) + ": invalid GPU memory space code");
}

libaoint::gpu::IndexRange parse_gpu_index_range(const libaoint_gpu_index_range_t& r) noexcept
{
    return r.is_subrange != 0
        ? libaoint::gpu::IndexRange::slice(r.begin, r.end)
        : libaoint::gpu::IndexRange::full();
}

const std::array<double, 3>* validate_grid_points_ptr(
    size_t ngrids,
    const double* grids_xyz,
    const char* caller)
{
    if (ngrids > 0 && grids_xyz == nullptr) {
        throw std::invalid_argument(
            std::string(caller) + ": grids_xyz must not be null when ngrids > 0");
    }
    if (ngrids > std::numeric_limits<size_t>::max() / 3u) {
        throw std::overflow_error(std::string(caller) + ": size overflow");
    }
    static_assert(sizeof(std::array<double, 3>) == 3 * sizeof(double),
                  "std::array<double, 3> must be tightly packed");
    return reinterpret_cast<const std::array<double, 3>*>(grids_xyz);
}

const int* validate_c_charge_atoms(
    const libaoint::Evaluator& ev,
    size_t ncharge_atoms,
    const int* charge_atoms,
    const char* caller)
{
    if (charge_atoms == nullptr) {
        if (ncharge_atoms != 0) {
            throw std::invalid_argument(
                std::string(caller) +
                ": charge_atoms must not be null when ncharge_atoms > 0");
        }
        return nullptr;
    }
    double f = 0.0, e = 0.0, w = 0.0;
    const libaoint::GaussianCharge* qc = nullptr;
    std::size_t nqc = 0;
    if (ev.try_get_nuclear_params(f, e, w, qc, nqc)) {
        if (ncharge_atoms != nqc) {
            throw std::invalid_argument(
                std::string(caller) +
                ": ncharge_atoms must match Evaluator's configured charge count");
        }
        return charge_atoms;
    }
    if (ncharge_atoms != 0) {
        throw std::invalid_argument(
            std::string(caller) +
            ": ncharge_atoms must be 0 for charge-independent operators");
    }
    return nullptr;
}

}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif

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
