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

const char* libaoint_gpu_last_error(void)
{
    return gpu_last_error_cstr();
}

int libaoint_gpu_is_available(void)
{
    return libaoint::gpu::is_available() ? 1 : 0;
}

int libaoint_gpu_device_count(void)
{
    return libaoint::gpu::device_count();
}

libaoint_gpu_workspace_t* libaoint_gpu_workspace_create(
    int device_id,
    int fallback_policy)
{
    libaoint_gpu_workspace_t* result = nullptr;
    const int status = gpu_guard([&] {
        const auto pol = parse_gpu_fallback_policy(
            fallback_policy, "libaoint_gpu_workspace_create");
        libaoint::gpu::Workspace ws(device_id, pol);
        result = new libaoint_gpu_workspace(std::move(ws));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_gpu_workspace_t* libaoint_gpu_workspace_create_with_stream(
    int device_id,
    void* cuda_stream,
    int fallback_policy)
{
    libaoint_gpu_workspace_t* result = nullptr;
    const int status = gpu_guard([&] {
        const auto pol = parse_gpu_fallback_policy(
            fallback_policy, "libaoint_gpu_workspace_create_with_stream");
        libaoint::gpu::Workspace ws =
            libaoint::gpu::Workspace::from_cuda_stream(device_id, cuda_stream, pol);
        result = new libaoint_gpu_workspace(std::move(ws));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_gpu_workspace_destroy(libaoint_gpu_workspace_t* ws)
{
    delete ws;
}

int libaoint_gpu_workspace_device_id(
    const libaoint_gpu_workspace_t* ws,
    int* out_device_id)
{
    return gpu_guard([&] {
        if (!ws || !out_device_id) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_device_id: null argument");
        }
        *out_device_id = ws->impl.device_id();
    });
}

int libaoint_gpu_workspace_cuda_stream(
    const libaoint_gpu_workspace_t* ws,
    void** out_cuda_stream)
{
    return gpu_guard([&] {
        if (!ws || !out_cuda_stream) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_cuda_stream: null argument");
        }
        *out_cuda_stream = ws->impl.cuda_stream();
    });
}

int libaoint_gpu_workspace_set_fallback_policy(
    libaoint_gpu_workspace_t* ws,
    int fallback_policy)
{
    return gpu_guard([&] {
        if (!ws) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_set_fallback_policy: null argument");
        }
        const auto pol = parse_gpu_fallback_policy(
            fallback_policy, "libaoint_gpu_workspace_set_fallback_policy");
        ws->impl.set_fallback_policy(pol);
    });
}

int libaoint_gpu_workspace_fallback_policy(
    const libaoint_gpu_workspace_t* ws,
    int* out_fallback_policy)
{
    return gpu_guard([&] {
        if (!ws || !out_fallback_policy) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_fallback_policy: null argument");
        }
        *out_fallback_policy = static_cast<int>(ws->impl.fallback_policy());
    });
}

int libaoint_gpu_workspace_synchronize(libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ws) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_synchronize: null argument");
        }
        ws->impl.synchronize();
    });
}

int libaoint_gpu_workspace_release(libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ws) {
            throw std::invalid_argument(
                "libaoint_gpu_workspace_release: null argument");
        }
        ws->impl.release();
    });
}

int libaoint_gpu_grid_engine_compute(
    const libaoint_grid_engine_t* eng,
    const libaoint_shell_t* s1,
    const libaoint_shell_t* s2,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !s1 || !s2 || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_grid_engine_compute: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_grid_engine_compute");
        libaoint::gpu::compute_grid_potential(
            eng->impl, s1->impl, s2->impl, grid_pts, ngrids, out, ws->impl);
    });
}

int libaoint_gpu_grid_engine_compute_basis(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    int i,
    int j,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_grid_engine_compute_basis: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_grid_engine_compute_basis");
        libaoint::gpu::compute_grid_potential(
            eng->impl, basis->impl, i, j, grid_pts, ngrids, out, ws->impl);
    });
}

int libaoint_gpu_grid_engine_compute_dual_basis(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* bra_basis,
    int i,
    const libaoint_basis_t* ket_basis,
    int j,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !bra_basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_grid_engine_compute_dual_basis: null argument");
        }
        const auto& ket_ctx = ket_basis ? ket_basis->impl : bra_basis->impl;
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_grid_engine_compute_dual_basis");
        libaoint::gpu::compute_grid_potential(
            eng->impl, bra_basis->impl, i, ket_ctx, j, grid_pts, ngrids, out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_to_grids(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_grid_potential_to_grids: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_contract_grid_potential_to_grids");
        libaoint::gpu::contract_grid_potential_to_grids(
            eng->impl, basis->impl, D, grid_pts, ngrids, out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_from_grids(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* V_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_grid_potential_from_grids: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_contract_grid_potential_from_grids");
        libaoint::gpu::contract_grid_potential_from_grids(
            eng->impl, basis->impl, grid_pts, weights, ngrids, V_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv1(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* grad_atoms_out,
    double* grad_grids_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_grid_potential_deriv1: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_contract_grid_potential_deriv1");
        libaoint::gpu::contract_grid_potential_deriv1(
            eng->impl, basis->impl, D, grid_pts, weights, ngrids,
            grad_atoms_out, grad_grids_out, ws->impl);
    });
}

int libaoint_gpu_contract_grid_potential_deriv2(
    const libaoint_grid_engine_t* eng,
    const libaoint_basis_t* basis,
    const double* D,
    size_t ngrids,
    const double* grids_xyz,
    const double* weights,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    double* hess_atom_grid_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_grid_potential_deriv2: null argument");
        }
        const auto* grid_pts = validate_grid_points_ptr(
            ngrids, grids_xyz, "libaoint_gpu_contract_grid_potential_deriv2");
        libaoint::gpu::contract_grid_potential_deriv2(
            eng->impl, basis->impl, D, grid_pts, weights, ngrids,
            hess_atoms_out, hess_grids_diag_out, ws->impl, hess_atom_grid_out);
    });
}

int libaoint_gpu_overlap3c_compute_block(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* basis,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_overlap3c_compute_block: null argument");
        }
        libaoint::gpu::compute_overlap_3c_block(
            eng->impl, basis->impl,
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            out, ws->impl);
    });
}

int libaoint_gpu_overlap3c_compute_block_multi(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* basis1, int s1_begin, int s1_end,
    const libaoint_basis_t* basis2, int s2_begin, int s2_end,
    const libaoint_basis_t* basis3, int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!eng || !basis1 || !basis2 || !basis3 || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_overlap3c_compute_block_multi: null argument");
        }
        libaoint::gpu::compute_overlap_3c_block(
            eng->impl,
            basis1->impl, s1_begin, s1_end,
            basis2->impl, s2_begin, s2_end,
            basis3->impl, s3_begin, s3_end,
            out, ws->impl);
    });
}

int libaoint_gpu_contract_overlap3c_to_aux(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* D,
    double* s_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!eng || !aux_basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_overlap3c_to_aux: null argument");
        }
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_to_aux(
            eng->impl, aux_basis->impl, obs_ctx, D, s_aux_out, ws->impl,
            cutoff, dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_overlap3c_from_aux(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    double* V_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!eng || !aux_basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_overlap3c_from_aux: null argument");
        }
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_from_aux(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, V_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_overlap3c_deriv1(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!eng || !aux_basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_overlap3c_deriv1: null argument");
        }
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_deriv1(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, D, grad_out, ws->impl,
            cutoff, dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_overlap3c_deriv2(
    const libaoint_overlap3c_engine_t* eng,
    const libaoint_basis_t* aux_basis,
    const libaoint_basis_t* obs_basis,
    const double* c_aux,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!eng || !aux_basis || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_overlap3c_deriv2: null argument");
        }
        const auto& obs_ctx = obs_basis ? obs_basis->impl : aux_basis->impl;
        libaoint::gpu::contract_overlap_3c_deriv2(
            eng->impl, aux_basis->impl, obs_ctx, c_aux, D, hess_out, ws->impl,
            cutoff, dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_evaluator_num_bra_pairs(
    const libaoint_evaluator_t* ev,
    size_t* out_num_pairs)
{
    return gpu_guard([&] {
        if (!ev || !out_num_pairs) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_num_bra_pairs: null argument");
        }
        *out_num_pairs = ev->impl.num_bra_pairs();
    });
}

int libaoint_gpu_evaluator_compute_matrix(
    const libaoint_evaluator_t* ev,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute_matrix: null argument");
        }
        libaoint::gpu::compute_matrix(ev->impl, out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute_matrix_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute_matrix_block: null argument");
        }
        libaoint::gpu::compute_matrix_block(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            out, ws->impl, cutoff);
    });
}

int libaoint_gpu_evaluator_compute1e_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute1e_block: null argument");
        }
        libaoint::gpu::compute1e_block(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute1e_compact_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute1e_compact_block: null argument");
        }
        libaoint::gpu::compute1e_compact_block(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute2c_block(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin, int bra_sh_end,
    int ket_sh_begin, int ket_sh_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute2c_block: null argument");
        }
        libaoint::gpu::compute2c_block(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            out, ws->impl, cutoff);
    });
}

int libaoint_gpu_evaluator_compute3c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute3c_block: null argument");
        }
        libaoint::gpu::compute3c_block(
            ev->impl,
            s1_begin, s1_end,
            s2_begin, s2_end,
            s3_begin, s3_end,
            out, ws->impl, cutoff);
    });
}

libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create(
    const libaoint_basis_t* basis,
    const double* D)
{
    libaoint_shell_block_norms_t* result = nullptr;
    const int status = gpu_guard([&] {
        if (!basis) {
            throw std::invalid_argument(
                "libaoint_gpu_shell_block_norms_create: null basis");
        }
        if (basis->impl.nbf() > 0 && D == nullptr) {
            throw std::invalid_argument(
                "libaoint_gpu_shell_block_norms_create: D must not be null when nbf > 0");
        }
        libaoint::ShellBlockNorms norms =
            libaoint::compute_shell_block_norms(basis->impl, D);
        result = new libaoint_shell_block_norms(std::move(norms));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

libaoint_shell_block_norms_t* libaoint_gpu_shell_block_norms_create_batch(
    const libaoint_basis_t* basis,
    size_t ndens,
    const double* D_batch)
{
    libaoint_shell_block_norms_t* result = nullptr;
    const int status = gpu_guard([&] {
        if (!basis) {
            throw std::invalid_argument(
                "libaoint_gpu_shell_block_norms_create_batch: null basis");
        }
        libaoint::ShellBlockNorms norms =
            libaoint::gpu::compute_batch_shell_block_norms(basis->impl, ndens, D_batch);
        result = new libaoint_shell_block_norms(std::move(norms));
    });
    return status == LIBAOINT_OK ? result : nullptr;
}

void libaoint_gpu_shell_block_norms_destroy(
    libaoint_shell_block_norms_t* norms)
{
    delete norms;
}

int libaoint_gpu_contract_fock(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J,
    double* K,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock: null argument");
        }
        libaoint::gpu::contract_fock(
            ev->impl, D, J, K, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_range: null argument");
        }
        libaoint::gpu::contract_fock_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            D, J, K, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_batch: null argument");
        }
        libaoint::gpu::contract_fock_batch(
            ev->impl, ndens, D_batch, J_batch, K_batch, ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_batch_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_batch_range: null argument");
        }
        libaoint::gpu::contract_fock_batch_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            ndens, D_batch, J_batch, K_batch, ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv1: null argument");
        }
        libaoint::gpu::contract_2body_deriv1(
            ev->impl, D, grad_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv1_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv1_range: null argument");
        }
        libaoint::gpu::contract_2body_deriv1_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            D, grad_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv2: null argument");
        }
        libaoint::gpu::contract_2body_deriv2(
            ev->impl, D, hess_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv2_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv2_range: null argument");
        }
        libaoint::gpu::contract_2body_deriv2_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            D, hess_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv1_uhf(
    const libaoint_evaluator_t* ev,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv1_uhf: null argument");
        }
        libaoint::gpu::contract_2body_deriv1_uhf(
            ev->impl, D_alpha, D_beta, grad_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms_alpha ? &dnorms_alpha->impl : nullptr,
            dnorms_beta ? &dnorms_beta->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv1_uhf_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv1_uhf_range: null argument");
        }
        libaoint::gpu::contract_2body_deriv1_uhf_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            D_alpha, D_beta, grad_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms_alpha ? &dnorms_alpha->impl : nullptr,
            dnorms_beta ? &dnorms_beta->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv2_uhf(
    const libaoint_evaluator_t* ev,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv2_uhf: null argument");
        }
        libaoint::gpu::contract_2body_deriv2_uhf(
            ev->impl, D_alpha, D_beta, hess_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms_alpha ? &dnorms_alpha->impl : nullptr,
            dnorms_beta ? &dnorms_beta->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv2_uhf_range(
    const libaoint_evaluator_t* ev,
    size_t bra_pair_begin,
    size_t bra_pair_end,
    const double* D_alpha,
    const double* D_beta,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_alpha,
    const libaoint_shell_block_norms_t* dnorms_beta)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv2_uhf_range: null argument");
        }
        libaoint::gpu::contract_2body_deriv2_uhf_range(
            ev->impl, bra_pair_begin, bra_pair_end,
            D_alpha, D_beta, hess_out, ws->impl,
            j_scale, k_scale, cutoff,
            dnorms_alpha ? &dnorms_alpha->impl : nullptr,
            dnorms_beta ? &dnorms_beta->impl : nullptr);
    });
}

int libaoint_gpu_contract_1body_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_1body_deriv1: null argument");
        }
        const int* ca = validate_c_charge_atoms(
            ev->impl, ncharge_atoms, charge_atoms,
            "libaoint_gpu_contract_1body_deriv1");
        libaoint::gpu::contract_1body_deriv1(
            ev->impl, D, grad_out, ws->impl, ca);
    });
}

int libaoint_gpu_contract_1body_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_1body_deriv2: null argument");
        }
        const int* ca = validate_c_charge_atoms(
            ev->impl, ncharge_atoms, charge_atoms,
            "libaoint_gpu_contract_1body_deriv2");
        libaoint::gpu::contract_1body_deriv2(
            ev->impl, D, hess_out, ws->impl, ca);
    });
}

int libaoint_gpu_contract_2c_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D_aux,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2c_deriv1: null argument");
        }
        libaoint::gpu::contract_2c_deriv1(
            ev->impl, D_aux, grad_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2c_deriv2(
    const libaoint_evaluator_t* ev,
    const double* D_aux,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2c_deriv2: null argument");
        }
        libaoint::gpu::contract_2c_deriv2(
            ev->impl, D_aux, hess_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_to_aux(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* v_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_to_aux: null argument");
        }
        libaoint::gpu::contract_3c_to_aux(
            ev->impl, D, v_aux_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_from_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* J_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_from_aux: null argument");
        }
        libaoint::gpu::contract_3c_from_aux(
            ev->impl, c_aux, J_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv1: null argument");
        }
        libaoint::gpu::contract_3c_deriv1(
            ev->impl, c_aux, D, grad_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_deriv2(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv2: null argument");
        }
        libaoint::gpu::contract_3c_deriv2(
            ev->impl, c_aux, D, hess_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_to_aux_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* v_aux_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_to_aux_batch: null argument");
        }
        libaoint::gpu::contract_3c_to_aux_batch(
            ev->impl, ndens, D_batch, v_aux_batch_out, ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_from_aux_batch(
    const libaoint_evaluator_t* ev,
    size_t nvecs,
    const double* c_aux_batch,
    double* J_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_from_aux_batch: null argument");
        }
        libaoint::gpu::contract_3c_from_aux_batch(
            ev->impl, nvecs, c_aux_batch, J_batch_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform(
    const libaoint_evaluator_t* ev,
    const double* C_mo,
    size_t nmo,
    double* B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_half_transform: null argument");
        }
        libaoint::gpu::contract_3c_half_transform(
            ev->impl, C_mo, nmo, B_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo,
    size_t nmo,
    double* B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_half_transform_aux_range: null argument");
        }
        libaoint::gpu::contract_3c_half_transform_aux_range(
            ev->impl, aux_sh_begin, aux_sh_end, C_mo, nmo, B_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_transform: null argument");
        }
        libaoint::gpu::contract_3c_mo_transform(
            ev->impl, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_transform_aux_range: null argument");
        }
        libaoint::gpu::contract_3c_mo_transform_aux_range(
            ev->impl, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange(
            ev->impl, metric_inv_aux, C_mo, nmo, K_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_batch(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    size_t nsets,
    const double* const* C_mo_sets,
    const size_t* nmo_per_set,
    double* K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_batch: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange_batch(
            ev->impl, metric_inv_aux, nsets, C_mo_sets, nmo_per_set,
            K_batch_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_compute_1body_deriv1_matrices(
    const libaoint_evaluator_t* ev,
    double* deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_1body_deriv1_matrices: null argument");
        }
        const int* ca = validate_c_charge_atoms(
            ev->impl, ncharge_atoms, charge_atoms,
            "libaoint_gpu_compute_1body_deriv1_matrices");
        libaoint::gpu::compute_1body_deriv1_matrices(
            ev->impl, deriv_matrices_out, ws->impl, ca);
    });
}

int libaoint_gpu_compute_1body_deriv1_matrices_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    double* deriv_matrices_out,
    libaoint_gpu_workspace_t* ws,
    size_t ncharge_atoms,
    const int* charge_atoms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_1body_deriv1_matrices_coord_range: null argument");
        }
        const int* ca = validate_c_charge_atoms(
            ev->impl, ncharge_atoms, charge_atoms,
            "libaoint_gpu_compute_1body_deriv1_matrices_coord_range");
        libaoint::gpu::compute_1body_deriv1_matrices_coord_range(
            ev->impl, coord_begin, coord_end, deriv_matrices_out, ws->impl, ca);
    });
}

int libaoint_gpu_contract_fock_deriv1(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_deriv1: null argument");
        }
        libaoint::gpu::contract_fock_deriv1(
            ev->impl, D, J_deriv_out, K_deriv_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_deriv1_coord_range: null argument");
        }
        libaoint::gpu::contract_fock_deriv1_coord_range(
            ev->impl, coord_begin, coord_end,
            D, J_deriv_out, K_deriv_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_deriv1_batch(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_deriv1_batch: null argument");
        }
        libaoint::gpu::contract_fock_deriv1_batch(
            ev->impl, ndens, D_batch, J_deriv_batch_out, K_deriv_batch_out,
            ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_deriv1_batch_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_deriv1_batch_coord_range: null argument");
        }
        libaoint::gpu::contract_fock_deriv1_batch_coord_range(
            ev->impl, coord_begin, coord_end,
            ndens, D_batch, J_deriv_batch_out, K_deriv_batch_out,
            ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_2c_deriv1_to_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2c_deriv1_to_aux: null argument");
        }
        libaoint::gpu::contract_2c_deriv1_to_aux(
            ev->impl, c_aux, w_aux_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_2c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2c_deriv1_to_aux_coord_range: null argument");
        }
        libaoint::gpu::contract_2c_deriv1_to_aux_coord_range(
            ev->impl, coord_begin, coord_end,
            c_aux, w_aux_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1_to_aux(
    const libaoint_evaluator_t* ev,
    const double* D,
    double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv1_to_aux: null argument");
        }
        libaoint::gpu::contract_3c_deriv1_to_aux(
            ev->impl, D, v_aux_deriv_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_deriv1_to_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv1_to_aux_coord_range: null argument");
        }
        libaoint::gpu::contract_3c_deriv1_to_aux_coord_range(
            ev->impl, coord_begin, coord_end,
            D, v_aux_deriv_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_deriv1_from_aux(
    const libaoint_evaluator_t* ev,
    const double* c_aux,
    double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv1_from_aux: null argument");
        }
        libaoint::gpu::contract_3c_deriv1_from_aux(
            ev->impl, c_aux, J_3c_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_deriv1_from_aux_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_deriv1_from_aux_coord_range: null argument");
        }
        libaoint::gpu::contract_3c_deriv1_from_aux_coord_range(
            ev->impl, coord_begin, coord_end,
            c_aux, J_3c_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_deriv1: null argument");
        }
        libaoint::gpu::contract_3c_mo_deriv1(
            ev->impl, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            Gamma_mo, grad_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv1_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_deriv1_aux_range: null argument");
        }
        libaoint::gpu::contract_3c_mo_deriv1_aux_range(
            ev->impl, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            Gamma_mo, grad_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv2(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_deriv2: null argument");
        }
        libaoint::gpu::contract_3c_mo_deriv2(
            ev->impl, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            Gamma_mo, hess_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_deriv2_aux_range(
    const libaoint_evaluator_t* ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_deriv2_aux_range: null argument");
        }
        libaoint::gpu::contract_3c_mo_deriv2_aux_range(
            ev->impl, aux_sh_begin, aux_sh_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            Gamma_mo, hess_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_transform_deriv1: null argument");
        }
        libaoint::gpu::contract_3c_mo_transform_deriv1(
            ev->impl, C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            B_mo_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* C_bra_mo,
    size_t nmo_bra,
    const double* C_ket_mo,
    size_t nmo_ket,
    double* B_mo_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_transform_deriv1_coord_range: null argument");
        }
        libaoint::gpu::contract_3c_mo_transform_deriv1_coord_range(
            ev->impl, coord_begin, coord_end,
            C_bra_mo, nmo_bra, C_ket_mo, nmo_ket,
            B_mo_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_mo,
    size_t nmo,
    double* K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_asymmetric: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange_asymmetric(
            ev->impl, metric_inv_aux, C_left_mo, C_right_mo, nmo,
            K_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch(
    const libaoint_evaluator_t* ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    size_t nmo,
    size_t nvecs,
    const double* C_right_batch,
    double* K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch(
            ev->impl, metric_inv_aux, C_left_mo, nmo, nvecs, C_right_batch,
            K_batch_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_deriv1(
    const libaoint_evaluator_t* ev,
    const double* C_mo,
    size_t nmo,
    double* B_half_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_half_transform_deriv1: null argument");
        }
        libaoint::gpu::contract_3c_half_transform_deriv1(
            ev->impl, C_mo, nmo, B_half_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_deriv1_coord_range(
    const libaoint_evaluator_t* ev,
    size_t coord_begin,
    size_t coord_end,
    const double* C_mo,
    size_t nmo,
    double* B_half_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_half_transform_deriv1_coord_range: null argument");
        }
        libaoint::gpu::contract_3c_half_transform_deriv1_coord_range(
            ev->impl, coord_begin, coord_end,
            C_mo, nmo, B_half_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_deriv1(
    const libaoint_evaluator_t* ev_3c_d0,
    const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev_3c_d0 || !ev_3c_d1 || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_deriv1: null argument");
        }
        const libaoint::Evaluator* p_ev2 = ev_2c_d1 ? &ev_2c_d1->impl : nullptr;
        libaoint::gpu::contract_3c_ri_exchange_deriv1(
            ev_3c_d0->impl, ev_3c_d1->impl, p_ev2,
            metric_inv_aux, C_mo, nmo, K_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range(
    const libaoint_evaluator_t* ev_3c_d0,
    const libaoint_evaluator_t* ev_3c_d1,
    const libaoint_evaluator_t* ev_2c_d1,
    size_t coord_begin,
    size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    size_t nmo,
    double* K_deriv_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev_3c_d0 || !ev_3c_d1 || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_deriv1_coord_range: null argument");
        }
        const libaoint::Evaluator* p_ev2 = ev_2c_d1 ? &ev_2c_d1->impl : nullptr;
        libaoint::gpu::contract_3c_ri_exchange_deriv1_coord_range(
            ev_3c_d0->impl, ev_3c_d1->impl, p_ev2,
            coord_begin, coord_end,
            metric_inv_aux, C_mo, nmo, K_deriv_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_evaluator_compute4c_block(
    const libaoint_evaluator_t* ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    int s4_begin, int s4_end,
    double* out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute4c_block: null argument");
        }
        libaoint::gpu::compute4c_block(
            ev->impl,
            s1_begin, s1_end,
            s2_begin, s2_end,
            s3_begin, s3_end,
            s4_begin, s4_end,
            out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_half_transform(
    const libaoint_evaluator_t* ev,
    const double* C_ket1_mo,
    size_t nmo_ket1,
    const double* C_ket2_mo,
    size_t nmo_ket2,
    double* half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_half_transform: null argument");
        }
        libaoint::gpu::contract_4c_half_transform(
            ev->impl, C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
            half_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_half_transform_bra_shell_range(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    size_t nmo_ket1,
    const double* C_ket2_mo,
    size_t nmo_ket2,
    double* half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_half_transform_bra_shell_range: null argument");
        }
        libaoint::gpu::contract_4c_half_transform_bra_shell_range(
            ev->impl, bra_sh_begin, bra_sh_end,
            C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
            half_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform(
    const libaoint_evaluator_t* ev,
    const double* C1_mo,
    size_t nmo_1,
    const double* C2_mo,
    size_t nmo_2,
    const double* C3_mo,
    size_t nmo_3,
    const double* C4_mo,
    size_t nmo_4,
    double* eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_mo_transform: null argument");
        }
        libaoint::gpu::contract_4c_mo_transform(
            ev->impl,
            C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
            eri_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform_bra_mo_range(
    const libaoint_evaluator_t* ev,
    size_t p_begin,
    size_t p_end,
    const double* C1_mo,
    size_t nmo_1,
    const double* C2_mo,
    size_t nmo_2,
    const double* C3_mo,
    size_t nmo_3,
    const double* C4_mo,
    size_t nmo_4,
    double* eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_mo_transform_bra_mo_range: null argument");
        }
        libaoint::gpu::contract_4c_mo_transform_bra_mo_range(
            ev->impl, p_begin, p_end,
            C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
            eri_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_compute_pair_schwarz_norms(
    const libaoint_evaluator_t* ev,
    double* pair_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_pair_schwarz_norms: null argument");
        }
        libaoint::gpu::compute_pair_schwarz_norms(
            ev->impl, pair_norms_out, ws->impl);
    });
}

int libaoint_gpu_compute_aux_schwarz_norms(
    const libaoint_evaluator_t* ev,
    double* aux_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_aux_schwarz_norms: null argument");
        }
        libaoint::gpu::compute_aux_schwarz_norms(
            ev->impl, aux_norms_out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute_matrix_device(
    const libaoint_evaluator_t* ev,
    double* d_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute_matrix_device: null argument");
        }
        libaoint::gpu::compute_matrix_device(ev->impl, d_out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute1e_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute1e_block_device: null argument");
        }
        libaoint::gpu::compute1e_block_device(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            d_out, ws->impl);
    });
}

int libaoint_gpu_evaluator_compute2c_block_device(
    const libaoint_evaluator_t* ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute2c_block_device: null argument");
        }
        libaoint::gpu::compute2c_block_device(
            ev->impl,
            bra_sh_begin, bra_sh_end,
            ket_sh_begin, ket_sh_end,
            d_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_evaluator_compute3c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute3c_block_device: null argument");
        }
        libaoint::gpu::compute3c_block_device(
            ev->impl,
            s1_begin, s1_end,
            s2_begin, s2_end,
            s3_begin, s3_end,
            d_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_evaluator_compute4c_block_device(
    const libaoint_evaluator_t* ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* d_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_evaluator_compute4c_block_device: null argument");
        }
        libaoint::gpu::compute4c_block_device(
            ev->impl,
            s1_begin, s1_end,
            s2_begin, s2_end,
            s3_begin, s3_end,
            s4_begin, s4_end,
            d_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_fock_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_J_out,
    double* d_K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_device: null argument");
        }
        libaoint::gpu::contract_fock_device(
            ev->impl, d_D, d_J_out, d_K_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_fock_batch_device(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* d_D_batch,
    double* d_J_batch_out,
    double* d_K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_fock_batch_device: null argument");
        }
        libaoint::gpu::contract_fock_batch_device(
            ev->impl, ndens, d_D_batch, d_J_batch_out, d_K_batch_out,
            ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv1_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_grad_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv1_device: null argument");
        }
        libaoint::gpu::contract_2body_deriv1_device(
            ev->impl, d_D, d_grad_out, ws->impl, j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_2body_deriv2_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_hess_out,
    libaoint_gpu_workspace_t* ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_2body_deriv2_device: null argument");
        }
        libaoint::gpu::contract_2body_deriv2_device(
            ev->impl, d_D, d_hess_out, ws->impl, j_scale, k_scale, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_to_aux_device(
    const libaoint_evaluator_t* ev,
    const double* d_D,
    double* d_v_aux_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_to_aux_device: null argument");
        }
        libaoint::gpu::contract_3c_to_aux_device(
            ev->impl, d_D, d_v_aux_out, ws->impl, cutoff,
            dnorms ? &dnorms->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_to_aux_batch_device(
    const libaoint_evaluator_t* ev,
    size_t ndens,
    const double* d_D_batch,
    double* d_v_aux_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff,
    const libaoint_shell_block_norms_t* dnorms_envelope)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_to_aux_batch_device: null argument");
        }
        libaoint::gpu::contract_3c_to_aux_batch_device(
            ev->impl, ndens, d_D_batch, d_v_aux_batch_out, ws->impl, cutoff,
            dnorms_envelope ? &dnorms_envelope->impl : nullptr);
    });
}

int libaoint_gpu_contract_3c_from_aux_device(
    const libaoint_evaluator_t* ev,
    const double* d_c_aux,
    double* d_J_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_from_aux_device: null argument");
        }
        libaoint::gpu::contract_3c_from_aux_device(
            ev->impl, d_c_aux, d_J_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_from_aux_batch_device(
    const libaoint_evaluator_t* ev,
    size_t nvecs,
    const double* d_c_aux_batch,
    double* d_J_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_from_aux_batch_device: null argument");
        }
        libaoint::gpu::contract_3c_from_aux_batch_device(
            ev->impl, nvecs, d_c_aux_batch, d_J_batch_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_half_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_mo,
    size_t nmo,
    double* d_B_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_half_transform_device: null argument");
        }
        libaoint::gpu::contract_3c_half_transform_device(
            ev->impl, d_C_mo, nmo, d_B_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_bra_mo,
    size_t nmo_bra,
    const double* d_C_ket_mo,
    size_t nmo_ket,
    double* d_B_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_mo_transform_device: null argument");
        }
        libaoint::gpu::contract_3c_mo_transform_device(
            ev->impl, d_C_bra_mo, nmo_bra, d_C_ket_mo, nmo_ket,
            d_B_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_device(
    const libaoint_evaluator_t* ev,
    const double* d_metric_inv_aux,
    const double* d_C_mo,
    size_t nmo,
    double* d_K_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_device: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange_device(
            ev->impl, d_metric_inv_aux, d_C_mo, nmo, d_K_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device(
    const libaoint_evaluator_t* ev,
    const double* d_metric_inv_aux,
    const double* d_C_left_mo,
    size_t nmo,
    size_t nvecs,
    const double* d_C_right_batch,
    double* d_K_batch_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_3c_ri_exchange_asymmetric_batch_device: null argument");
        }
        libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch_device(
            ev->impl, d_metric_inv_aux, d_C_left_mo, nmo, nvecs,
            d_C_right_batch, d_K_batch_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_half_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C_ket1_mo,
    size_t nmo_ket1,
    const double* d_C_ket2_mo,
    size_t nmo_ket2,
    double* d_half_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_half_transform_device: null argument");
        }
        libaoint::gpu::contract_4c_half_transform_device(
            ev->impl, d_C_ket1_mo, nmo_ket1, d_C_ket2_mo, nmo_ket2,
            d_half_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_contract_4c_mo_transform_device(
    const libaoint_evaluator_t* ev,
    const double* d_C1_mo,
    size_t nmo_1,
    const double* d_C2_mo,
    size_t nmo_2,
    const double* d_C3_mo,
    size_t nmo_3,
    const double* d_C4_mo,
    size_t nmo_4,
    double* d_eri_mo_out,
    libaoint_gpu_workspace_t* ws,
    double cutoff)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_contract_4c_mo_transform_device: null argument");
        }
        libaoint::gpu::contract_4c_mo_transform_device(
            ev->impl,
            d_C1_mo, nmo_1, d_C2_mo, nmo_2, d_C3_mo, nmo_3, d_C4_mo, nmo_4,
            d_eri_mo_out, ws->impl, cutoff);
    });
}

int libaoint_gpu_compute_pair_schwarz_norms_device(
    const libaoint_evaluator_t* ev,
    double* d_pair_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_pair_schwarz_norms_device: null argument");
        }
        libaoint::gpu::compute_pair_schwarz_norms_device(
            ev->impl, d_pair_norms_out, ws->impl);
    });
}

int libaoint_gpu_compute_aux_schwarz_norms_device(
    const libaoint_evaluator_t* ev,
    double* d_aux_norms_out,
    libaoint_gpu_workspace_t* ws)
{
    return gpu_guard([&] {
        if (!ev || !ws) {
            throw std::invalid_argument(
                "libaoint_gpu_compute_aux_schwarz_norms_device: null argument");
        }
        libaoint::gpu::compute_aux_schwarz_norms_device(
            ev->impl, d_aux_norms_out, ws->impl);
    });
}

}  // extern "C"
