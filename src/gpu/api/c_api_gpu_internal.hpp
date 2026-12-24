// SPDX-License-Identifier: Apache-2.0
//
// Internal opaque handle definitions and shared exception/validation helpers
// for the `libaoint_gpu` C ABI translation units (`c_api_gpu*.cpp`).
//
// All helpers and opaque handle structs live under hidden symbol visibility so
// `libaoint_gpu` exports only the public `extern "C"` C ABI symbols and never
// depends on hidden internal symbols of `libaoint` under `BUILD_SHARED_LIBS=ON`.

#pragma once

#include "libaoint/gpu/c_api.h"

#include "c_api_guard.hpp"
#include "c_api_handles.hpp"
#include "libaoint/gpu.hpp"

#include <array>
#include <cstddef>
#include <limits>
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

namespace libaoint::gpu::c_api_detail {

// Single thread-local diagnostic buffer defined in `c_api_gpu.cpp`.
void clear_gpu_last_error() noexcept;
int record_gpu_last_error(int code, const char* msg) noexcept;
const char* gpu_last_error_cstr() noexcept;

template <class Fn>
inline int gpu_guard(Fn&& fn) noexcept
{
    return libaoint::c_api_common::guard_with_extra<
        libaoint::gpu::unsupported_operation,
        LIBAOINT_GPU_ERR_UNSUPPORTED>(
        clear_gpu_last_error, record_gpu_last_error, std::forward<Fn>(fn));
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
inline int guard_ev_ws(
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

inline libaoint::gpu::FallbackPolicy parse_gpu_fallback_policy(
    int policy, const char* caller)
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

inline libaoint::gpu::MemorySpace parse_gpu_memory_space(
    int space, const char* caller)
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

inline libaoint::gpu::IndexRange parse_gpu_index_range(
    const libaoint_gpu_index_range_t& r) noexcept
{
    return r.is_subrange != 0
        ? libaoint::gpu::IndexRange::slice(r.begin, r.end)
        : libaoint::gpu::IndexRange::full();
}

inline const std::array<double, 3>* validate_grid_points_ptr(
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

inline const int* validate_c_charge_atoms(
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

}  // namespace libaoint::gpu::c_api_detail

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC visibility pop
#endif
