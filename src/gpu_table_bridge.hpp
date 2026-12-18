// SPDX-License-Identifier: Apache-2.0
//
// Pure C++17 POD table aliases and read-only view bridge from `libaoint` to
// `libaoint_gpu` (`libaoint::gpu`). Directly shares single-source POD layouts
// from `src/engine/pod_tables.hpp` without mirror struct redefinitions or
// strict-aliasing-violating `reinterpret_cast`s.

#pragma once

#include "engine/pod_tables.hpp"

#include <cstddef>
#include <memory>

#if defined(_WIN32) && defined(LIBAOINT_SHARED_BUILD)
#define LIBAOINT_GPU_BRIDGE_API __declspec(dllexport)
#elif defined(_WIN32) && defined(LIBAOINT_SHARED_CONSUME)
#define LIBAOINT_GPU_BRIDGE_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#define LIBAOINT_GPU_BRIDGE_API __attribute__((visibility("default")))
#else
#define LIBAOINT_GPU_BRIDGE_API
#endif

namespace libaoint {
class BasisContext;
class Evaluator;
class SchwarzBounds;
}  // namespace libaoint

namespace libaoint::detail {

using GpuKernelKind = ::libaoint::engine::KernelKind;
using GpuKernelTerm = ::libaoint::engine::KernelTerm;
using GpuPureCsrMatrix = ::libaoint::engine::PureCsrMatrix;
using GpuFusedTransformTables = ::libaoint::engine::FusedTransformTables;
using GpuHermiteTables12 = ::libaoint::engine::TetrahedralHermiteTables<12, true>;
using GpuHermiteTables24 = ::libaoint::engine::TetrahedralHermiteTables<24, true>;
using GpuSpheMultipoleCsr = ::libaoint::engine::SpheMultipoleCsr;

struct BuiltinGpuTableViews {
    // Boys Chebyshev grid: [320][16][8] doubles
    const double* boys_grid_cheb = nullptr;
    std::size_t boys_grid_doubles = 0;

    // Rys quadrature Chebyshev & Hermite asymptotic tables (N_MAX = 13, M_SUB = 154)
    const int* rys_tmax_table = nullptr;
    const double* rys_r2_hermite = nullptr;
    const double* rys_w_hermite = nullptr;
    std::size_t rys_row_count = 0;  // (N_MAX + 1) * N_MAX = 182

    const int* rys_off_u = nullptr;
    const int* rys_off_w = nullptr;
    std::size_t rys_off_count = 0;  // 182 * 155 = 28210

    const double* rys_dat_u = nullptr;
    std::size_t rys_dat_u_count = 0;
    const double* rys_dat_w = nullptr;
    std::size_t rys_dat_w_count = 0;

    // Shared single-source POD tables (`src/engine/pod_tables.hpp`)
    const GpuFusedTransformTables* fused_transform_tables = nullptr;
    std::size_t fused_transform_bytes = 0;

    const GpuHermiteTables12* hermite_tables_12 = nullptr;
    std::size_t hermite_tables_12_bytes = 0;

    const GpuSpheMultipoleCsr* sphe_multipole_csr = nullptr;
    std::size_t sphe_multipole_csr_bytes = 0;

    const GpuHermiteTables24* hermite_tables_24 = nullptr;
    std::size_t hermite_tables_24_bytes = 0;

    // Yukawa / Slater Chebyshev `erfcx` grid ([128][8]) & asymptotic ([9]) tables
    const double* erfcx_grid_cheb = nullptr;
    std::size_t erfcx_grid_doubles = 0;
    const double* erfcx_asymp_cheb = nullptr;
    std::size_t erfcx_asymp_doubles = 0;

    // 28-point Gauss-Legendre nodes & weights on [0, 1] for Yukawa quadrature
    const double* gl28_x = nullptr;
    const double* gl28_w = nullptr;
    std::size_t gl28_count = 0;
};

LIBAOINT_GPU_BRIDGE_API const BuiltinGpuTableViews& builtin_gpu_table_views();

LIBAOINT_GPU_BRIDGE_API bool try_get_two_body_kernel_terms(
    const Evaluator& ev,
    const GpuKernelTerm*& terms_out,
    std::size_t& nterms_out,
    bool& is_definite_sign_out);

LIBAOINT_GPU_BRIDGE_API std::unique_ptr<SchwarzBounds> try_make_evaluator_schwarz_bounds(
    const Evaluator& ev,
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    int max_deriv_order);

}  // namespace libaoint::detail
