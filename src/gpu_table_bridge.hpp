// SPDX-License-Identifier: Apache-2.0
//
// Pure C++17 POD table layouts and read-only view bridge from `libaoint` to
// `libaoint_gpu` (`libaoint::gpu`). Kept free of C++20 concepts, `<span>`, and
// host SIMD intrinsics (`<immintrin.h>`) so `nvcc` / Clang CUDA can include
// this header directly in `.cu` device translation units.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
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

// Binary-identical C++17 POD mirror of `libaoint::engine::KernelKind`.
enum class GpuKernelKind {
    coulomb,           // 1 / r
    erf_coulomb,       // erf(omega r) / r
    gaussian,          // exp(-gamma r^2)
    gaussian_coulomb,  // exp(-gamma r^2) / r
    r2_gaussian,       // r^2 exp(-gamma r^2)
    delta,             // delta(r), 3D Dirac delta
    r12,               // r
    yukawa,            // exp(-zeta r) / r
    slater,            // exp(-zeta r)
};

// Binary-identical C++17 POD mirror of `libaoint::engine::KernelTerm`.
struct GpuKernelTerm {
    GpuKernelKind kind = GpuKernelKind::coulomb;
    double coef = 1.0;
    double param = 0.0;
};

// Binary-identical C++17 POD mirror of `libaoint::engine::PureCsrMatrix`
// (verified via compile-time `static_assert` in `src/gpu_table_bridge.cpp`).
struct GpuPureCsrMatrix {
    static constexpr int kGeneralMaxL = 8;
    static constexpr int kMaxNnz = 256;
    int dim_in = 1;
    int dim_out = 1;
    int g_stride = 4;
    int nnz = 0;
    std::array<int, 2 * kGeneralMaxL + 3> row_ptr{};
    std::array<int, kMaxNnz> cols{};
    std::array<double, kMaxNnz> vals{};
    alignas(32) std::array<double, ((kGeneralMaxL + 1) * (kGeneralMaxL + 2) / 2) *
                                       (((2 * kGeneralMaxL + 1) + 3) & ~3)>
        mat_T{};
};

// Binary-identical C++17 POD mirror of `libaoint::engine::FusedTransformTables`.
struct GpuFusedTransformTables {
    static constexpr int kMaxL = 8;
    static constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;  // 45

    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_idx{};
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_axis{};
    std::array<std::array<std::array<int, 3>, kMaxCart>, kMaxL + 1> shift_col{};

    std::array<GpuPureCsrMatrix, kMaxL + 1> csr_std{};
    std::array<GpuPureCsrMatrix, kMaxL + 1> csr_gauss{};
    std::array<GpuPureCsrMatrix, kMaxL + 1> csr_std_over_corr{};
    std::array<GpuPureCsrMatrix, kMaxL + 1> csr_gauss_over_corr{};
    std::array<std::array<double, kMaxCart>, kMaxL + 1> corr{};
    std::array<std::array<double, kMaxCart>, kMaxL + 1> inv_corr{};
};

// Binary-identical C++17 POD mirror of `libaoint::engine::TetrahedralHermiteTables<12, true>`.
struct GpuHermiteTables12 {
    static constexpr int kMaxOrder = 12;
    static constexpr int kMaxTerms = (kMaxOrder + 1) * (kMaxOrder + 2) * (kMaxOrder + 3) / 6;  // 455

    std::array<short, kMaxTerms> lower1{};
    std::array<short, kMaxTerms> lower2{};
    std::array<unsigned char, kMaxTerms> axis{};
    std::array<double, kMaxTerms> coef{};
    short index[kMaxOrder + 1][kMaxOrder + 1][kMaxOrder + 1]{};
    short shift1[3][kMaxTerms]{};
    short shift2[6][kMaxTerms]{};
};

// Binary-identical C++17 POD mirror of `libaoint::engine::TetrahedralHermiteTables<24, true>`
// covering all 2c, 3c, and 4c general two-body Hermite recurrences (`L <= 24`).
struct GpuHermiteTables24 {
    static constexpr int kMaxOrder = 24;
    static constexpr int kMaxTerms = (kMaxOrder + 1) * (kMaxOrder + 2) * (kMaxOrder + 3) / 6;  // 2925

    std::array<short, kMaxTerms> lower1{};
    std::array<short, kMaxTerms> lower2{};
    std::array<unsigned char, kMaxTerms> axis{};
    std::array<double, kMaxTerms> coef{};
    short index[kMaxOrder + 1][kMaxOrder + 1][kMaxOrder + 1]{};
    short shift1[3][kMaxTerms]{};
    short shift2[6][kMaxTerms]{};
};

// Real spherical multipole projection CSR table up to hexadecapole order 4
// (25 Racah-normalized spherical operators from 35 Cartesian moments;
// Perez-Jorda & Yang, 1996, matching `src/engine/one_electron.cpp`).
struct GpuSpheMultipoleCsr {
    std::array<int, 26> row_ptr{};
    std::array<int, 128> moment{};
    std::array<double, 128> coef{};
};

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

    // FusedTransformTables POD (`src/engine/axis_transform.hpp`)
    const GpuFusedTransformTables* fused_transform_tables = nullptr;
    std::size_t fused_transform_bytes = 0;

    // TetrahedralHermiteTables<12, true> POD (`src/engine/hermite.hpp`)
    const GpuHermiteTables12* hermite_tables_12 = nullptr;
    std::size_t hermite_tables_12_bytes = 0;

    // Spherical multipole Racah projection CSR (`src/engine/one_electron.cpp`)
    const GpuSpheMultipoleCsr* sphe_multipole_csr = nullptr;
    std::size_t sphe_multipole_csr_bytes = 0;

    // TetrahedralHermiteTables<24, true> POD (`src/engine/hermite.hpp`)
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

// Extracts baked general two-body `GpuKernelTerm`s (`delta`, `cgtg`,
// `cgtg_x_coulomb`, `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`) from
// `ev`, returning `false` for one-body or RSH Coulomb-family evaluators.
LIBAOINT_GPU_BRIDGE_API bool try_get_two_body_kernel_terms(
    const Evaluator& ev,
    const GpuKernelTerm*& terms_out,
    std::size_t& nterms_out,
    bool& is_definite_sign_out);

// Builds an auto-screening `SchwarzBounds` matching `ev`'s definite-sign
// two-body operator (RSH Coulomb-family or general two-body) and conventions
// (returns `nullptr` if `ev` is indefinite or exceeds `max_deriv_order`
// angular-momentum limits).
LIBAOINT_GPU_BRIDGE_API std::unique_ptr<SchwarzBounds> try_make_evaluator_schwarz_bounds(
    const Evaluator& ev,
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    int max_deriv_order);

}  // namespace libaoint::detail
