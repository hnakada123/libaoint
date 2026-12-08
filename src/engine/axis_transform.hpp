// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fused 1-axis and 4-axis tensor transformations for rotated->global Cartesian
// rotation, per-component normalization conversion, and Cartesian->solid
// harmonic projection. Shared across PH+MD, Direct Rys, Rys+HRR, DF 2-center,
// Wigner SO(3), and 1-electron integrals.

#include "engine_types.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace libaoint::engine {

struct PureSparseEntry {
    int row;
    int col;
    double coef;
};

struct PureCsrMatrix {
    static constexpr int kMaxNnz = 256;
    int dim_in = 1;
    int dim_out = 1;
    int g_stride = 4;
    int nnz = 0;
    std::array<int, 2 * kGeneralMaxL + 3> row_ptr{};
    std::array<int, kMaxNnz> cols{};
    std::array<double, kMaxNnz> vals{};
    // Pre-transposed 32-byte-aligned dense matrix [dim_in x g_stride] for
    // register-resident AVX2 `inner == 1` contraction without runtime transpose
    // or cross-lane permutes.
    alignas(32) std::array<double, ((kGeneralMaxL + 1) * (kGeneralMaxL + 2) / 2) *
                                       (((2 * kGeneralMaxL + 1) + 3) & ~3)>
        mat_T{};
};

struct FusedTransformTables {
    static constexpr int kMaxL = kGeneralMaxL;
    static constexpr int kMaxCart = (kMaxL + 1) * (kMaxL + 2) / 2;  // 45 for l=8
    static constexpr int kMaxCartPadded = (kMaxCart + 3) & ~3;      // 48 for l=8

    // Stepwise recurrence D_raw(l) from D_raw(l-1) for l = 2..kMaxL.
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_idx{};
    std::array<std::array<int, kMaxCart>, kMaxL + 1> parent_axis{};
    std::array<std::array<std::array<int, 3>, kMaxCart>, kMaxL + 1> shift_col{};

    // Solid harmonic matrices (row-major (2l+1) x ncart(l)) and sparse nonzeros.
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_std;
    std::array<std::vector<PureSparseEntry>, kMaxL + 1> sparse_gauss;
    std::array<PureCsrMatrix, kMaxL + 1> csr_std;
    std::array<PureCsrMatrix, kMaxL + 1> csr_gauss;
    std::array<PureCsrMatrix, kMaxL + 1> csr_std_over_corr;
    std::array<PureCsrMatrix, kMaxL + 1> csr_gauss_over_corr;
    std::array<std::vector<double>, kMaxL + 1> dense_std;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std_over_corr;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss_over_corr;
    std::array<std::vector<double>, kMaxL + 1> corr;
    std::array<std::vector<double>, kMaxL + 1> inv_corr;
};

const FusedTransformTables& fused_transform_tables();

// Warm thread-local L1D work buffers dedicated to 4-axis tensor transforms.
inline constexpr int kAxisTransformHotSize = 2160;  // fits up to (fd|dd) Cartesian size without heap fallback

struct AxisTransformWork {
    alignas(64) double step_a[kAxisTransformHotSize];
    alignas(64) double step_b[kAxisTransformHotSize];
    alignas(32) double mat_T_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCartPadded];
    double d_raw_hi[FusedTransformTables::kMaxL + 1]
                   [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double mat_buf_hi[4][FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double scaled_op_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
};

AxisTransformWork& axis_transform_work() noexcept;

struct FusedAxisStep {
    enum class Kind : std::uint8_t { identity, diag, matrix, sparse_csr };
    Kind kind = Kind::identity;
    int dim_in = 1;
    int dim_out = 1;
    const double* ptr = nullptr;
    const PureCsrMatrix* csr = nullptr;
};

// Build raw geometric Cartesian rotation matrices D_raw[l] (ncart(l) x ncart(l),
// without per-component `corr` factors) for 1 <= l <= max_l.
void build_d_raw_matrices_ptrs(
    const double rot[3][3],
    int max_l,
    bool need_1,
    bool need_2,
    double* const d_raw[]) noexcept;

void build_d_raw_matrices(
    const double rot[3][3],
    int max_l,
    double d_raw[FusedTransformTables::kMaxL + 1]
                [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart]) noexcept;

// Rectangular 1-axis contraction:
//   dst[o, g, idx] = sum_{r=0}^{dim_in-1} mat[g * dim_in + r] * src[o, r, idx]
// `src` and `dst` must not alias.
void contract_axis_rect(
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int dim_in,
    int dim_out,
    int inner,
    const double* __restrict__ mat) noexcept;

// Sparse Cartesian (x^l-normalized) -> standard solid-harmonic 1-axis projection.
void project_axis_sparse_cart2pure(
    int l,
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner) noexcept;

void execute_4axis_steps(
    const std::array<FusedAxisStep, 4>& steps_in,
    double prescale,
    const double* src,
    double* dst);

void apply_global_xl_transform_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst);

void apply_global_xl_transform_batch_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    int batch_count,
    double prescale,
    const double* src,
    double* dst);

// Batched 2-axis global x^l-Cartesian -> output-mode transform over a tensor
// of shape [batch_outer, ncart(la), ncart(lb), batch_inner].
void apply_global_xl_pair_batch_to_modes(
    int la, int lb,
    ShellAxisMode mode_a, ShellAxisMode mode_b,
    int batch_outer,
    int batch_inner,
    double prescale,
    const double* src,
    double* dst);

void apply_ph_transform_to_modes(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* rotated,
    double* dst);

// Same as `apply_ph_transform_to_modes`, reusing prebuilt `d_raw` matrices
// (or identity fast path when `is_identity_rot` is true).
void apply_ph_transform_precomputed(
    bool is_identity_rot,
    const double* const d_raw[],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* rotated,
    double* dst);

void convert_uniform_cart_quartet_to_modes(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* src,
    double* dst);

void transform_uniform_cart_single_axis(
    const double* src,
    double* dst,
    int outer,
    int l,
    int inner,
    ShellAxisMode mode,
    double prescale);

// Transform a 2-shell (1-electron) uniform-Cartesian block [ncart(la) x ncart(lb)]
// into the requested per-shell output modes with multiplicative `prescale`.
void transform_uniform_cart_pair_to_modes(
    int la, int lb,
    ShellAxisMode mode_a, ShellAxisMode mode_b,
    double prescale,
    const double* src,
    double* dst);

// Batched 2-shell uniform-Cartesian transform over `nsets` contiguous blocks
// of shape [nsets, ncart(la), ncart(lb)] -> [nsets, dim_a, dim_b].
void transform_uniform_cart_pair_batch_to_modes(
    int la, int lb,
    ShellAxisMode mode_a, ShellAxisMode mode_b,
    int nsets,
    double prescale,
    const double* src,
    double* dst);

}  // namespace libaoint::engine
