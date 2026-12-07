// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fused 1-axis and 4-axis tensor transformations for rotated->global Cartesian
// rotation, per-component normalization conversion, and Cartesian->solid
// harmonic projection. Shared across PH+MD, Direct Rys, Rys+HRR, DF 2-center,
// and the public 1-electron conversion layer.

#include "eri_quartet.hpp"
#include "md_eri_simd.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace gtoint::engine {

struct PureSparseEntry {
    int row;
    int col;
    double coef;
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
    std::array<std::vector<double>, kMaxL + 1> dense_std;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss;
    std::array<std::vector<double>, kMaxL + 1> dense_std_over_corr;
    std::array<std::vector<double>, kMaxL + 1> dense_gauss_over_corr;
    std::array<std::vector<double>, kMaxL + 1> corr;
    std::array<std::vector<double>, kMaxL + 1> inv_corr;
};

const FusedTransformTables& fused_transform_tables();

// Warm thread-local L1D work buffers for PH+MD and 4-axis transformations
// (eliminates large per-call stack frames and stack-clash page probing).
struct PhmdHotWork {
    alignas(64) double rotated[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double rotated2[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double unrot[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_a[kPhmdMaxGeneratedQuartetSize];
    alignas(64) double step_b[kPhmdMaxGeneratedQuartetSize];
    alignas(32) double mat_T_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCartPadded];
    double d_raw_hi[FusedTransformTables::kMaxL + 1]
                   [FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double mat_buf_hi[4][FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
    double scaled_op_hi[FusedTransformTables::kMaxCart * FusedTransformTables::kMaxCart];
};

PhmdHotWork& phmd_hot_work() noexcept;

struct FusedAxisStep {
    enum class Kind : std::uint8_t { identity, diag, matrix };
    Kind kind = Kind::identity;
    int dim_in = 1;
    int dim_out = 1;
    const double* ptr = nullptr;
};

// Build raw geometric Cartesian rotation matrices D_raw[l] (ncart(l) x ncart(l),
// without per-component `corr` factors) for 1 <= l <= max_l.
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

void apply_ph_transform_to_modes(
    const PhRotation& ph,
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

}  // namespace gtoint::engine
