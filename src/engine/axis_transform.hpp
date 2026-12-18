// SPDX-License-Identifier: Apache-2.0

#pragma once

// Fused 1-axis and 4-axis tensor transformations for rotated->global Cartesian
// rotation, per-component normalization conversion, and Cartesian->solid
// harmonic projection. Shared across PH+MD, Direct Rys, Rys+HRR, DF 2-center,
// Wigner SO(3), and 1-electron integrals.

#include "engine_types.hpp"
#include "pod_tables.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::engine {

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

// Sparse Cartesian (x^l-normalized) -> standard solid-harmonic 1-axis projection.
void project_axis_sparse_cart2pure(
    int l,
    const double* __restrict__ src,
    double* __restrict__ dst,
    int outer,
    int inner) noexcept;

FusedAxisStep make_uniform_cart_axis_step(int l, ShellAxisMode mode) noexcept;
FusedAxisStep make_global_xl_axis_step(int l, ShellAxisMode mode) noexcept;

// Generalized N-axis (`Rank` in 1..4) fused tensor transformation over a tensor
// of shape `[batch_count, steps[0].dim_in, ..., steps[Rank - 1].dim_in]`.
template <std::size_t Rank>
void execute_axis_steps(
    const std::array<FusedAxisStep, Rank>& steps_in,
    double prescale,
    const double* src,
    double* dst,
    int batch_count = 1);

void execute_4axis_steps(
    const std::array<FusedAxisStep, 4>& steps_in,
    double prescale,
    const double* src,
    double* dst);

void execute_4axis_steps_batch(
    const std::array<FusedAxisStep, 4>& steps_in,
    int batch_count,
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

void apply_global_xl_3axis_batch_to_modes(
    const std::array<int, 3>& l_arr,
    const std::array<ShellAxisMode, 3>& modes,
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

void apply_ph_transform_batch_to_modes(
    const double rot[3][3],
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& modes,
    int batch_count,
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

}  // namespace libaoint::engine
