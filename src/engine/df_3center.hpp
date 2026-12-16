// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dedicated 3-centre density-fitting (DF) ERI evaluators:
//   - single-shell McMurchie-Davidson Hermite evaluator `compute_df_3center`
//   - unified auxiliary-range SIMD batch dispatcher `try_compute_df_3center_aux_simd_run_d0`
//     (grouping 2..4 single-primitive auxiliary shells for Direct Rys SIMD batching).

#include "engine_types.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::engine {

// Dedicated 3-centre DF McMurchie-Davidson evaluator for `(P, unit | s_i, s_j)`
// (`p_on_bra == true`, BraKet::xs_xx) and `(s_i, s_j | P, unit)`
// (`p_on_bra == false`, BraKet::xx_xs) at deriv_order == 0.
void compute_df_3center(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_i,
    ShellAxisMode mode_i,
    const md_eri::Shell& s_j,
    ShellAxisMode mode_j,
    bool p_on_bra,
    double* out);

struct Df3cSimdRunResult {
    int next_offset = 0;
    std::size_t evaluated_count = 0;
};

// Attempts to evaluate 2..4 compatible single-primitive auxiliary shells starting
// at `offset` in `[0, count)` (where `pass_flags[offset] != 0`) using 4-lane SIMD
// Direct Rys batching (`compute_df_3center_aux_batch_d0`). Any intermediate
// screened-out shells (`pass_flags[scan] == 0`) sharing the same `(l, mode, 1-prim, center)`
// run are zero-filled in `out_base` and marked `0` in `nonzero_flags` (if non-null).
// If fewer than 2 compatible active shells exist or the Rys batch kernel declines,
// returns `{offset, 0}` without modifying `out_base` at `offset`.
Df3cSimdRunResult try_compute_df_3center_aux_simd_run_d0(
    const QuartetConfig& base_cfg,
    const md_eri::Shell* aux_shells_begin,
    const ShellAxisMode* aux_modes_begin,
    const std::uint8_t* pass_flags,
    const std::size_t* out_offs,
    int offset,
    int count,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* out_base,
    std::uint8_t* nonzero_flags);

}  // namespace libaoint::engine
