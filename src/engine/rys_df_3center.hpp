// SPDX-License-Identifier: Apache-2.0

#pragma once

// SIMD-batched Direct Rys 3-centre DF `d0` evaluator for `n_aux` (`2..4`)
// single-primitive auxiliary shells sharing the same angular momentum `lP`,
// `mode_P`, and center, evaluated jointly against orbital pair `(s_obs1, s_obs2)`.

#include "engine_types.hpp"

namespace libaoint::engine {

bool compute_df_3center_aux_batch_d0(
    const QuartetConfig& config,
    const md_eri::Shell* const* aux_shells,
    int n_aux,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* const* out_ptrs);

}  // namespace libaoint::engine
