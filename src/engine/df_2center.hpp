// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dedicated 1-pass McMurchie-Davidson Hermite evaluator for 2-centre DF
// integrals (P, unit | Q, unit) (BraKet::xs_xs) at deriv_order = 0, 1, 2.

#include "engine_types.hpp"

namespace libaoint::engine {

struct Df2cShiftBlock {
    int dt, du, dv;
    double scale;
    double* dst;
};

void compute_df_2center_blocks(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks);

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

}  // namespace libaoint::engine
