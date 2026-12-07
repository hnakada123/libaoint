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

}  // namespace libaoint::engine
