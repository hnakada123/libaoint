// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dedicated 1-pass McMurchie-Davidson Hermite evaluator for 2-centre DF
// integrals (P, unit | Q, unit) (BraKet::xs_xs) at deriv_order = 0, 1, 2.

#include "eri_quartet.hpp"
#include "md_eri.hpp"

namespace gtoint::engine {

inline bool is_unit_shell(const md_eri::Shell& s) noexcept
{
    return s.l == 0 && s.primitives.size() == 1 &&
           s.primitives[0].exponent == 0.0 && s.primitives[0].coefficient == 1.0;
}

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

}  // namespace gtoint::engine
