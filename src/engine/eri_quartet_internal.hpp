// SPDX-License-Identifier: Apache-2.0

#pragma once

// Internal helper shared strictly between eri_quartet.cpp and eri_deriv.cpp.

#include "engine_types.hpp"

#include <array>
#include <vector>

namespace libaoint::engine::detail {

// Jointly evaluate a raised (l+1) and lowered (l-1) shell quartet at position
// `pos` using a single batched PH+MD pair kernel when available.
bool compute_phmd_raised_lowered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& base,
    int pos,
    const md_eri::Shell& raised,
    const md_eri::Shell& lowered,
    std::vector<double>& out_raised,
    std::vector<double>& out_lowered);

}  // namespace libaoint::engine::detail
