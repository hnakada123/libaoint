// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "md_eri.hpp"

#include <array>

namespace libaoint::engine {

// Precomputed component-index and scale lookup for one centre-derivative shift
// (l -> l + 1 or l -> l - 1) along a single Cartesian axis, indexed by source
// component index in [0, md_eri::kMaxShellCartesian).
// shifted_by_source[s] == -1 when source component s has no shifted term.
struct DerivativeShiftMap {
    bool present = false;
    std::array<int, md_eri::kMaxShellCartesian> shifted_by_source{};
    std::array<double, md_eri::kMaxShellCartesian> scale_by_source{};
};

struct DerivativeShiftSource {
    DerivativeShiftMap raised;
    DerivativeShiftMap lowered;
};

// Cached (l, axis) -> raised/lowered shift lookup tables for
// 0 <= l < md_eri::kMaxShellL and 0 <= axis < 3.
const DerivativeShiftSource& derivative_shift_tables(int l, int axis);

// Build a copy of `src` (whose primitive coefficients already include the x^l
// normalization N(alpha, l, 0, 0)) shifted to angular momentum `new_l` for
// `order` (1 or 2) centre derivatives:
//   * order == 1: new_l is l + 1 or l - 1;
//   * order == 2: new_l is l + 2, l, or l - 2.
// When `update_uid` is true (order == 1), encodes the shift into `out.uid`
// so the ERI pair-data cache can key shifted shells without recomputing pairs.
void make_derivative_shifted_shell(
    const md_eri::Shell& src,
    int order,
    int new_l,
    md_eri::Shell& out,
    bool update_uid = false);

}  // namespace libaoint::engine
