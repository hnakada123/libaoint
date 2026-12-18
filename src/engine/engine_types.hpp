// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared leaf value types and dimension helpers for the internal integral
// engines (`ShellAxisMode`, `QuartetConfig`, angular-momentum limits, and
// 4-axis dimension helpers). Kept independent of the top-level quartet
// dispatcher (`eri_quartet.hpp`) so sub-modules form a clean DAG.

#include "math_tables.hpp"
#include "md_eri.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace libaoint::engine {

static_assert(kEngineMaxL == md_eri::kMaxAngularMomentum,
              "kEngineMaxL must match md_eri::kMaxAngularMomentum");
static_assert(kGeneralMaxL == md_eri::kMaxShellL,
              "kGeneralMaxL must match md_eri::kMaxShellL");

struct TwoBodyKernel;

inline std::array<int, 4> quartet_output_dims(
    const std::array<const md_eri::Shell*, 4>& shells,
    const std::array<ShellAxisMode, 4>& modes) noexcept
{
    return {
        axis_output_dim(shells[0]->l, modes[0]),
        axis_output_dim(shells[1]->l, modes[1]),
        axis_output_dim(shells[2]->l, modes[2]),
        axis_output_dim(shells[3]->l, modes[3]),
    };
}

inline std::size_t dims_size(const std::array<int, 4>& dims) noexcept
{
    return static_cast<std::size_t>(dims[0]) * dims[1] * dims[2] * dims[3];
}

// Engine-level settings that drive dispatch heuristics, operator evaluation,
// and output basis representation.
struct QuartetConfig {
    // Operator combination: full_scale / r12 + erf_scale * erf(omega r12) / r12.
    double full_scale = 1.0;
    double erf_scale = 0.0;
    double omega = 0.0;
    // Overall multiplicative prescale applied to every output shell set.
    double prescale = 1.0;
    // Per-shell-position output representation (default: internal Cartesian).
    std::array<ShellAxisMode, 4> axis_modes{
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    // Primitive pairs with |c_a N_a c_b N_b| exp(-mu |AB|^2) < precision
    // are skipped (libint2-style screening; default: double epsilon).
    double precision = 2.220446049250313e-16;
    // A kernel other than 1/r12 and erf(omega r12)/r12.  The object must
    // outlive the call.
    const TwoBodyKernel* kernel = nullptr;
};

}  // namespace libaoint::engine
