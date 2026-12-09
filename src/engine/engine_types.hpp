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

struct TwoBodyKernel;

// Largest angular momentum of any shell (after derivative shifts) that the
// optimized kernels (PH+MD, Rys) evaluate.  Quartets with a shell beyond it,
// up to kGeneralMaxL, go through the general McMurchie-Davidson path.
inline constexpr int kEngineMaxL = md_eri::kMaxAngularMomentum;  // 6
inline constexpr int kGeneralMaxL = md_eri::kMaxShellL;          // 8

// Per-shell output basis convention applied directly during rotate-back /
// contraction, avoiding a separate post-contraction conversion pass.
enum class ShellAxisMode : std::uint8_t {
    uniform_cartesian = 0,  // internal per-component normalized Cartesian: ncart(l)
    xl_cartesian = 1,       // libint2 x^l-normalized Cartesian: ncart(l)
    pure_standard = 2,      // solid harmonics, m = -l .. +l: 2*l + 1
    pure_gaussian = 3,      // solid harmonics, m = 0, +1, -1, ...: 2*l + 1
};

inline constexpr int axis_output_dim(int l, ShellAxisMode mode) noexcept
{
    if (l <= 0) return 1;
    if (mode == ShellAxisMode::pure_standard || mode == ShellAxisMode::pure_gaussian) {
        return 2 * l + 1;
    }
    return ncart(l);
}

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

inline std::array<std::size_t, 4> dims_strides(const std::array<int, 4>& dims) noexcept
{
    return {static_cast<std::size_t>(dims[1]) * dims[2] * dims[3],
            static_cast<std::size_t>(dims[2]) * dims[3],
            static_cast<std::size_t>(dims[3]),
            1u};
}

// Engine-level settings that drive dispatch heuristics, operator evaluation,
// and output basis representation.
struct QuartetConfig {
    // Largest angular momentum of the basis.  The dispatch uses it to decide
    // whether generated f-shell PH+MD kernels are profitable.  It never
    // changes the integral values.
    int basis_lmax = md_eri::kMaxAngularMomentum;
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

// Normalize `(full_scale, erf_scale, omega)` for negative, zero, infinite, or
// omega^2-overflowing attenuation parameters, returning finite `omega2 >= 0`.
inline double normalize_rsh_scales(
    double& full_scale, double& erf_scale, double& omega) noexcept
{
    if (omega < 0.0) {
        omega = -omega;
        erf_scale = -erf_scale;
    }
    if (omega == 0.0) erf_scale = 0.0;
    const double omega2 = omega * omega;
    if (!std::isfinite(omega2)) {
        full_scale += erf_scale;
        erf_scale = 0.0;
        omega = 0.0;
        return 0.0;
    }
    if (erf_scale == 0.0) {
        omega = 0.0;
        return 0.0;
    }
    return omega2;
}

}  // namespace libaoint::engine
