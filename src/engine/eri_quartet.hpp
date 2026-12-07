// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-quartet ERI engine public entry points.
//
// All routines here work in the engine's internal shell conventions:
//   * md_eri::Shell coefficients already include the primitive x^l
//     normalization N(alpha, l, 0, 0) (matching libaoint::Shell's storage).
//   * Outputs are written in row-major (a, b, c, d) order using each shell's
//     requested `ShellAxisMode` (uniform Cartesian, libint2 x^l Cartesian, or
//     standard/Gaussian solid harmonics), scaled by `config.prescale`.
//   * Derivative routines automatically select an optimal centre to omit and
//     recover by translational invariance whenever all non-unit centres are
//     requested, dispatching to 2-centre DF Hermite, 1-pass SIMD Direct Rys,
//     or shift-and-fold over shifted PH+MD / Rys / general quartets.

#pragma once

#include "engine_types.hpp"

#include <array>

namespace libaoint::engine {

// Evaluate (ab|cd) in the per-shell representations specified by
// `config.axis_modes` scaled by `config.prescale`.
void compute_quartet(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out);

// First nuclear derivatives with respect to the centres selected by
// `center_mask` (bit k = shell position k).  `out[3*k + axis]` receives
// d/dR_{k,axis} in the requested `config.axis_modes` scaled by
// `config.prescale`; entries for centres outside `center_mask` are untouched.
void compute_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out);

// Second nuclear derivatives with respect to the centres selected by
// `center_mask`.  `out[p*12 + q]` (p <= q, p = 3*k + axis) receives
// d^2/(dp dq); entries outside `center_mask` (or with p > q) are untouched.
void compute_quartet_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 144>& out);

}  // namespace libaoint::engine
