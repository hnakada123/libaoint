// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-quartet ERI engine.
//
// All routines here work in the engine's internal conventions:
//   * md_eri::Shell coefficients already include the primitive x^l
//     normalization N(alpha, l, 0, 0) (matching gtoint::Shell's storage).
//   * Kernel accumulation uses internal per-component normalized Cartesian
//     components in standard (CCA) row-major (a, b, c, d) order; rotate-back
//     and axis_transform / wigner_so3 fuse conversion directly into each
//     shell's requested `ShellAxisMode` (uniform Cartesian, libint2 x^l
//     Cartesian, or standard/Gaussian solid harmonics).
//
// Derivatives are built by the shift-and-fold scheme: the derivative of
// a Gaussian with respect to its centre is a combination of the l+1 and l-1
// Gaussians, so every derivative integral is a fixed linear combination of
// ordinary (non-derivative) ERIs over shifted shells, which are evaluated by
// the same PH+MD / Rys dispatcher as plain integrals.

#pragma once

#include "math_tables.hpp"
#include "md_eri.hpp"
#include "md_general.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gtoint::engine {

// Per-shell output basis convention applied directly during rotate-back /
// contraction, avoiding a separate post-contraction `convert_shellset` pass.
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

// Engine-level settings that drive the (performance-only) dispatch
// heuristics, plus the operator and output representation.
struct QuartetConfig {
    // Largest angular momentum of the basis.  The dispatch uses it to decide
    // whether generated f-shell PH+MD kernels and the Pople-Hehre "direct"
    // Rys backend are profitable.  It never changes the integral values.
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
    // gtoint extension (RysMode::hrr): evaluate every Rys-routed quartet with
    // the general Rys+HRR backend instead of the "direct" (full-direct /
    // PH-direct) backends.  An independent cross-check of the default
    // dispatch; faster for strongly contracted high-l shells, slower for
    // single-primitive ones, and less accurate than the default for quartets
    // involving h/i shells (measured against a __float128 reference).
    bool rys_hrr_only = false;
    // Primitive pairs with |c_a N_a c_b N_b| exp(-mu |AB|^2) < precision
    // are skipped (libint2-style screening; default: double epsilon).
    double precision = 2.220446049250313e-16;
    // A kernel other than 1/r12 and erf(omega r12)/r12.  The object must
    // outlive the call.
    const TwoBodyKernel* kernel = nullptr;
};

// Largest angular momentum of any shell (after derivative shifts) that the
// optimized kernels (PH+MD, Rys) evaluate.  Quartets with a shell beyond it,
// up to kGeneralMaxL, go through the general path.
inline constexpr int kEngineMaxL = md_eri::kMaxAngularMomentum;

// (ab|cd) for contracted Cartesian shells.  `out` receives
// ncart(la)*ncart(lb)*ncart(lc)*ncart(ld) values.
void compute_cartesian_quartet(
    const QuartetConfig& config,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out);

// First derivatives with respect to the centres selected by `center_mask`
// (bit k = shell position k).  out[3*k + axis] receives the derivative with
// respect to centre k, Cartesian axis `axis`; entries for centres not in
// the mask are left untouched (may be null).
void compute_cartesian_quartet_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 12>& out);

// Second derivatives with respect to the centres selected by `center_mask`.
// out[p*12 + q] (p <= q, p = 3*k + axis) receives d^2/dp dq; entries outside
// the mask (or with p > q) are left untouched (may be null).
void compute_cartesian_quartet_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned center_mask,
    const std::array<double*, 144>& out);

// Choose which active centre (0..3) to omit and recover by translational
// invariance during 1st/2nd ERI derivative evaluation, or -1 if fewer than
// two active centres are requested (or deriv_order < 1).
int choose_derivative_dropped_center(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    int deriv_order,
    unsigned center_mask) noexcept;

// Clear thread-local primitive-pair caches (called if shell UIDs roll over).
void clear_thread_pair_caches() noexcept;

}  // namespace gtoint::engine
