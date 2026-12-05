// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-quartet ERI engine.
//
// All routines here work in the engine's internal conventions:
//   * md_eri::Shell coefficients are contraction coefficients WITHOUT the
//     primitive normalization; the engine multiplies each primitive by
//     N(alpha, l, 0, 0) (see cart_norm_base).
//   * Output is Cartesian, row-major (a, b, c, d), Cartesian components in
//     the standard (CCA) order, each component individually normalized
//     (the engine's "Cartesian" normalization convention).  gtoint's public layer
//     converts this to the libint2 convention.
//
// Derivatives are built by the shift-and-fold scheme: the derivative of
// a Gaussian with respect to its centre is a combination of the l+1 and l-1
// Gaussians, so every derivative integral is a fixed linear combination of
// ordinary (non-derivative) ERIs over shifted shells, which are evaluated by
// the same PH+MD / Rys dispatcher as plain integrals.

#pragma once

#include "md_eri.hpp"
#include "md_general.hpp"

#include <array>
#include <cstddef>
#include <vector>

namespace gtoint::engine {

// Engine-level settings that drive the (performance-only) dispatch
// heuristics, plus the operator.
struct QuartetConfig {
    // Largest angular momentum of the basis.  The dispatch uses it to decide
    // whether generated f-shell PH+MD kernels and the Pople-Hehre "direct"
    // Rys backend are profitable.  It never changes the integral values.
    int basis_lmax = md_eri::kMaxAngularMomentum;
    // erf(omega r12)/r12 when omega > 0, plain 1/r12 when omega == 0.
    double omega = 0.0;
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
    // A kernel other than 1/r12 and erf(omega r12)/r12: when set, `omega` is
    // ignored and every quartet is evaluated by the general path
    // (md_general.hpp).  The object must outlive the call.
    const TwoBodyKernel* kernel = nullptr;
};

// Largest angular momentum of any shell (after derivative shifts) that the
// optimized kernels (PH+MD, Rys) evaluate.  Quartets with a shell beyond it,
// up to kGeneralMaxL, go through the general path.
inline constexpr int kEngineMaxL = md_eri::kMaxAngularMomentum;

inline constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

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

// Per-component normalization factor N(lx,ly,lz)/N(l,0,0) that the engine's
// Cartesian convention applies on top of the common (l,0,0) normalization.
// Indexed by the component index of `cartesian_components(l)`.
const double* cartesian_component_corrections(int l);

}  // namespace gtoint::engine
