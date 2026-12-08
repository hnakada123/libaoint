// SPDX-License-Identifier: Apache-2.0
//
// Two-electron integrals over a general kernel g(r12) by the
// McMurchie-Davidson scheme, for shells of any angular momentum up to
// kGeneralMaxL.
//
// This is the engine's general path: it evaluates what the optimized
// Coulomb kernels (PH+MD, Rys) do not cover -- the Gaussian geminal, Slater,
// Yukawa, r12 and delta kernels beyond PH+MD scope, and Coulomb-type
// integrals with a shell beyond l = 6 (the fitting shells of 3- and
// 2-centre integrals).  It is written for generality, not speed.
//
// Conventions are those of engine_types.hpp / md_eri.hpp: md_eri::Shell
// coefficients already include the primitive x^l normalization N(alpha, l, 0, 0);
// output is Cartesian in row-major (a, b, c, d) order with every component
// individually normalized.  A primitive with exponent 0 is the constant
// function 1 (the unit shell of 3- and 2-centre integrals).

#pragma once

#include "engine_types.hpp"
#include "two_body_core.hpp"

#include <array>

namespace libaoint::engine {

// (ab|g|cd) for contracted Cartesian shells; `out` receives
// ncart(la) * ncart(lb) * ncart(lc) * ncart(ld) values.  Primitive pairs
// with |c_a N_a c_b N_b| exp(-mu |AB|^2) < precision are skipped.
void compute_quartet_general(
    const TwoBodyKernel& kernel,
    double precision,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const md_eri::Shell& d,
    double* out);

// 1-pass McMurchie-Davidson first-derivative evaluator for general two-body
// kernels g(r12), evaluating core integrals G_n(rho, T) and 3D Hermite tables
// R_(tuv) up to L + 1 once per primitive quartet for all requested centres in
// `eval_mask` and writing directly in `config.axis_modes` with `config.prescale`.
void compute_quartet_general_deriv1(
    const TwoBodyKernel& kernel,
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out);

}  // namespace libaoint::engine
