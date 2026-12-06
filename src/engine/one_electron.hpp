// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-pair one-electron engine: overlap, kinetic-energy,
// Cartesian multipole and point-charge ("nuclear attraction", optionally
// erf-attenuated) integrals with their first and second geometrical
// derivatives, and the integrals of p.Vp and p x Vp.
//
// Conventions as in eri_quartet.hpp: md_eri::Shell coefficients include the
// primitive x^l normalization N(alpha, l, 0, 0); output Cartesian, row-major (a, b), components in
// the standard (CCA) order, each component individually normalized.
//
// Derivatives are built by the same shift-and-fold scheme as the ERI
// derivatives: the derivative of a Gaussian with respect to its centre is a
// combination of the l+1 and l-1 Gaussians, so every derivative integral is
// a fixed linear combination of ordinary integrals over shifted shells
// (md_1e.hpp).  Translational invariance supplies the rest:
//   * overlap, kinetic:  d/dB = -d/dA, so only the centre with the lower l
//     is differentiated;
//   * nuclear: the derivatives with respect to the position of a point
//     charge are those of its own contribution V_c, d/dC = -(d/dA + d/dB);
//   * multipole: the origin is fixed in space, so both centres are
//     differentiated.

#pragma once

#include "md_1e.hpp"
#include "md_eri.hpp"

#include <cstddef>

namespace gtoint::engine {

enum class OneBodyOperator {
    overlap,
    kinetic,
    nuclear,    // potential of the point charges, with OneBodyParams::potential
    multipole,  // Cartesian moments up to OneBodyParams::multipole_order
    opVop,      // p.Vp and the three components of p x Vp, V as for `nuclear`
};

using md_1e::Attenuation;
using md_1e::PointCharge;

// What the operators other than overlap and kinetic depend on.
struct OneBodyParams {
    const PointCharge* charges = nullptr;  // nuclear, opVop
    std::size_t ncharges = 0;
    Attenuation potential;                 // nuclear, opVop
    std::array<double, 3> origin{0.0, 0.0, 0.0};  // multipole
    int multipole_order = 0;                      // multipole: 0..4
};

// Number of components of the operator: num_multipoles(order) for
// `multipole`, 4 for `opVop`, 1 otherwise.
std::size_t cartesian_pair_component_count(OneBodyOperator oper, const OneBodyParams& params);

// Number of Cartesian shell sets written by compute_cartesian_pair, with
// n = cartesian_pair_component_count and ncharges counted only for `nuclear`:
//   deriv_order 0: n
//   deriv_order 1: n * (6 + 3 * ncharges)
//   deriv_order 2: n * (21 + 24 * ncharges)
std::size_t cartesian_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    const OneBodyParams& params);

// Evaluates the shell sets of the pair (a, b); `out` receives
// cartesian_pair_set_count(...) consecutive sets of ncart(la)*ncart(lb)
// values.  For an operator with n components, set d * n + m is component m
// of the derivative (or, for deriv_order 0, of the integral) d below.
//
//   deriv_order 0: the integrals.  The components of `multipole` are in the
//     order of md_1e::compute_multipoles; those of `opVop` are
//         sum_i t_ii,  t_yz - t_zy,  t_zx - t_xz,  t_xy - t_yx,
//     with t_ij = <d a / d r_i | V | d b / d r_j>.
//
//   deriv_order 1: derivative 3*k + axis is the one with respect to centre
//     k, where k = 0 is the centre of a, k = 1 that of b and (nuclear only)
//     k = 2 + c the position of charge c.
//
//   deriv_order 2: derivatives 0..20 are the upper triangle (row-major,
//     diagonal included) of the Hessian with respect to the six coordinates
//     (A_x, A_y, A_z, B_x, B_y, B_z).  For `nuclear`, 24 further sets per
//     charge c follow, starting at 21 + 24*c:
//         3*i + j          d2 / dA_i dC_j
//         9 + 3*i + j      d2 / dB_i dC_j
//         18 + tri(i, j)   d2 / dC_i dC_j   (i <= j; tri = 0..5, row-major)
//     Second derivatives with respect to two different charges vanish and
//     are not stored.
//
// `opVop` has deriv_order 0 only, and shifts both shells by one itself.
// Shells shifted by the derivatives must stay within l <= 6: l <= 5 for
// deriv_order 1 (and for opVop) and l <= 4 for deriv_order 2 are always
// sufficient.
void compute_cartesian_pair(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out);

}  // namespace gtoint::engine
