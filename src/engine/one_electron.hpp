// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-pair one-electron engine: overlap, kinetic-energy and
// point-charge ("nuclear attraction") integrals and their first and second
// geometrical derivatives.
//
// Conventions as in eri_quartet.hpp: md_eri::Shell coefficients without the
// primitive normalization; output Cartesian, row-major (a, b), components in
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
//     charge are those of its own contribution V_c, d/dC = -(d/dA + d/dB).

#pragma once

#include "md_1e.hpp"
#include "md_eri.hpp"

#include <cstddef>

namespace gtoint::engine {

enum class OneBodyOperator {
    overlap,
    kinetic,
    nuclear,
};

using md_1e::PointCharge;

// Number of Cartesian shell sets written by compute_cartesian_pair
// (`ncharges` is ignored unless the operator is `nuclear`):
//   deriv_order 0: 1
//   deriv_order 1: 6 + 3 * ncharges
//   deriv_order 2: 21 + 24 * ncharges
std::size_t cartesian_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    std::size_t ncharges);

// Evaluates the shell sets of the pair (a, b); `out` receives
// cartesian_pair_set_count(...) consecutive sets of ncart(la)*ncart(lb)
// values.
//
//   deriv_order 0: the integrals.
//
//   deriv_order 1: set 3*k + axis is the derivative with respect to centre
//     k, where k = 0 is the centre of a, k = 1 that of b and (nuclear only)
//     k = 2 + c the position of charge c.
//
//   deriv_order 2: sets 0..20 are the upper triangle (row-major, diagonal
//     included) of the Hessian with respect to the six coordinates
//     (A_x, A_y, A_z, B_x, B_y, B_z).  For `nuclear`, 24 further sets per
//     charge c follow, starting at 21 + 24*c:
//         3*i + j          d2 / dA_i dC_j
//         9 + 3*i + j      d2 / dB_i dC_j
//         18 + tri(i, j)   d2 / dC_i dC_j   (i <= j; tri = 0..5, row-major)
//     Second derivatives with respect to two different charges vanish and
//     are not stored.
//
// Shells shifted by the derivatives must stay within l <= 6: l <= 5 for
// deriv_order 1 and l <= 4 for deriv_order 2 are always sufficient.
void compute_cartesian_pair(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    double* out);

}  // namespace gtoint::engine
