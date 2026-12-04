// SPDX-License-Identifier: Apache-2.0
//
// McMurchie-Davidson one-electron integrals over a pair of contracted
// Cartesian shells: overlap, kinetic energy and the Coulomb potential of
// point charges ("nuclear attraction").
//
// The conventions are those of the ERI engine (eri_quartet.hpp):
//   * md_eri::Shell coefficients are contraction coefficients WITHOUT the
//     primitive normalization; the kernels multiply each primitive by its
//     normalization constant;
//   * output is Cartesian, row-major out[ia * ncart(lb) + ib], Cartesian
//     components in the standard (CCA) order, each component individually
//     normalized.
//
// Every routine overwrites its output.  Shells up to l = 6 are supported.

#pragma once

#include "md_eri.hpp"

#include <array>
#include <cstddef>

namespace gtoint::engine::md_1e {

using md_eri::Shell;

struct PointCharge {
    double charge = 0.0;
    std::array<double, 3> center{0.0, 0.0, 0.0};
};

// Overlap integrals S_ab = <a|b>.
void compute_overlap(const Shell& a, const Shell& b, double* out);

// Kinetic-energy integrals T_ab = <a| -1/2 nabla^2 |b>.
void compute_kinetic(const Shell& a, const Shell& b, double* out);

// Potential energy of an electron in the field of the point charges,
//   V_ab = sum_c -q_c <a| 1/|r - C_c| |b>,
// summed over the charges (the Hermite Coulomb integrals of all charges are
// accumulated before the contraction with the basis functions).
void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    double* out);

// The same operator charge by charge: block c, ncart(la)*ncart(lb) values at
// out + c * stride, holds -q_c <a| 1/|r - C_c| |b>.
void compute_nuclear_attraction_many(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    double* out,
    std::size_t stride);

}  // namespace gtoint::engine::md_1e
