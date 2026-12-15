// SPDX-License-Identifier: Apache-2.0
//
// McMurchie-Davidson one-electron integrals over a pair of contracted
// Cartesian shells: overlap, kinetic energy, Cartesian multipole moments and
// the (optionally erf-attenuated) Coulomb potential of point charges
// ("nuclear attraction").
//
// The conventions are those of the ERI engine (eri_quartet.hpp):
//   * md_eri::Shell coefficients already include the primitive x^l
//     normalization N(alpha, l, 0, 0) (matching libaoint::Shell);
//   * output is Cartesian, row-major out[ia * ncart(lb) + ib], Cartesian
//     components in the standard (CCA) order, each component individually
//     normalized.
//
// Every routine overwrites its output.  Shells up to l = 6 are supported.

#pragma once

#include "md_eri.hpp"

#include <array>
#include <cstddef>

namespace libaoint::engine::md_1e {

using md_eri::Shell;

struct PointCharge {
    double charge = 0.0;
    std::array<double, 3> center{0.0, 0.0, 0.0};
    // 0 (or +inf) = point charge; > 0 = finite Gaussian nuclear exponent
    // rho_c(r) = q_c (zeta / pi)^(3/2) exp(-zeta |r - C_c|^2).
    double zeta = 0.0;
};

// The radial form of the potential of a unit point charge,
//     v(r) = full / r + erf * erf(omega r) / r:
// {1, 0} is the Coulomb potential, {0, 1, omega} its long-range part
// erf(omega r)/r, {1, -1, omega} the short-range part erfc(omega r)/r.
// omega may be 0 (erf(0) = 0) or infinite (erf = 1).
struct Attenuation {
    double full = 1.0;
    double erf = 0.0;
    double omega = 0.0;
};

// Largest order of the Cartesian multipole moments (hexadecapole).
inline constexpr int kMaxMultipoleOrder = 4;

// Number of Cartesian moments x^i y^j z^k with i + j + k <= order.
inline constexpr int num_multipoles(int order)
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

// Overlap integrals S_ab = <a|b> and 1-pass analytical geometrical derivatives.
void compute_overlap(const Shell& a, const Shell& b, double* out, bool apply_norm = true);
void compute_overlap_deriv1(const Shell& a, const Shell& b, double* out, bool apply_norm = true);
void compute_overlap_deriv2(const Shell& a, const Shell& b, double* out, bool apply_norm = true);

// Kinetic-energy integrals T_ab = <a| -1/2 nabla^2 |b> and 1-pass analytical derivatives.
void compute_kinetic(const Shell& a, const Shell& b, double* out, bool apply_norm = true);
void compute_kinetic_deriv1(const Shell& a, const Shell& b, double* out, bool apply_norm = true);
void compute_kinetic_deriv2(const Shell& a, const Shell& b, double* out, bool apply_norm = true);

// Cartesian multipole moments about `origin`,
//   M_ab = <a| (x - O_x)^i (y - O_y)^j (z - O_z)^k |b>,   i + j + k <= order,
// for order <= kMaxMultipoleOrder.  Block m, ncart(la)*ncart(lb) values at
// out + m * stride, holds the m-th moment in the order of increasing
// i + j + k and, within one order, the CCA order of Cartesian functions:
//   1;  x, y, z;  xx, xy, xz, yy, yz, zz;  xxx, xxy, ...
void compute_multipoles(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    std::size_t stride);

// Potential energy of an electron in the field of the point charges,
//   V_ab = sum_c -q_c <a| v(|r - C_c|) |b>,
// summed over the charges (the Hermite Coulomb integrals of all charges are
// accumulated before the contraction with the basis functions).
void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out);

// 1-pass nuclear-attraction first and second derivatives (shell centres A, B
// and all point-charge centres C_c), sharing one Boys + Hermite R evaluation
// per (primitive pair, 4-charge SIMD batch).
void compute_nuclear_deriv1_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out);

void compute_nuclear_deriv2_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out);

// 1-pass p.Vp and p x Vp (4 components per derivative set) for deriv_order = 0, 1, 2,
// evaluating Boys functions and 3D Hermite R_tuv once per primitive pair instead of
// up to 4 times across shifted shell pairs.
void compute_opvop_1pass(
    int deriv_order,
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out);

}  // namespace libaoint::engine::md_1e
