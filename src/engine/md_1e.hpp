// SPDX-License-Identifier: Apache-2.0
//
// McMurchie-Davidson one-electron integrals over a pair of contracted
// Cartesian shells: overlap, kinetic energy, Cartesian multipole moments and
// the (optionally erf-attenuated) Coulomb potential of point / Gaussian
// charges ("nuclear attraction") and relativistic p.Vp / p x Vp ("opVop").
//
// Conventions match eri_quartet.hpp:
//   * md_eri::Shell coefficients already include the primitive x^l
//     normalization N(alpha, l, 0, 0) (matching libaoint::Shell);
//   * output is row-major Cartesian out[ia * ncart(lb) + ib] in CCA order,
//     either per-component normalized (`apply_norm == true`, default) or
//     x^l-normalized (`apply_norm == false`, for direct CSR basis projection).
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

// Radial form of the potential of a unit point charge,
//     v(r) = full / r + erf * erf(omega r) / r.
struct Attenuation {
    double full = 1.0;
    double erf = 0.0;
    double omega = 0.0;
};

// Largest order of the Cartesian multipole moments (hexadecapole).
inline constexpr int kMaxMultipoleOrder = 4;

// Number of Cartesian moments x^i y^j z^k with i + j + k <= order.
inline constexpr int num_multipoles(int order) noexcept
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

// Cartesian multipole moments about fixed `origin` and 1-pass analytical derivatives.
void compute_multipoles(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    std::size_t stride,
    bool apply_norm = true);

void compute_multipoles_deriv1(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    bool apply_norm = true);

void compute_multipoles_deriv2(
    const Shell& a,
    const Shell& b,
    const std::array<double, 3>& origin,
    int order,
    double* out,
    bool apply_norm = true);

// Electrostatic potential energy in the field of point / Gaussian charges,
//   V_ab = sum_c -q_c <a| v(|r - C_c|) |b>,
// and 1-pass analytical 1st and 2nd derivatives.
void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm = true);

void compute_nuclear_deriv1_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm = true);

void compute_nuclear_deriv2_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm = true);

// 1-pass p.Vp and p x Vp (4 components per derivative set) for deriv_order = 0, 1, 2.
void compute_opvop_1pass(
    int deriv_order,
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out,
    bool apply_norm = true);

}  // namespace libaoint::engine::md_1e
