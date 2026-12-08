// SPDX-License-Identifier: Apache-2.0
//
// Internal shell-pair one-electron engine: overlap, kinetic-energy, Cartesian
// and spherical multipole moments, point-charge ("nuclear attraction",
// optionally erf-attenuated) integrals with their first and second geometrical
// derivatives, and the integrals of p.Vp and p x Vp.
//
// Conventions match eri_quartet.hpp:
//   * md_eri::Shell coefficients already include the primitive x^l
//     normalization N(alpha, l, 0, 0) (matching libaoint::Shell).
//   * Outputs are written in row-major (a, b) order using each shell's
//     requested `ShellAxisMode` (`params.axis_modes`) scaled by
//     `params.prescale`.
//
// Derivatives are built either by 1-pass SIMD nuclear Hermite contraction or
// by shift-and-fold over shifted shells (md_1e.hpp), with translational
// invariance supplying the omitted centre:
//   * overlap, kinetic:  d/dB = -d/dA, so only the centre with the lower l
//     is differentiated;
//   * nuclear: the derivatives with respect to the position of a point
//     charge are those of its own contribution V_c, d/dC = -(d/dA + d/dB);
//   * multipole / sphemultipole: the origin is fixed in space, so both
//     centres are differentiated.

#pragma once

#include "engine_types.hpp"
#include "md_1e.hpp"

#include <array>
#include <cstddef>

namespace libaoint::engine {

enum class OneBodyOperator {
    overlap,
    kinetic,
    nuclear,        // potential of the point charges, with OneBodyParams::potential
    multipole,      // Cartesian moments up to OneBodyParams::multipole_order
    sphemultipole,  // real spherical multipole moments up to OneBodyParams::multipole_order
    opVop,          // p.Vp and the three components of p x Vp, V as for `nuclear`
};

using md_1e::Attenuation;
using md_1e::PointCharge;

// Parameters for one-electron shell-pair evaluation.
struct OneBodyParams {
    const PointCharge* charges = nullptr;         // nuclear, opVop
    std::size_t ncharges = 0;
    Attenuation potential;                        // nuclear, opVop
    std::array<double, 3> origin{0.0, 0.0, 0.0};  // multipole, sphemultipole
    int multipole_order = 0;                      // multipole, sphemultipole: 0..4
    std::array<ShellAxisMode, 2> axis_modes{
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    double prescale = 1.0;
};

// Number of components of the operator: num_multipoles(order) for `multipole`,
// (order + 1)^2 for `sphemultipole`, 4 for `opVop`, 1 otherwise.
std::size_t one_body_pair_component_count(OneBodyOperator oper, const OneBodyParams& params);

// Number of shell sets written by compute_one_body_pair, with
// n = one_body_pair_component_count and ncharges counted for `nuclear` and `opVop`:
//   deriv_order 0: n
//   deriv_order 1: n * (6 + 3 * ncharges)
//   deriv_order 2: n * (21 + 24 * ncharges)
std::size_t one_body_pair_set_count(
    OneBodyOperator oper,
    int deriv_order,
    const OneBodyParams& params);

// Evaluates the shell sets of the pair (a, b); `out` receives
// one_body_pair_set_count(...) consecutive sets of
// axis_output_dim(la, mode_a) * axis_output_dim(lb, mode_b) values scaled by
// `params.prescale`.  For an operator with n components, set d * n + m is
// component m of derivative (or, for deriv_order 0, integral) d:
//
//   deriv_order 0: the integrals.  The components of `multipole` are in the
//     order of md_1e::compute_multipoles; those of `sphemultipole` are real
//     solid-harmonic moments (Perez-Jorda & Yang, 1996) for l = 0..order,
//     m = -l..+l; those of `opVop` are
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
//         3*i + j            d2 / dA_i dC_j
//         9 + 3*i + j        d2 / dB_i dC_j
//         18 + tri_index(3, i, j)  d2 / dC_i dC_j   (i <= j)
//     Second derivatives with respect to two different charges vanish and
//     are not stored.
void compute_one_body_pair(
    OneBodyOperator oper,
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const OneBodyParams& params,
    double* out);

// Parameters for arbitrary-grid electrostatic potential evaluation
// (int1e_grids equivalent).
struct GridPotentialParams {
    Attenuation potential;
    std::array<ShellAxisMode, 2> axis_modes{
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    double prescale = 1.0;
};

// Number of derivative shell sets per grid point: 1 (d0), 9 (d1), 45 (d2).
std::size_t grid_potential_deriv_set_count(int deriv_order);

// Evaluates electrostatic potential integrals <a| v(|r - R_g|) |b> (unit
// positive test charge) and optional derivatives of order 0, 1 or 2 for all
// `ngrids` grid points, applying `params.axis_modes` and `params.prescale`.
// Output layout: out[(d * ngrids + g) * out_size + ia * dim_b + ib].
void compute_grid_potential_pair(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const GridPotentialParams& params,
    double* out);

}  // namespace libaoint::engine
