// SPDX-License-Identifier: Apache-2.0
//
// Internal 3-center 1-electron overlap engine:
//   <a b c> = integral phi_a(r) phi_b(r) phi_c(r) d^3r
// and its 1st and 2nd geometrical derivatives with respect to (A, B, C).
//
// Conventions match one_electron.hpp and eri_quartet.hpp:
//   * md_eri::Shell coefficients carry the primitive x^l normalization;
//   * outputs are row-major (ia, ib, ic) using `params.axis_modes` and
//     `params.prescale`;
//   * deriv_order == 0: 1 shell set  (l <= 7)
//   * deriv_order == 1: 9 shell sets (A_x..A_z, B_x..B_z, C_x..C_z; l <= 6)
//   * deriv_order == 2: 45 shell sets (upper triangle of 9 coords; l <= 5).

#pragma once

#include "engine_types.hpp"

#include <array>
#include <cstddef>

namespace libaoint::engine {

struct Overlap3cParams {
    std::array<ShellAxisMode, 3> axis_modes{
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    double prescale = 1.0;
};

// Largest shell angular momentum supported for 3-center 1-electron overlap:
// 7 (d0), 6 (d1), 5 (d2).
constexpr int overlap_3c_max_l(int deriv_order) noexcept
{
    return deriv_order == 0 ? 7
         : deriv_order == 1 ? 6
         : deriv_order == 2 ? 5
                            : -1;
}

// Number of derivative shell sets: 1 (d0), 9 (d1), 45 (d2).
std::size_t overlap_3c_set_count(int deriv_order);

// Evaluates all `overlap_3c_set_count(deriv_order)` consecutive shell sets of
// `axis_output_dim(la) * axis_output_dim(lb) * axis_output_dim(lc)` values.
void compute_overlap_3c(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const Overlap3cParams& params,
    double* out);

// Same as `compute_overlap_3c` when `deriv_order` and shell angular momenta /
// primitive finiteness & positivity have already been validated by the caller.
void compute_overlap_3c_validated(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const md_eri::Shell& c,
    const Overlap3cParams& params,
    double* out);

}  // namespace libaoint::engine
