// SPDX-License-Identifier: Apache-2.0
//
// Dedicated arbitrary-grid electrostatic potential engine (`int1e_grids`
// equivalent) at deriv_order = 0, 1, 2 with `ShellAxisMode` conversion and
// `prescale` support (symmetric counterpart to `src/engine/overlap_3c.hpp`).

#pragma once

#include "engine_types.hpp"
#include "md_1e.hpp"

#include <array>
#include <cstddef>

namespace libaoint::engine {

struct GridPotentialParams {
    md_1e::Attenuation potential;
    std::array<ShellAxisMode, 2> axis_modes{
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    double prescale = 1.0;
};

// Number of derivative shell sets per grid point: 1 (d0), 9 (d1), 45 (d2).
std::size_t grid_potential_deriv_set_count(int deriv_order);

// Raw uniform-normalized Cartesian grid electrostatic potential kernel:
//   out[(d * ngrids + g) * (ncart(la) * ncart(lb)) + ia * ncart(lb) + ib].
void compute_grid_potential_cartesian(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    int deriv_order,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const md_1e::Attenuation& v,
    double* out);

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
