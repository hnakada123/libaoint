// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for arbitrary-grid 1-electron
// electrostatic potential contractions (`GridPotentialEngine`).

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/grid_potential.h"

#include <cstddef>

namespace libaoint::gpu::detail {

void contract_grid_potential_to_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    std::size_t ngrids,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_from_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* V_or_d_V_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_deriv1_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* grad_atoms_or_d_out,
    double* grad_grids_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

void contract_grid_potential_deriv2_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* hess_atoms_or_d_out,
    double* hess_grids_diag_or_d_out,
    double* hess_atom_grid_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller);

}  // namespace libaoint::gpu::detail
