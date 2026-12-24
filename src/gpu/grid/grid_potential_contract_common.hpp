// SPDX-License-Identifier: Apache-2.0
//
// Shared validation helpers, task builders, and Hermite `Phi0` grid-projection
// executors shared between `grid_potential_d0_contract.cu` and
// `grid_potential_deriv_contract.cu`.

#pragma once

#include "libaoint/context.h"
#include "libaoint/grid_potential.h"
#include "libaoint/gpu/workspace.h"

#include "one_body/one_body_kernels.cuh"

#include <cstddef>
#include <vector>

namespace libaoint::gpu::detail {

inline constexpr int kGridContractThreads = 128;
inline constexpr std::size_t kGridChunkPoints = 65536u;

void validate_basis_and_engine_for_grid_contract(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    int required_deriv_order,  // < 0 allows {0, 1, 2}
    const char* caller);

void validate_grids_and_weights_raw(
    const double* grids_xyz,
    const double* weights,
    bool require_weights,
    bool io_is_device,
    std::size_t ngrids,
    const char* caller);

void build_canonical_pair_tasks_host(
    int nshells,
    std::vector<OneBodyPairTask>& tasks_out);

// Executes `to_grids`-style Hermite `Phi0` projection and grid contraction
// (`weights_opt == nullptr` for `contract_grid_potential_to_grids`,
//  `weights_opt != nullptr` for `grad_grids_out` / `hess_grids_diag_out`).
void execute_phi0_to_grids_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const double* grids_xyz,
    const double* weights_opt,
    std::size_t ngrids,
    double* out_grids,
    Workspace& ws);

void execute_phi0_to_grids_device_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* d_D,
    const double* d_grids_xyz,
    const double* d_weights_opt,
    std::size_t ngrids,
    double* d_out_grids,
    Workspace& ws);

}  // namespace libaoint::gpu::detail
