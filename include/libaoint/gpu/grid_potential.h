// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated arbitrary-grid electrostatic potential evaluation
// (`int1e_grids` equivalent) matching `libaoint::GridPotentialEngine::compute`.

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/grid_potential.h"
#include "libaoint/shell.h"

#include <array>
#include <cstddef>
#include <vector>

namespace libaoint::gpu {

/// Evaluates `<s1| v(|r - R_g|) |s2>` (and optional 1st or 2nd geometrical
/// derivatives configured on `eng`) on the GPU for all `ngrids` points into
/// host buffer `out` of size `eng.nderiv_sets() * ngrids * s1.size() * s2.size()`.
/// Output layout matches `GridPotentialEngine::compute` exactly:
///   `out[(d * ngrids + g) * (s1.size() * s2.size()) + ia * s2.size() + ib]`.
void compute_grid_potential(
    const GridPotentialEngine& eng,
    const Shell& s1,
    const Shell& s2,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws);

inline void compute_grid_potential(
    const GridPotentialEngine& eng,
    const Shell& s1,
    const Shell& s2,
    const std::vector<std::array<double, 3>>& grids,
    double* out,
    Workspace& ws)
{
    compute_grid_potential(eng, s1, s2, grids.data(), grids.size(), out, ws);
}

/// Fast index-based overload operating on pre-validated `BasisContext` shells.
void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    int i,
    int j,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws);

inline void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    int i,
    int j,
    const std::vector<std::array<double, 3>>& grids,
    double* out,
    Workspace& ws)
{
    compute_grid_potential(eng, ctx, i, j, grids.data(), grids.size(), out, ws);
}

/// Dual-context index-based overload (`i` in `bra_ctx`, `j` in `ket_ctx`).
void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& bra_ctx,
    int i,
    const BasisContext& ket_ctx,
    int j,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws);

inline void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& bra_ctx,
    int i,
    const BasisContext& ket_ctx,
    int j,
    const std::vector<std::array<double, 3>>& grids,
    double* out,
    Workspace& ws)
{
    compute_grid_potential(eng, bra_ctx, i, ket_ctx, j, grids.data(), grids.size(), out, ws);
}

}  // namespace libaoint::gpu
