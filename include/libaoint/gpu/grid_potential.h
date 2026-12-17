// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated arbitrary-grid electrostatic potential evaluation and
// whole-basis direct grid contraction drivers (`int1e_grids` equivalent):
//   - per-shell-pair block evaluation (`compute_grid_potential`, `d0..d2`)
//   - density-to-grid ESP / potential-gradient / potential-Hessian projection
//     (`contract_grid_potential_to_grids`, `d0..d2`)
//   - grid-charge-to-orbital potential matrix assembly
//     (`contract_grid_potential_from_grids`, `d0`)
//   - coupled QM-nuclear and grid-site 1st/2nd derivative contractions
//     (`contract_grid_potential_deriv1`, `contract_grid_potential_deriv2`)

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

/// Contracts all shell pairs of `ctx` with an `nbf x nbf` row-major orbital
/// density matrix `D` (symmetric or general) onto `ngrids` points `grids`,
/// writing caller-allocated host `out` (zero-initialized by this call):
///   - `eng.deriv_order() == 0` (`out` length `ngrids`):
///       `out[g] = sum_{mu, nu} D[mu, nu] * <mu| v(|r - R_g|) |nu>`
///   - `eng.deriv_order() == 1` (`out` shape `[ngrids, 3]`):
///       `out[3*g + ax] = sum_{mu, nu} D[mu, nu] * d/dR_{g,ax} <mu| v(|r - R_g|) |nu>`
///   - `eng.deriv_order() == 2` (`out` shape `[ngrids, 6]`, upper-triangle
///     `(xx, xy, xz, yy, yz, zz)` order):
///       `out[6*g + uv] = sum_{mu, nu} D[mu, nu] * d^2/(dR_{g,a} dR_{g,b}) <mu| v(|r - R_g|) |nu>`.
///
/// Every shell in `ctx` must satisfy `l <= eng.max_l()` and
/// `l <= max_am(eng.deriv_order())` (throwing `libaoint::lmax_exceeded` otherwise).
void contract_grid_potential_to_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws);

inline void contract_grid_potential_to_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::vector<std::array<double, 3>>& grids,
    double* out,
    Workspace& ws)
{
    contract_grid_potential_to_grids(eng, ctx, D, grids.data(), grids.size(), out, ws);
}

/// Assembles the symmetric `nbf x nbf` row-major orbital potential matrix
/// `V_out` (zero-initialized by this call) from `ngrids` weighted grid points /
/// point charges (`eng.deriv_order() == 0`):
///   `V_out[mu * nbf + nu] = sum_{g=0..ngrids-1} weights[g] * <mu| v(|r - R_g|) |nu>`.
///
/// Every shell in `ctx` must satisfy `l <= eng.max_l()` and `l <= max_am(0)`.
void contract_grid_potential_from_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* V_out,
    Workspace& ws);

inline void contract_grid_potential_from_grids(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const std::vector<std::array<double, 3>>& grids,
    const double* weights,
    double* V_out,
    Workspace& ws)
{
    contract_grid_potential_from_grids(
        eng, ctx, grids.data(), weights, grids.size(), V_out, ws);
}

/// Contracts 1st geometrical derivatives (`eng.deriv_order() == 1`) of
///   `E_grid(D, weights) = sum_{g, mu, nu} weights[g] * D[mu, nu] * <mu| v(|r - R_g|) |nu>`
/// across all shell pairs of `ctx` (`D` symmetric or general) into optional host
/// QM nuclear gradient `grad_atoms_out` (`3 * ctx.natoms()` elements, may be
/// `nullptr`) and/or grid-point gradient `grad_grids_out` (`3 * ngrids`
/// elements, may be `nullptr`). Non-null outputs are zero-initialized by this
/// call; unassigned floating shells (`ctx.shell_atom(s) < 0`) are omitted from
/// `grad_atoms_out`.
void contract_grid_potential_deriv1(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* grad_atoms_out,
    double* grad_grids_out,
    Workspace& ws);

inline void contract_grid_potential_deriv1(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::vector<std::array<double, 3>>& grids,
    const double* weights,
    double* grad_atoms_out,
    double* grad_grids_out,
    Workspace& ws)
{
    contract_grid_potential_deriv1(
        eng, ctx, D, grids.data(), weights, grids.size(),
        grad_atoms_out, grad_grids_out, ws);
}

/// Contracts 2nd geometrical derivatives (`eng.deriv_order() == 2`) of
/// `E_grid(D, weights)` across all shell pairs of `ctx` (`D` symmetric or
/// general) into:
///   - `hess_atoms_out`: symmetric row-major `(3 * natoms) x (3 * natoms)` QM
///     nuclear Hessian (may be `nullptr`),
///   - `hess_grids_diag_out`: per-grid diagonal `3x3` upper-triangle Hessian
///     `[ngrids, 6]` in `(xx, xy, xz, yy, yz, zz)` order (may be `nullptr`;
///     off-diagonal `g != g'` grid-grid blocks vanish identically),
///   - `hess_atom_grid_out`: optional row-major `(3 * natoms) x (3 * ngrids)`
///     mixed nuclear-grid Hessian (may be `nullptr`).
/// All non-null outputs are zero-initialized by this call.
void contract_grid_potential_deriv2(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    Workspace& ws,
    double* hess_atom_grid_out = nullptr);

inline void contract_grid_potential_deriv2(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::vector<std::array<double, 3>>& grids,
    const double* weights,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    Workspace& ws,
    double* hess_atom_grid_out = nullptr)
{
    contract_grid_potential_deriv2(
        eng, ctx, D, grids.data(), weights, grids.size(),
        hess_atoms_out, hess_grids_diag_out, ws, hess_atom_grid_out);
}

}  // namespace libaoint::gpu
