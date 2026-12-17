// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated 3-centre 1-electron overlap integral block evaluation and
// whole-basis direct contraction drivers
// (`<s1 s2 s3> = integral phi_1(r) phi_2(r) phi_3(r) d^3r`, `int3c1e` equivalent)
// mirroring `libaoint::ThreeCenterOverlapEngine` across derivative orders 0, 1, 2:
//   - shell-slice block evaluation (`compute_overlap_3c_block`, `d0..d2`)
//   - orbital-density-to-auxiliary projection (`contract_overlap_3c_to_aux`, `d0`)
//   - auxiliary-vector-to-orbital matrix assembly (`contract_overlap_3c_from_aux`, `d0`)
//   - nuclear gradient & Hessian contractions (`contract_overlap_3c_deriv1`,
//     `contract_overlap_3c_deriv2`, `d1` & `d2`).

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/overlap_3c.h"
#include "libaoint/schwarz.h"

#include <cstddef>

namespace libaoint::gpu {

/// Evaluates the 3-centre 1-electron overlap integral block `<s1 s2 s3>` (and its
/// 1st or 2nd geometrical derivatives when `eng.deriv_order() == 1` or `2`) over
/// shell slices `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)` of
/// `(ctx1, ctx2, ctx3)` into row-major host buffer `out` of shape
/// `[eng.nderiv_sets(), n1, n2, n3]`.
///
/// Supported angular momenta match `ThreeCenterOverlapEngine`:
///   - `deriv_order == 0`: `l <= 7` (`nderiv_sets == 1`)
///   - `deriv_order == 1`: `l <= 6` (`nderiv_sets == 9`: `A_x..A_z, B_x..B_z, C_x..C_z`)
///   - `deriv_order == 2`: `l <= 5` (`nderiv_sets == 45`: upper triangle over `A_x..C_z`)
/// Every shell in the requested slices must also satisfy
/// `l <= static_cast<int>(eng.max_l())` (throwing `libaoint::lmax_exceeded`
/// otherwise, matching `ThreeCenterOverlapEngine::compute`).
void compute_overlap_3c_block(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx1,
    int s1_begin,
    int s1_end,
    const BasisContext& ctx2,
    int s2_begin,
    int s2_end,
    const BasisContext& ctx3,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws);

/// Single-basis convenience overload where all three shell slices index into `ctx`.
void compute_overlap_3c_block(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws);

/// Projects an `nbf x nbf` row-major orbital density matrix `D` (symmetric or
/// general, `nbf = obs_ctx.nbf()`) onto the auxiliary basis `aux_ctx`
/// (`naux = aux_ctx.nbf()`) using 3-centre 1-electron overlap integrals
/// (`eng.deriv_order() == 0`, `l <= min(eng.max_l(), 7)`), writing caller-allocated
/// host `s_aux_out` (`naux` elements, zero-initialized by this call):
///   `s_aux_out[P] = sum_{mu, nu = 0..nbf-1} <P mu nu> * D[mu * nbf + nu]`.
///
/// Exploits `<P mu nu> == <P nu mu>` over canonical orbital shell pairs `(i >= j)`
/// without materializing 3D intermediate tensors. When `cutoff > 0.0`, prunes
/// shell triplets whose rigorous analytical exponential upper bound (weighted by
/// `dnorms` when provided, or by `D` block norms computed internally) falls below
/// `cutoff`.
void contract_overlap_3c_to_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* D,
    double* s_aux_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Single-basis convenience overload (`aux_ctx` and `obs_ctx` both alias `ctx`).
inline void contract_overlap_3c_to_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    const double* D,
    double* s_aux_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr)
{
    contract_overlap_3c_to_aux(eng, ctx, ctx, D, s_aux_out, ws, cutoff, dnorms);
}

/// Assembles the symmetric `nbf x nbf` row-major orbital matrix `V_out`
/// (`nbf = obs_ctx.nbf()`, zero-initialized by this call) from a length-`naux`
/// auxiliary coefficient vector `c_aux` (`naux = aux_ctx.nbf()`) using 3-centre
/// 1-electron overlap integrals (`eng.deriv_order() == 0`,
/// `l <= min(eng.max_l(), 7)`):
///   `V_out[mu * nbf + nu] = sum_{P = 0..naux-1} c_aux[P] * <P mu nu>`.
void contract_overlap_3c_from_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    double* V_out,
    Workspace& ws,
    double cutoff = -1.0);

/// Single-basis convenience overload (`aux_ctx` and `obs_ctx` both alias `ctx`).
inline void contract_overlap_3c_from_aux(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    const double* c_aux,
    double* V_out,
    Workspace& ws,
    double cutoff = -1.0)
{
    contract_overlap_3c_from_aux(eng, ctx, ctx, c_aux, V_out, ws, cutoff);
}

/// Contracts 1st nuclear derivatives of 3-centre 1-electron overlap integrals
/// (`eng.deriv_order() == 1`, `l <= min(eng.max_l(), 6)`) directly with auxiliary
/// vector `c_aux` (`naux = aux_ctx.nbf()`) and `nbf x nbf` row-major orbital
/// density matrix `D` (`nbf = obs_ctx.nbf()`, symmetric or general) into host
/// `grad_out` (`3 * natoms` elements, `natoms = max(0, max(aux_ctx.natoms(), obs_ctx.natoms()))`,
/// zero-initialized by this call; may be `nullptr` when `natoms == 0`):
///   `grad_out[3*A + ax] = sum_{P, mu, nu} c_aux[P] * D[mu * nbf + nu] * d <P mu nu> / d R_{A,ax}`.
///
/// Shells with `shell_atom(s) < 0` (floating centres) are omitted from `grad_out`
/// while participating in 3-centre translational-invariance evaluation.
void contract_overlap_3c_deriv1(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Single-basis convenience overload (`aux_ctx` and `obs_ctx` both alias `ctx`).
inline void contract_overlap_3c_deriv1(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr)
{
    contract_overlap_3c_deriv1(eng, ctx, ctx, c_aux, D, grad_out, ws, cutoff, dnorms);
}

/// Contracts 2nd nuclear derivatives of 3-centre 1-electron overlap integrals
/// (`eng.deriv_order() == 2`, `l <= min(eng.max_l(), 5)`) directly with auxiliary
/// vector `c_aux` (`naux = aux_ctx.nbf()`) and `nbf x nbf` row-major orbital
/// density matrix `D` (`nbf = obs_ctx.nbf()`, symmetric or general) into symmetric
/// row-major host `hess_out` (`(3 * natoms) x (3 * natoms)` elements,
/// `natoms = max(0, max(aux_ctx.natoms(), obs_ctx.natoms()))`, zero-initialized by
/// this call; may be `nullptr` when `natoms == 0`):
///   `hess_out[(3*A+ax)*(3*natoms) + (3*B+bx)] = sum_{P,mu,nu} c_aux[P] * D[mu*nbf+nu] * d^2 <P mu nu> / (d R_{A,ax} d R_{B,bx})`.
void contract_overlap_3c_deriv2(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& aux_ctx,
    const BasisContext& obs_ctx,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr);

/// Single-basis convenience overload (`aux_ctx` and `obs_ctx` both alias `ctx`).
inline void contract_overlap_3c_deriv2(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff = -1.0,
    const ShellBlockNorms* dnorms = nullptr)
{
    contract_overlap_3c_deriv2(eng, ctx, ctx, c_aux, D, hess_out, ws, cutoff, dnorms);
}

}  // namespace libaoint::gpu
