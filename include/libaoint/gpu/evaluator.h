// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated whole-matrix and shell-slice block evaluation drivers
// mirroring `libaoint::Evaluator::{compute_matrix, compute_matrix_block, compute3c_block}`
// for all 1-electron operators (`BraKet::x_x`) as well as 2-centre
// (`BraKet::xs_xs`) and 3-centre (`BraKet::xs_xx`, `BraKet::xx_xs`)
// density-fitting (DF / RI) Coulomb and range-separated Coulomb integrals.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

namespace libaoint::gpu {

/// Evaluates the full `[nshellsets(), bra_nbf, ket_nbf]` row-major matrix of `ev`
/// (`ev.deriv_order() == 0`, `ev.braket() == BraKet::x_x` or `BraKet::xs_xs`)
/// into host buffer `out` using GPU acceleration for:
///   - all 11 one-body operators (`BraKet::x_x`: `overlap`, `kinetic`,
///     `nuclear`, `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear`,
///     `emultipole1..3`, `sphemultipole`, `opVop`; `l <= 6`, `l <= 5` for `opVop`);
///   - 2-centre Coulomb-family DF integrals (`BraKet::xs_xs`, fitting angular
///     momentum `l <= 7`).
///
/// For non-Coulomb-family two-body operators on `BraKet::xs_xs`, throws
/// `gpu::unsupported_operation` when `ws.fallback_policy() == FallbackPolicy::error`,
/// or delegates to CPU `ev.compute_matrix(...)` when
/// `ws.fallback_policy() == FallbackPolicy::cpu_fallback`.
void compute_matrix(
    const Evaluator& ev,
    double* out,
    Workspace& ws);

/// Evaluates the shell-slice sub-block `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)`
/// of `ev` (`ev.deriv_order() == 0`, `ev.braket() == BraKet::x_x` or `BraKet::xs_xs`)
/// into row-major host buffer `out` (`[nshellsets(), nbf_sub_bra, nbf_sub_ket]`),
/// zero-filling any two-centre DF shell pairs rejected by `cutoff` /
/// `ev.precision()` screening.
void compute_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff = -1.0);

/// Evaluates the 2-centre DF shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`ev.braket() == BraKet::xs_xs`, `ev.deriv_order()` in `{0, 1, 2}`) into
/// row-major host buffer `out` (`[nshellsets(), nbf_sub_bra, nbf_sub_ket]`),
/// zero-filling any shell pairs rejected by `cutoff` / `ev.precision()` screening.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`coulomb`,
/// `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`) across all derivative orders:
///   - `deriv_order == 0` (`nsets = 1`,  `l_P, l_Q <= 7`)
///   - `deriv_order == 1` (`nsets = 6`,  `l_P, l_Q <= 6`)
///   - `deriv_order == 2` (`nsets = 21`, `l_P, l_Q <= 5`).
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void compute2c_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff = -1.0);

/// Evaluates the 3-centre DF shell-slice block
/// `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end)` of `ev`
/// (`ev.braket() == BraKet::xs_xx` or `BraKet::xx_xs`) into row-major host buffer
/// `out` (`[nshellsets(), n1, n2, n3]`), zero-filling any triplets rejected by
/// `cutoff` / `ev.precision()` screening.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`coulomb`,
/// `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`) across all derivative orders:
///   - `deriv_order == 0` (`nsets = 1`,  `l_aux <= 7, l_obs <= 6`)
///   - `deriv_order == 1` (`nsets = 9`,  `l_aux <= 6, l_obs <= 5`)
///   - `deriv_order == 2` (`nsets = 45`, `l_aux <= 5, l_obs <= 4`).
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void compute3c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws,
    double cutoff = -1.0);

/// Evaluates the 4-centre two-electron shell-slice block
/// `[s1_begin, s1_end) x [s2_begin, s2_end) x [s3_begin, s3_end) x [s4_begin, s4_end)`
/// of `ev` (`ev.braket() == BraKet::xx_xx`, `s1, s2` in `ev.bra_basis()`,
/// `s3, s4` in `ev.ket_basis()`) into row-major host buffer `out`
/// (`[nshellsets(), n1, n2, n3, n4]`), zero-filling any quartets rejected by
/// `cutoff` / `ev.precision()` screening.
///
/// Natively accelerated on the GPU for Coulomb-family operators (`coulomb`,
/// `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`) across all derivative orders:
///   - `deriv_order == 0` (`nsets = 1`,  `l <= 6`)
///   - `deriv_order == 1` (`nsets = 12`, `l <= 5`)
///   - `deriv_order == 2` (`nsets = 78`, `l <= 4`).
/// For non-Coulomb-family two-body operators, obeys `ws.fallback_policy()`.
void compute4c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out,
    Workspace& ws,
    double cutoff = -1.0);

}  // namespace libaoint::gpu
