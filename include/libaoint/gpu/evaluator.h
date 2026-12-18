// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated whole-matrix and shell-slice block evaluation drivers
// mirroring `libaoint::Evaluator::{compute_matrix, compute_matrix_block,
// compute1, compute1_compact, compute2c_block, compute3c_block, compute4c_block}`
// across all 22 `libaoint::Operator`s:
//   - all 11 one-body operators (`BraKet::x_x`, `deriv_order` in `{0, 1, 2}`)
//   - all 11 two-body operators (`BraKet::xs_xs`, `BraKet::xs_xx`,
//     `BraKet::xx_xs`, `BraKet::xx_xx`, `deriv_order` in `{0, 1, 2}`).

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
///   - all 11 two-body operators on 2-centre DF integrals (`BraKet::xs_xs`:
///     `coulomb`, `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`, `delta`,
///     `cgtg`, `cgtg_x_coulomb`, `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` /
///     `yukawa`; fitting angular momentum `l <= 7`).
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

/// Evaluates the 1-electron shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`ev.braket() == BraKet::x_x`, `ev.deriv_order()` in `{0, 1, 2}`) into
/// row-major host buffer `out` (`[ev.nshellsets(), nbf_sub_bra, nbf_sub_ket]`),
/// matching `libaoint::Evaluator::compute1` across all 11 one-body operators
/// (`overlap`, `kinetic`, `emultipole1..3`, `sphemultipole`, `nuclear`,
/// `erf_nuclear`, `erfc_nuclear`, `erfx_nuclear`, `opVop`) in full libint2
/// shell-set layout (including zero-filled cross-charge 2nd-derivative slots).
void compute1e_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws);

/// Evaluates the 1-electron shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`ev.braket() == BraKet::x_x`, `ev.deriv_order()` in `{0, 1, 2}`) into
/// row-major host buffer `out`
/// (`[ev.ncompact_shellsets(), nbf_sub_bra, nbf_sub_ket]`), matching
/// `libaoint::Evaluator::compute1_compact` (omitting identically vanishing
/// cross-charge `(C_p, C_q)` blocks with `p != q` at `deriv_order == 2` for
/// `nuclear`-family and `opVop` evaluators).
void compute1e_compact_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws);

/// Evaluates the 2-centre DF shell-slice block
/// `[bra_sh_begin, bra_sh_end) x [ket_sh_begin, ket_sh_end)` of `ev`
/// (`ev.braket() == BraKet::xs_xs`, `ev.deriv_order()` in `{0, 1, 2}`) into
/// row-major host buffer `out` (`[nshellsets(), nbf_sub_bra, nbf_sub_ket]`),
/// zero-filling any shell pairs rejected by `cutoff` / `ev.precision()` screening.
///
/// Natively accelerated on the GPU across all 11 two-body operators (`coulomb`,
/// `erf_coulomb`, `erfc_coulomb`, `erfx_coulomb`, `delta`, `cgtg`,
/// `cgtg_x_coulomb`, `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`):
///   - `deriv_order == 0` (`nsets = 1`,  `l_P, l_Q <= 7`)
///   - `deriv_order == 1` (`nsets = 6`,  `l_P, l_Q <= 6`)
///   - `deriv_order == 2` (`nsets = 21`, `l_P, l_Q <= 5`).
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
/// Natively accelerated on the GPU across all 11 two-body operators:
///   - `deriv_order == 0` (`nsets = 1`,  `l_aux <= 7, l_obs <= 6`)
///   - `deriv_order == 1` (`nsets = 9`,  `l_aux <= 6, l_obs <= 5`)
///   - `deriv_order == 2` (`nsets = 45`, `l_aux <= 5, l_obs <= 4`).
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
/// Natively accelerated on the GPU across all 11 two-body operators:
///   - `deriv_order == 0` (`nsets = 1`,  `l <= 6`)
///   - `deriv_order == 1` (`nsets = 12`, `l <= 5`)
///   - `deriv_order == 2` (`nsets = 78`, `l <= 4`).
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
