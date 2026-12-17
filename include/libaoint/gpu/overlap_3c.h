// SPDX-License-Identifier: Apache-2.0
//
// GPU-accelerated 3-centre 1-electron overlap integral block evaluation drivers
// (`<s1 s2 s3> = integral phi_1(r) phi_2(r) phi_3(r) d^3r`, `int3c1e` equivalent)
// mirroring `libaoint::ThreeCenterOverlapEngine` across derivative orders 0, 1, 2.

#pragma once

#include "libaoint/context.h"
#include "libaoint/gpu/workspace.h"
#include "libaoint/overlap_3c.h"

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

}  // namespace libaoint::gpu
