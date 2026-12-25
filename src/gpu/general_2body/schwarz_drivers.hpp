// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for Cauchy-Schwarz diagonal
// self-bound norms (`compute_pair_schwarz_norms*`, `compute_aux_schwarz_norms*`)
// and the automatic pair bounds of `DeviceBasisCache::prepare`.

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

#include "core/workspace_gpu.hpp"

namespace libaoint::gpu::detail {

/// `AutoPairSchwarzFn` of all 4-centre drivers: d0 norms from the GPU self-bound
/// kernel, or host `SchwarzBounds` when derivative bounds are requested too.
AutoPairSchwarz eval_auto_pair_schwarz(const AutoPairSchwarzRequest& req);

void run_pair_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

void run_aux_schwarz_norms_gpu(
    const Evaluator& ev,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

}  // namespace libaoint::gpu::detail
