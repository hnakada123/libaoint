// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for Cauchy-Schwarz diagonal
// self-bound norms (`compute_pair_schwarz_norms*`, `compute_aux_schwarz_norms*`).

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

namespace libaoint::gpu::detail {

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
