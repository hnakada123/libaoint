// SPDX-License-Identifier: Apache-2.0
//
// Host-callable internal GPU driver entry points for 1-electron operators
// (`BraKet::x_x`, `d0..d2` blocks, nuclear derivatives, and CPHF derivative matrices).

#pragma once

#include "libaoint/evaluator.h"
#include "libaoint/gpu/workspace.h"

#include <cstddef>

namespace libaoint::gpu::detail {

void compute_one_body_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    bool compact_only,
    bool out_is_device,
    Workspace& ws,
    const char* caller);

void contract_1body_deriv_gpu(
    int required_deriv,
    bool io_is_device,
    const char* caller,
    const Evaluator& ev,
    const double* D,
    double* out_buf,
    Workspace& ws,
    const int* charge_atoms);

void compute_1body_deriv1_matrices_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    bool out_is_device,
    Workspace& ws,
    const int* charge_atoms,
    const char* caller);

}  // namespace libaoint::gpu::detail
