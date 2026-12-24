// SPDX-License-Identifier: Apache-2.0
//
// Host launcher declarations for AO-Hermite McMurchie-Davidson 4-centre
// 2nd nuclear derivative Hessian contraction kernels (`deriv2_hermite.cu`).

#pragma once

#include "core/cuda_common.cuh"
#include "core/device_tables.cuh"
#include "core/workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

enum class Deriv2HermiteVariant {
    Warp2,
    Block,
};

void launch_deriv2_hermite_md(
    Deriv2HermiteVariant variant,
    unsigned int blocks,
    int max_pair_ord2,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    const std::int64_t* d_pair_e_offsets,
    const double* d_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* d_Da,
    const double* d_Db,
    const std::uint8_t* d_sym_flags,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* d_hess_dst,
    cudaStream_t stream);

}  // namespace libaoint::gpu::detail
