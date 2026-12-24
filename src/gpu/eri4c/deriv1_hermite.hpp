// SPDX-License-Identifier: Apache-2.0
//
// Host launcher declarations for AO-Hermite McMurchie-Davidson 4-centre
// 1st nuclear derivative contraction kernels (`deriv1_hermite.cu`).

#pragma once

#include "core/cuda_common.cuh"
#include "core/device_tables.cuh"
#include "core/workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

enum class Deriv1HermiteVariant {
    Warp4,
    Warp2,
    Block,
};

void launch_deriv1_ssss_hermite(
    unsigned int blocks,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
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
    double* d_grad_dst,
    cudaStream_t stream);

void launch_deriv1_hermite_md(
    Deriv1HermiteVariant variant,
    unsigned int blocks,
    int max_pair_ord1,
    bool prefer_bra_outer,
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
    double* d_grad_dst,
    cudaStream_t stream);

}  // namespace libaoint::gpu::detail
