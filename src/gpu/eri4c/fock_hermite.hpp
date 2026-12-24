// SPDX-License-Identifier: Apache-2.0
//
// Host launcher declarations for Dual-`C_top` AO-Hermite McMurchie-Davidson
// 4-centre Fock contraction kernels (`fock_hermite.cu`).

#pragma once

#include "core/cuda_common.cuh"
#include "core/device_tables.cuh"
#include "eri4c/fock_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

enum class FockHermiteVariant {
    Warp4Small,
    Warp4Large,
    Block,
};

void launch_fock_hermite_md(
    FockHermiteVariant variant,
    unsigned int blocks,
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    int o_e_idx_base,
    const std::int64_t* o_e_off,
    const double* o_e_val,
    bool o_e_low,
    int i_e_idx_base,
    const std::int64_t* i_e_off,
    const double* i_e_val,
    bool i_e_low,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* d_D_batch,
    const std::uint8_t* d_sym_flags,
    bool single_d_is_sym,
    double* d_J_batch,
    double* d_K_batch,
    cudaStream_t stream);

}  // namespace libaoint::gpu::detail
