// SPDX-License-Identifier: Apache-2.0
//
// Host-callable shared GPU utility kernel launchers (implemented in
// `src/gpu/ao_transform.cu`): folded Fock symmetrization, device density
// symmetry detection, device shell L1 norm builders, and 2D strided column slicing.

#pragma once

#include "core/cuda_common.cuh"
#include "core/fock_types.cuh"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

// ---------------------------------------------------------------------------
// 2. Host-callable utility kernel launchers (defined once in `ao_transform.cu`)
// ---------------------------------------------------------------------------

void launch_symmetrize_folded_fock_batch(
    std::size_t nplanes,
    std::size_t nbf,
    double* d_M_batch,
    const std::uint8_t* d_plane_mask_opt,
    cudaStream_t stream);

void launch_symmetrize_folded_fock(
    std::size_t nbf,
    double* d_M,
    cudaStream_t stream);

void launch_detect_device_sym_flags(
    std::size_t ndens,
    std::size_t nbf,
    const double* d_D_batch,
    std::uint8_t* d_sym_flags_out,
    cudaStream_t stream);

void launch_compute_device_shell_l1_norms(
    int nshells,
    std::size_t nbf,
    std::size_t ndens,
    const GpuShellData* d_shells,
    const double* d_D_batch,
    const double* d_D_beta_opt,
    double* d_pair_l1_out,
    double* d_row_l1_max_out,
    double* d_global_l1_max_out_opt,
    cudaStream_t stream);

void copy_strided_cols_device(
    std::size_t rows,
    const double* d_src,
    std::size_t src_ld,
    std::size_t src_col0,
    double* d_dst,
    std::size_t dst_ld,
    std::size_t dst_col0,
    std::size_t ncols,
    cudaStream_t stream);

void slice_matrix_cols_to_device_ptr(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    double* d_dst,
    cudaStream_t stream);

void slice_matrix_cols_to_device(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    DeviceBuffer<double>& d_dst,
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
