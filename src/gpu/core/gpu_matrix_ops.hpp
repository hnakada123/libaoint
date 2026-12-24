// SPDX-License-Identifier: Apache-2.0
//
// Host-callable shared GPU utility kernel launchers (implemented in
// `src/gpu/core/ao_transform.cu`): folded Fock symmetrization, device density
// symmetry detection, device shell L1 norm builders, 2D strided column slicing,
// VJP direction envelopes, and 4-index MO tile permutation.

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

// Per-coordinate envelope `d_v_env[x] = max_dm |d_v_batch[dm * ncoords + x]|` of
// `ndens` VJP direction vectors, and its overall maximum `d_v_max[0]`.
void launch_build_vjp_coord_envelope(
    std::size_t ndens,
    std::size_t ncoords,
    const double* d_v_batch,
    double* d_v_env,
    double* d_v_max,
    cudaStream_t stream);

// Permutes the 4c Stage-4 MO tile `d_W[(p * r_len * s_len + rs) * q_len + q]` into
// `d_out[p_off + p, q_off + q, r_off + r, s_off + s]` (trailing dims `dst_nmo2..4`).
void launch_eri4c_stage4_permute(
    const double* d_W,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* d_out,
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
