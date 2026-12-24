// SPDX-License-Identifier: Apache-2.0
//
// Host-callable launch declarations for `libaoint_gpu` register-blocked &
// `sm_80+` FP64 Tensor Core (DMMA) shared-memory-tiled FP64 linear algebra
// kernels (defined once in `src/gpu/linalg.cu`; zero `cuBLAS` dependency):
//   1. `launch_gpu_dgemm_strided_batched` / `launch_gpu_dgemm` /
//      `launch_gpu_dgemm_indexed_e_tilde_batched`
//   2. `launch_gpu_rik_outer_accum`.

#pragma once

#include "core/cuda_common.cuh"

#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#ifndef LIBAOINT_GPU_UNROLL
#if defined(__NVCC__) || defined(__CUDA_ARCH__)
#define LIBAOINT_GPU_UNROLL _Pragma("unroll")
#else
#define LIBAOINT_GPU_UNROLL
#endif
#endif

#if defined(__CUDACC__) || defined(__CUDA__)

inline constexpr int kGpuLinalgThreads = 256;

void launch_gpu_dgemm_strided_batched(
    bool trans_a,
    bool trans_b,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const double* d_A,
    std::size_t lda,
    std::size_t stride_a,
    const double* d_B,
    std::size_t ldb,
    std::size_t stride_b,
    double beta,
    double* d_C,
    std::size_t ldc,
    std::size_t stride_c,
    std::size_t batch_count,
    cudaStream_t stream);

template <bool EIsA>
void launch_gpu_dgemm_indexed_e_tilde_batched(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const void* d_cands,
    std::size_t cand_bytes,
    std::size_t pair_idx_byte_off,
    const void* d_shell_pairs,
    std::size_t sp_bytes,
    std::size_t nprim_byte_off,
    const std::int64_t* d_pair_e_offsets,
    const double* d_e_tilde,
    int k_prim,
    std::size_t e_prim_stride,
    const double* d_W,
    std::size_t ldw,
    std::size_t stride_w,
    double beta,
    double* d_C,
    std::size_t ldc,
    std::size_t stride_c,
    std::size_t batch_count,
    cudaStream_t stream);

extern template void launch_gpu_dgemm_indexed_e_tilde_batched<false>(
    std::size_t, std::size_t, std::size_t, double,
    const void*, std::size_t, std::size_t,
    const void*, std::size_t, std::size_t,
    const std::int64_t*, const double*, int, std::size_t,
    const double*, std::size_t, std::size_t, double,
    double*, std::size_t, std::size_t, std::size_t, cudaStream_t);

extern template void launch_gpu_dgemm_indexed_e_tilde_batched<true>(
    std::size_t, std::size_t, std::size_t, double,
    const void*, std::size_t, std::size_t,
    const void*, std::size_t, std::size_t,
    const std::int64_t*, const double*, int, std::size_t,
    const double*, std::size_t, std::size_t, double,
    double*, std::size_t, std::size_t, std::size_t, cudaStream_t);

void launch_gpu_dgemm(
    bool trans_a,
    bool trans_b,
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const double* d_A,
    std::size_t lda,
    const double* d_B,
    std::size_t ldb,
    double beta,
    double* d_C,
    std::size_t ldc,
    cudaStream_t stream);

void launch_gpu_rik_outer_accum(
    std::size_t nplanes,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t ld_mo_a,
    std::size_t col_beg_a,
    std::size_t ld_mo_b,
    std::size_t col_beg_b,
    std::size_t col_width,
    double alpha,
    bool broadcast_a,
    bool broadcast_b,
    const double* d_A,
    const double* d_B,
    double* d_K_inout,
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
