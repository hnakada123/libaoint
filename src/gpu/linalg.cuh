// SPDX-License-Identifier: Apache-2.0
//
// Register-blocked shared-memory-tiled FP64 linear algebra kernels for
// `libaoint_gpu` (zero `cuBLAS` dependency; `CUDA::cudart` only):
//   1. `launch_gpu_dgemm_strided_batched` / `launch_gpu_dgemm`:
//      64x64 output tile per 256-thread block (4x4 FP64 register tile/thread,
//      `K_TILE = 16`, bank-conflict-free `s_A[16][65]` + `s_B[16][65]` = 16.25 KB
//      < 48 KB Pascal `sm_61` limit), supporting `N`/`T` on both `A` and `B`,
//      `alpha`, `beta` (`beta == 0` never reads `C`), arbitrary leading
//      dimensions, and `0`-stride batch broadcasting with >65535 batch chunking.
//   2. `launch_gpu_rik_outer_accum`:
//      64x64 register-blocked tiled RI-K outer-product exchange accumulation
//      `K[pl, mu, nu] += alpha * sum_{P, m} A[pl_a, P, mu, m] * B[pl_b, P, nu, m]`
//      shared across all Rys and general-operator DF / RI-K / CPHF drivers.

#pragma once

#include "cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

inline constexpr int kGpuLinalgThreads = 256;

template <bool TransA, bool TransB>
__global__ __launch_bounds__(kGpuLinalgThreads) void gpu_dgemm_strided_batched_64x64_kernel(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const double* __restrict__ A,
    std::size_t lda,
    std::size_t stride_a,
    const double* __restrict__ B,
    std::size_t ldb,
    std::size_t stride_b,
    double beta,
    double* __restrict__ C,
    std::size_t ldc,
    std::size_t stride_c,
    std::size_t batch_offset)
{
    __shared__ double s_A[16][65];
    __shared__ double s_B[16][65];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t col0 = static_cast<std::size_t>(blockIdx.x) * 64u;
    const std::size_t b_idx = batch_offset + static_cast<std::size_t>(blockIdx.z);

    const double* A_b = A + b_idx * stride_a;
    const double* B_b = B + b_idx * stride_b;
    double* C_b = C + b_idx * stride_c;

    double acc[4][4]{};

    for (std::size_t k0 = 0; k0 < K; k0 += 16u) {
        if constexpr (!TransA) {
            for (int i = tid; i < 64 * 16; i += kGpuLinalgThreads) {
                const int r = i >> 4;
                const int kk = i & 15;
                const std::size_t gr = row0 + static_cast<std::size_t>(r);
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                s_A[kk][r] = (gr < M && gk < K) ? A_b[gr * lda + gk] : 0.0;
            }
        } else {
            for (int i = tid; i < 16 * 64; i += kGpuLinalgThreads) {
                const int kk = i >> 6;
                const int r = i & 63;
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                const std::size_t gr = row0 + static_cast<std::size_t>(r);
                s_A[kk][r] = (gk < K && gr < M) ? A_b[gk * lda + gr] : 0.0;
            }
        }

        if constexpr (!TransB) {
            for (int i = tid; i < 16 * 64; i += kGpuLinalgThreads) {
                const int kk = i >> 6;
                const int c = i & 63;
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                const std::size_t gc = col0 + static_cast<std::size_t>(c);
                s_B[kk][c] = (gk < K && gc < N) ? B_b[gk * ldb + gc] : 0.0;
            }
        } else {
            for (int i = tid; i < 64 * 16; i += kGpuLinalgThreads) {
                const int c = i >> 4;
                const int kk = i & 15;
                const std::size_t gc = col0 + static_cast<std::size_t>(c);
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                s_B[kk][c] = (gc < N && gk < K) ? B_b[gc * ldb + gk] : 0.0;
            }
        }
        __syncthreads();

        for (int kk = 0; kk < 16; ++kk) {
            double a_reg[4];
            double b_reg[4];
            for (int ir = 0; ir < 4; ++ir) a_reg[ir] = s_A[kk][ty * 4 + ir];
            for (int ic = 0; ic < 4; ++ic) b_reg[ic] = s_B[kk][tx * 4 + ic];
            for (int ir = 0; ir < 4; ++ir) {
                for (int ic = 0; ic < 4; ++ic) {
                    acc[ir][ic] = std::fma(a_reg[ir], b_reg[ic], acc[ir][ic]);
                }
            }
        }
        __syncthreads();
    }

    for (int ir = 0; ir < 4; ++ir) {
        const std::size_t gr = row0 + static_cast<std::size_t>(ty * 4 + ir);
        if (gr >= M) continue;
        for (int ic = 0; ic < 4; ++ic) {
            const std::size_t gc = col0 + static_cast<std::size_t>(tx * 4 + ic);
            if (gc < N) {
                double* dst = C_b + gr * ldc + gc;
                if (beta == 0.0) {
                    *dst = alpha * acc[ir][ic];
                } else {
                    *dst = std::fma(alpha, acc[ir][ic], beta * (*dst));
                }
            }
        }
    }
}

inline void launch_gpu_dgemm_strided_batched(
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
    cudaStream_t stream)
{
    if (M == 0 || N == 0 || batch_count == 0 || d_C == nullptr) return;
    const unsigned int gx = static_cast<unsigned int>((N + 63u) / 64u);
    const unsigned int gy = static_cast<unsigned int>((M + 63u) / 64u);
    constexpr std::size_t kMaxGridZ = 65535u;

    for (std::size_t b0 = 0; b0 < batch_count; b0 += kMaxGridZ) {
        const unsigned int gz =
            static_cast<unsigned int>(std::min(kMaxGridZ, batch_count - b0));
        const dim3 grid(gx, gy, gz);
        if (!trans_a && !trans_b) {
            gpu_dgemm_strided_batched_64x64_kernel<false, false>
                <<<grid, kGpuLinalgThreads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else if (!trans_a && trans_b) {
            gpu_dgemm_strided_batched_64x64_kernel<false, true>
                <<<grid, kGpuLinalgThreads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else if (trans_a && !trans_b) {
            gpu_dgemm_strided_batched_64x64_kernel<true, false>
                <<<grid, kGpuLinalgThreads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else {
            gpu_dgemm_strided_batched_64x64_kernel<true, true>
                <<<grid, kGpuLinalgThreads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

inline void launch_gpu_dgemm(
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
    cudaStream_t stream)
{
    launch_gpu_dgemm_strided_batched(
        trans_a, trans_b, M, N, K,
        alpha, d_A, lda, 0u, d_B, ldb, 0u,
        beta, d_C, ldc, 0u, /*batch_count=*/1u, stream);
}

// ---------------------------------------------------------------------------
// 64x64 register-blocked tiled RI-K outer-product accumulation:
// `K[pl, mu, nu] += alpha * sum_{p=0..p_cnt-1, m=0..col_width-1}
//                       A[pl_a, p, mu, col_beg_a + m] * B[pl_b, p, nu, col_beg_b + m]`
// Static shared memory = `2 * 16 * 65 * 8` = 16,640 B (16.25 KB < 48 KB).
// ---------------------------------------------------------------------------

template <int Threads = kGpuLinalgThreads>
__global__ __launch_bounds__(Threads) void gpu_rik_outer_accum_64x64_kernel(
    std::size_t plane_offset,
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
    const double* __restrict__ d_A,
    const double* __restrict__ d_B,
    double* __restrict__ d_K)
{
    __shared__ double s_L[16][65];
    __shared__ double s_R[16][65];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const std::size_t mu0 = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t nu0 = static_cast<std::size_t>(blockIdx.x) * 64u;
    const std::size_t pl = plane_offset + static_cast<std::size_t>(blockIdx.z);

    const std::size_t p_stride_a = nbf * ld_mo_a;
    const std::size_t p_stride_b = nbf * ld_mo_b;
    const double* A_pl = d_A + (broadcast_a ? 0u : pl) * (p_cnt * p_stride_a);
    const double* B_pl = d_B + (broadcast_b ? 0u : pl) * (p_cnt * p_stride_b);
    double* K_pl = d_K + pl * (nbf * nbf);

    const std::size_t R = p_cnt * col_width;
    double acc[4][4]{};

    for (std::size_t r0 = 0; r0 < R; r0 += 16u) {
        for (int i = tid; i < 16 * 64; i += Threads) {
            const int rr = i >> 6;
            const int mm = i & 63;
            const std::size_t gr = r0 + static_cast<std::size_t>(rr);
            const std::size_t gmu = mu0 + static_cast<std::size_t>(mm);
            const std::size_t gnu = nu0 + static_cast<std::size_t>(mm);
            if (gr < R) {
                const std::size_t p = gr / col_width;
                const std::size_t m = gr % col_width;
                s_L[rr][mm] = (gmu < nbf)
                    ? A_pl[p * p_stride_a + gmu * ld_mo_a + col_beg_a + m]
                    : 0.0;
                s_R[rr][mm] = (gnu < nbf)
                    ? B_pl[p * p_stride_b + gnu * ld_mo_b + col_beg_b + m]
                    : 0.0;
            } else {
                s_L[rr][mm] = 0.0;
                s_R[rr][mm] = 0.0;
            }
        }
        __syncthreads();

        for (int rr = 0; rr < 16; ++rr) {
            double l_reg[4];
            double r_reg[4];
            for (int ir = 0; ir < 4; ++ir) l_reg[ir] = s_L[rr][ty * 4 + ir];
            for (int ic = 0; ic < 4; ++ic) r_reg[ic] = s_R[rr][tx * 4 + ic];
            for (int ir = 0; ir < 4; ++ir) {
                for (int ic = 0; ic < 4; ++ic) {
                    acc[ir][ic] = std::fma(l_reg[ir], r_reg[ic], acc[ir][ic]);
                }
            }
        }
        __syncthreads();
    }

    for (int ir = 0; ir < 4; ++ir) {
        const std::size_t gmu = mu0 + static_cast<std::size_t>(ty * 4 + ir);
        if (gmu >= nbf) continue;
        for (int ic = 0; ic < 4; ++ic) {
            const std::size_t gnu = nu0 + static_cast<std::size_t>(tx * 4 + ic);
            if (gnu < nbf) {
                double* dst = K_pl + gmu * nbf + gnu;
                *dst = std::fma(alpha, acc[ir][ic], *dst);
            }
        }
    }
}

inline void launch_gpu_rik_outer_accum(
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
    cudaStream_t stream)
{
    if (nplanes == 0 || p_cnt == 0 || nbf == 0 || col_width == 0 ||
        alpha == 0.0 || d_K_inout == nullptr) {
        return;
    }
    const unsigned int gx = static_cast<unsigned int>((nbf + 63u) / 64u);
    const unsigned int gy = static_cast<unsigned int>((nbf + 63u) / 64u);
    constexpr std::size_t kMaxGridZ = 65535u;
    for (std::size_t p0 = 0; p0 < nplanes; p0 += kMaxGridZ) {
        const unsigned int gz =
            static_cast<unsigned int>(std::min(kMaxGridZ, nplanes - p0));
        const dim3 grid(gx, gy, gz);
        gpu_rik_outer_accum_64x64_kernel<kGpuLinalgThreads>
            <<<grid, kGpuLinalgThreads, 0, stream>>>(
                p0, p_cnt, nbf, ld_mo_a, col_beg_a, ld_mo_b, col_beg_b, col_width,
                alpha, broadcast_a, broadcast_b, d_A, d_B, d_K_inout);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
