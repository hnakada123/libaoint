// SPDX-License-Identifier: Apache-2.0
//
// Register-blocked & Ampere/Hopper/Blackwell (`sm_80+`) FP64 Tensor Core (DMMA
// `mma.sync.aligned.m8n8k4.row.col.f64`) shared-memory-tiled FP64 linear algebra
// kernels for `libaoint_gpu` (zero `cuBLAS` dependency; `CUDA::cudart` only):
//   1. `launch_gpu_dgemm_strided_batched` / `launch_gpu_dgemm` /
//      `launch_gpu_dgemm_indexed_e_tilde_batched`:
//      Shape-adaptive `16x64`, `32x64`, `64x32` (128-thread) and `64x64`
//      (256-thread) output tiles (`K_TILE = 16`, bank-conflict-free
//      `s_A[16][BM+1]` + `s_B[16][BN+1]` <= 16.25 KB < 48 KB Pascal `sm_61`
//      limit), executing hardware `mma.sync.aligned.m8n8k4.row.col.f64` across
//      all 4 tile shapes on `sm_80+` and register-blocked FMA on `sm_60..sm_75`,
//      supporting `N`/`T` on both `A` and `B`, `alpha`, `beta` (`beta == 0`
//      never reads `C`), arbitrary leading dimensions, and `0`-stride batch
//      broadcasting with >65535 batch chunking.
//   2. `launch_gpu_rik_outer_accum`:
//      `64x64` tiled RI-K outer-product exchange accumulation
//      `K[pl, mu, nu] += alpha * sum_{P, m} A[pl_a, P, mu, m] * B[pl_b, P, nu, m]`
//      with `sm_80+` FP64 Tensor Core (`mma.sync.aligned.m8n8k4.row.col.f64`)
//      acceleration and `sm_60+` 4x4 register-blocked FMA fallback, shared
//      across all Rys and general-operator DF / RI-K / CPHF drivers.

#pragma once

#include "cuda_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>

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

// Core device body for a single `(row0, col0)` output tile `C_b[M, N] = alpha * op(A_b) * op(B_b) + beta * C_b`
// Shared by both strided-batched DGEMM and indexed `E_tilde` batched DGEMM.
template <bool TransA, bool TransB, int BM, int BN, int Threads, int RM, int RN>
__device__ LIBAOINT_GPU_FORCEINLINE void eval_dgemm_tile_device(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const double* __restrict__ A_b,
    std::size_t lda,
    const double* __restrict__ B_b,
    std::size_t ldb,
    double beta,
    double* __restrict__ C_b,
    std::size_t ldc,
    double (&s_A)[16][BM + 1],
    double (&s_B)[16][BN + 1]) noexcept
{
    static_assert((BM / RM) * (BN / RN) == Threads, "Tile/thread decomposition mismatch");
    constexpr int kNTX = BN / RN;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(BM);
    const std::size_t col0 = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(BN);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr ((BM % 16 == 0) && (BN % 16 == 0) && (Threads % 32 == 0) &&
                  (((BM / 8) * (BN / 8)) % (Threads / 32) == 0)) {
        // Ampere / Hopper / Blackwell (`sm_80+`) FP64 Tensor Core (`mma.sync.aligned.m8n8k4`)
        // across all shape-adaptive tiles:
        //   - `<16, 64, 128>`: 4 warps (1x4), 2x2 `m8n8k4` tiles/warp
        //   - `<32, 64, 128>`: 4 warps (2x2), 2x4 `m8n8k4` tiles/warp
        //   - `<64, 32, 128>`: 4 warps (2x2), 4x2 `m8n8k4` tiles/warp
        //   - `<64, 64, 256>`: 8 warps (4x2), 2x4 `m8n8k4` tiles/warp
        constexpr int kNumWarps = Threads / 32;
        constexpr int kWarpsN = (BN >= 64 && BM == 16 && kNumWarps == 4) ? 4 : 2;
        constexpr int kWarpsM = kNumWarps / kWarpsN;
        constexpr int kWarpBM = BM / kWarpsM;
        constexpr int kWarpBN = BN / kWarpsN;
        constexpr int kWM = kWarpBM / 8;
        constexpr int kWN = kWarpBN / 8;
        static_assert(kWarpsM > 0 && kWarpsM * kWarpsN == kNumWarps, "DMMA warp grid mismatch");
        static_assert(kWM > 0 && kWM * 8 * kWarpsM == BM, "DMMA M tile mismatch");
        static_assert(kWN > 0 && kWN * 8 * kWarpsN == BN, "DMMA N tile mismatch");

        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int warp_m0 = (warp_id / kWarpsN) * kWarpBM;
        const int warp_n0 = (warp_id % kWarpsN) * kWarpBN;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;

        double d_frag[kWM][kWN][2]{};

        for (std::size_t k0 = 0; k0 < K; k0 += 16u) {
            if constexpr (!TransA) {
                for (int i = tid; i < BM * 16; i += Threads) {
                    const int r = i >> 4;
                    const int kk = i & 15;
                    const std::size_t gr = row0 + static_cast<std::size_t>(r);
                    const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                    s_A[kk][r] = (gr < M && gk < K) ? A_b[gr * lda + gk] : 0.0;
                }
            } else {
                for (int i = tid; i < 16 * BM; i += Threads) {
                    const int kk = i / BM;
                    const int r = i % BM;
                    const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                    const std::size_t gr = row0 + static_cast<std::size_t>(r);
                    s_A[kk][r] = (gk < K && gr < M) ? A_b[gk * lda + gr] : 0.0;
                }
            }
            if constexpr (!TransB) {
                for (int i = tid; i < 16 * BN; i += Threads) {
                    const int kk = i / BN;
                    const int c = i % BN;
                    const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                    const std::size_t gc = col0 + static_cast<std::size_t>(c);
                    s_B[kk][c] = (gk < K && gc < N) ? B_b[gk * ldb + gc] : 0.0;
                }
            } else {
                for (int i = tid; i < BN * 16; i += Threads) {
                    const int c = i >> 4;
                    const int kk = i & 15;
                    const std::size_t gc = col0 + static_cast<std::size_t>(c);
                    const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                    s_B[kk][c] = (gc < N && gk < K) ? B_b[gc * ldb + gk] : 0.0;
                }
            }
            __syncthreads();

            LIBAOINT_GPU_UNROLL
            for (int ks = 0; ks < 16; ks += 4) {
                double a_frag[kWM];
                double b_frag[kWN];
                LIBAOINT_GPU_UNROLL
                for (int wm = 0; wm < kWM; ++wm) {
                    a_frag[wm] = s_A[ks + tid_in_grp][warp_m0 + wm * 8 + group_id];
                }
                LIBAOINT_GPU_UNROLL
                for (int wn = 0; wn < kWN; ++wn) {
                    b_frag[wn] = s_B[ks + tid_in_grp][warp_n0 + wn * 8 + group_id];
                }
                LIBAOINT_GPU_UNROLL
                for (int wm = 0; wm < kWM; ++wm) {
                    LIBAOINT_GPU_UNROLL
                    for (int wn = 0; wn < kWN; ++wn) {
                        asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                            "{%0, %1}, {%2}, {%3}, {%0, %1};"
                            : "+d"(d_frag[wm][wn][0]), "+d"(d_frag[wm][wn][1])
                            : "d"(a_frag[wm]), "d"(b_frag[wn]));
                    }
                }
            }
            __syncthreads();
        }

        LIBAOINT_GPU_UNROLL
        for (int wm = 0; wm < kWM; ++wm) {
            const std::size_t gr = row0 + static_cast<std::size_t>(warp_m0 + wm * 8 + group_id);
            if (gr >= M) continue;
            LIBAOINT_GPU_UNROLL
            for (int wn = 0; wn < kWN; ++wn) {
                const std::size_t gc0 =
                    col0 + static_cast<std::size_t>(warp_n0 + wn * 8 + 2 * tid_in_grp);
                if (gc0 < N) {
                    double* dst = C_b + gr * ldc + gc0;
                    *dst = (beta == 0.0) ? (alpha * d_frag[wm][wn][0])
                                         : std::fma(alpha, d_frag[wm][wn][0], beta * (*dst));
                }
                if (gc0 + 1u < N) {
                    double* dst = C_b + gr * ldc + gc0 + 1u;
                    *dst = (beta == 0.0) ? (alpha * d_frag[wm][wn][1])
                                         : std::fma(alpha, d_frag[wm][wn][1], beta * (*dst));
                }
            }
        }
        return;
    }
#endif

    const int tx = tid % kNTX;
    const int ty = tid / kNTX;
    double acc[RM][RN]{};

    for (std::size_t k0 = 0; k0 < K; k0 += 16u) {
        if constexpr (!TransA) {
            for (int i = tid; i < BM * 16; i += Threads) {
                const int r = i >> 4;
                const int kk = i & 15;
                const std::size_t gr = row0 + static_cast<std::size_t>(r);
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                s_A[kk][r] = (gr < M && gk < K) ? A_b[gr * lda + gk] : 0.0;
            }
        } else {
            for (int i = tid; i < 16 * BM; i += Threads) {
                const int kk = i / BM;
                const int r = i % BM;
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                const std::size_t gr = row0 + static_cast<std::size_t>(r);
                s_A[kk][r] = (gk < K && gr < M) ? A_b[gk * lda + gr] : 0.0;
            }
        }

        if constexpr (!TransB) {
            for (int i = tid; i < 16 * BN; i += Threads) {
                const int kk = i / BN;
                const int c = i % BN;
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                const std::size_t gc = col0 + static_cast<std::size_t>(c);
                s_B[kk][c] = (gk < K && gc < N) ? B_b[gk * ldb + gc] : 0.0;
            }
        } else {
            for (int i = tid; i < BN * 16; i += Threads) {
                const int c = i >> 4;
                const int kk = i & 15;
                const std::size_t gc = col0 + static_cast<std::size_t>(c);
                const std::size_t gk = k0 + static_cast<std::size_t>(kk);
                s_B[kk][c] = (gc < N && gk < K) ? B_b[gc * ldb + gk] : 0.0;
            }
        }
        __syncthreads();

        LIBAOINT_GPU_UNROLL
        for (int kk = 0; kk < 16; ++kk) {
            double a_reg[RM];
            double b_reg[RN];
            LIBAOINT_GPU_UNROLL
            for (int ir = 0; ir < RM; ++ir) a_reg[ir] = s_A[kk][ty * RM + ir];
            LIBAOINT_GPU_UNROLL
            for (int ic = 0; ic < RN; ++ic) b_reg[ic] = s_B[kk][tx * RN + ic];
            LIBAOINT_GPU_UNROLL
            for (int ir = 0; ir < RM; ++ir) {
                LIBAOINT_GPU_UNROLL
                for (int ic = 0; ic < RN; ++ic) {
                    acc[ir][ic] = std::fma(a_reg[ir], b_reg[ic], acc[ir][ic]);
                }
            }
        }
        __syncthreads();
    }

    LIBAOINT_GPU_UNROLL
    for (int ir = 0; ir < RM; ++ir) {
        const std::size_t gr = row0 + static_cast<std::size_t>(ty * RM + ir);
        if (gr >= M) continue;
        LIBAOINT_GPU_UNROLL
        for (int ic = 0; ic < RN; ++ic) {
            const std::size_t gc = col0 + static_cast<std::size_t>(tx * RN + ic);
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

template <bool TransA, bool TransB, int BM, int BN, int Threads, int RM, int RN>
__global__ __launch_bounds__(Threads, (Threads <= 128) ? 4 : 2)
void gpu_dgemm_strided_batched_tiled_kernel(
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
    __shared__ double s_A[16][BM + 1];
    __shared__ double s_B[16][BN + 1];

    const std::size_t b_idx = batch_offset + static_cast<std::size_t>(blockIdx.z);
    eval_dgemm_tile_device<TransA, TransB, BM, BN, Threads, RM, RN>(
        M, N, K, alpha,
        A + b_idx * stride_a, lda,
        B + b_idx * stride_b, ldb,
        beta,
        C + b_idx * stride_c, ldc,
        s_A, s_B);
}

// Indexed `E_tilde` Batched DGEMM:
//   - `EIsA == false` (3c Pass 2A):
//       `C_b[M, dim_cd] = alpha * W_b[M, K_low] * E_cd_b[K_low, dim_cd] + beta * C_b`
//   - `EIsA == true`  (4c Pass 2A):
//       `C_b[dim_out, N] = alpha * (E_out_b)^T[dim_out, K_low] * W_b[K_low, N] + beta * C_b`
template <bool EIsA, int BM, int BN, int Threads, int RM, int RN>
__global__ __launch_bounds__(Threads, (Threads <= 128) ? 4 : 2)
void gpu_dgemm_indexed_e_tilde_batched_kernel(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    double alpha,
    const char* __restrict__ cands_raw,
    std::size_t cand_bytes,
    std::size_t pair_idx_byte_off,
    const char* __restrict__ shell_pairs_raw,
    std::size_t sp_bytes,
    std::size_t nprim_byte_off,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ e_tilde,
    int k_prim,
    std::size_t e_prim_stride,
    const double* __restrict__ W,
    std::size_t ldw,
    std::size_t stride_w,
    double beta,
    double* __restrict__ C,
    std::size_t ldc,
    std::size_t stride_c,
    std::size_t batch_offset)
{
    __shared__ double s_A[16][BM + 1];
    __shared__ double s_B[16][BN + 1];

    const std::size_t b_idx = batch_offset + static_cast<std::size_t>(blockIdx.z);
    const int pair_idx = *reinterpret_cast<const int*>(
        cands_raw + b_idx * cand_bytes + pair_idx_byte_off);
    const int nprims = *reinterpret_cast<const int*>(
        shell_pairs_raw + static_cast<std::size_t>(pair_idx) * sp_bytes + nprim_byte_off);
    double* C_b = C + b_idx * stride_c;

    if (k_prim >= nprims) {
        if (beta == 0.0) {
            constexpr int kNTX = BN / RN;
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid % kNTX;
            const int ty = tid / kNTX;
            const std::size_t row0 =
                static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(BM);
            const std::size_t col0 =
                static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(BN);
            LIBAOINT_GPU_UNROLL
            for (int ir = 0; ir < RM; ++ir) {
                const std::size_t gr = row0 + static_cast<std::size_t>(ty * RM + ir);
                if (gr >= M) continue;
                LIBAOINT_GPU_UNROLL
                for (int ic = 0; ic < RN; ++ic) {
                    const std::size_t gc = col0 + static_cast<std::size_t>(tx * RN + ic);
                    if (gc < N) C_b[gr * ldc + gc] = 0.0;
                }
            }
        }
        return;
    }

    const double* E_b =
        e_tilde + pair_e_offsets[pair_idx] +
        static_cast<std::int64_t>(k_prim) * static_cast<std::int64_t>(e_prim_stride);
    const double* W_b = W + b_idx * stride_w;

    if constexpr (EIsA) {
        eval_dgemm_tile_device<true, false, BM, BN, Threads, RM, RN>(
            M, N, K, alpha, E_b, M, W_b, ldw, beta, C_b, ldc, s_A, s_B);
    } else {
        eval_dgemm_tile_device<false, false, BM, BN, Threads, RM, RN>(
            M, N, K, alpha, W_b, ldw, E_b, N, beta, C_b, ldc, s_A, s_B);
    }
}

template <int BM, int BN, int Threads, int RM, int RN>
inline void launch_gpu_dgemm_strided_batched_shape(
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
    const unsigned int gx =
        static_cast<unsigned int>((N + static_cast<std::size_t>(BN - 1)) / static_cast<std::size_t>(BN));
    const unsigned int gy =
        static_cast<unsigned int>((M + static_cast<std::size_t>(BM - 1)) / static_cast<std::size_t>(BM));
    constexpr std::size_t kMaxGridZ = 65535u;

    for (std::size_t b0 = 0; b0 < batch_count; b0 += kMaxGridZ) {
        const unsigned int gz =
            static_cast<unsigned int>(std::min(kMaxGridZ, batch_count - b0));
        const dim3 grid(gx, gy, gz);
        if (!trans_a && !trans_b) {
            gpu_dgemm_strided_batched_tiled_kernel<false, false, BM, BN, Threads, RM, RN>
                <<<grid, Threads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else if (!trans_a && trans_b) {
            gpu_dgemm_strided_batched_tiled_kernel<false, true, BM, BN, Threads, RM, RN>
                <<<grid, Threads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else if (trans_a && !trans_b) {
            gpu_dgemm_strided_batched_tiled_kernel<true, false, BM, BN, Threads, RM, RN>
                <<<grid, Threads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        } else {
            gpu_dgemm_strided_batched_tiled_kernel<true, true, BM, BN, Threads, RM, RN>
                <<<grid, Threads, 0, stream>>>(
                    M, N, K, alpha, d_A, lda, stride_a, d_B, ldb, stride_b,
                    beta, d_C, ldc, stride_c, b0);
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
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
    if (M <= 20u) {
        launch_gpu_dgemm_strided_batched_shape<16, 64, 128, 2, 4>(
            trans_a, trans_b, M, N, K, alpha, d_A, lda, stride_a,
            d_B, ldb, stride_b, beta, d_C, ldc, stride_c, batch_count, stream);
    } else if (M <= 40u) {
        launch_gpu_dgemm_strided_batched_shape<32, 64, 128, 4, 4>(
            trans_a, trans_b, M, N, K, alpha, d_A, lda, stride_a,
            d_B, ldb, stride_b, beta, d_C, ldc, stride_c, batch_count, stream);
    } else if (N <= 36u) {
        launch_gpu_dgemm_strided_batched_shape<64, 32, 128, 4, 4>(
            trans_a, trans_b, M, N, K, alpha, d_A, lda, stride_a,
            d_B, ldb, stride_b, beta, d_C, ldc, stride_c, batch_count, stream);
    } else {
        launch_gpu_dgemm_strided_batched_shape<64, 64, 256, 4, 4>(
            trans_a, trans_b, M, N, K, alpha, d_A, lda, stride_a,
            d_B, ldb, stride_b, beta, d_C, ldc, stride_c, batch_count, stream);
    }
}

template <bool EIsA>
inline void launch_gpu_dgemm_indexed_e_tilde_batched(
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
    cudaStream_t stream)
{
    if (M == 0 || N == 0 || batch_count == 0 || d_C == nullptr) return;
    auto launch_shape = [&](auto bm_tag, auto bn_tag, auto th_tag, auto rm_tag, auto rn_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int Threads = decltype(th_tag)::value;
        constexpr int RM = decltype(rm_tag)::value;
        constexpr int RN = decltype(rn_tag)::value;
        const unsigned int gx =
            static_cast<unsigned int>((N + static_cast<std::size_t>(BN - 1)) / static_cast<std::size_t>(BN));
        const unsigned int gy =
            static_cast<unsigned int>((M + static_cast<std::size_t>(BM - 1)) / static_cast<std::size_t>(BM));
        constexpr std::size_t kMaxGridZ = 65535u;
        for (std::size_t b0 = 0; b0 < batch_count; b0 += kMaxGridZ) {
            const unsigned int gz =
                static_cast<unsigned int>(std::min(kMaxGridZ, batch_count - b0));
            gpu_dgemm_indexed_e_tilde_batched_kernel<EIsA, BM, BN, Threads, RM, RN>
                <<<dim3(gx, gy, gz), Threads, 0, stream>>>(
                    M, N, K, alpha,
                    static_cast<const char*>(d_cands), cand_bytes, pair_idx_byte_off,
                    static_cast<const char*>(d_shell_pairs), sp_bytes, nprim_byte_off,
                    d_pair_e_offsets, d_e_tilde, k_prim, e_prim_stride,
                    d_W, ldw, stride_w, beta, d_C, ldc, stride_c, b0);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    };
    if (M <= 20u) {
        launch_shape(std::integral_constant<int, 16>{}, std::integral_constant<int, 64>{},
                     std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{},
                     std::integral_constant<int, 4>{});
    } else if (M <= 40u) {
        launch_shape(std::integral_constant<int, 32>{}, std::integral_constant<int, 64>{},
                     std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{},
                     std::integral_constant<int, 4>{});
    } else if (N <= 36u) {
        launch_shape(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
                     std::integral_constant<int, 128>{}, std::integral_constant<int, 4>{},
                     std::integral_constant<int, 4>{});
    } else {
        launch_shape(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
                     std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{},
                     std::integral_constant<int, 4>{});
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
    const std::size_t mu0 = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t nu0 = static_cast<std::size_t>(blockIdx.x) * 64u;
    const std::size_t pl = plane_offset + static_cast<std::size_t>(blockIdx.z);

    const std::size_t p_stride_a = nbf * ld_mo_a;
    const std::size_t p_stride_b = nbf * ld_mo_b;
    const double* A_pl = d_A + (broadcast_a ? 0u : pl) * (p_cnt * p_stride_a);
    const double* B_pl = d_B + (broadcast_b ? 0u : pl) * (p_cnt * p_stride_b);
    double* K_pl = d_K + pl * (nbf * nbf);

    const std::size_t R = p_cnt * col_width;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (Threads == 256) {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int warp_m0 = (warp_id >> 1) * 16;
        const int warp_n0 = (warp_id & 1) * 32;
        const int group_id = lane >> 2;
        const int tid_in_grp = lane & 3;

        double d_frag[2][4][2]{};

        for (std::size_t r0 = 0; r0 < R; r0 += 16u) {
            for (int i = tid; i < 16 * 64; i += 256) {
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

            LIBAOINT_GPU_UNROLL
            for (int ks = 0; ks < 16; ks += 4) {
                double a_frag[2];
                double b_frag[4];
                LIBAOINT_GPU_UNROLL
                for (int wm = 0; wm < 2; ++wm) {
                    a_frag[wm] = s_L[ks + tid_in_grp][warp_m0 + wm * 8 + group_id];
                }
                LIBAOINT_GPU_UNROLL
                for (int wn = 0; wn < 4; ++wn) {
                    b_frag[wn] = s_R[ks + tid_in_grp][warp_n0 + wn * 8 + group_id];
                }
                LIBAOINT_GPU_UNROLL
                for (int wm = 0; wm < 2; ++wm) {
                    LIBAOINT_GPU_UNROLL
                    for (int wn = 0; wn < 4; ++wn) {
                        asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
                            "{%0, %1}, {%2}, {%3}, {%0, %1};"
                            : "+d"(d_frag[wm][wn][0]), "+d"(d_frag[wm][wn][1])
                            : "d"(a_frag[wm]), "d"(b_frag[wn]));
                    }
                }
            }
            __syncthreads();
        }

        LIBAOINT_GPU_UNROLL
        for (int wm = 0; wm < 2; ++wm) {
            const std::size_t gmu = mu0 + static_cast<std::size_t>(warp_m0 + wm * 8 + group_id);
            if (gmu >= nbf) continue;
            LIBAOINT_GPU_UNROLL
            for (int wn = 0; wn < 4; ++wn) {
                const std::size_t gnu0 =
                    nu0 + static_cast<std::size_t>(warp_n0 + wn * 8 + 2 * tid_in_grp);
                if (gnu0 < nbf) {
                    double* dst = K_pl + gmu * nbf + gnu0;
                    *dst = std::fma(alpha, d_frag[wm][wn][0], *dst);
                }
                if (gnu0 + 1u < nbf) {
                    double* dst = K_pl + gmu * nbf + gnu0 + 1u;
                    *dst = std::fma(alpha, d_frag[wm][wn][1], *dst);
                }
            }
        }
        return;
    }
#endif

    const int tx = tid & 15;
    const int ty = tid >> 4;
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
