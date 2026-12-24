// SPDX-License-Identifier: Apache-2.0
//
// Unified CUDA GPU 4-centre Fock contraction driver (`J`, `K`, single & batch,
// host & zero-copy device I/O) with Tier-1 (`L_total <= 4`, 1-thread/quartet)
// and Tier-2 (`L_total > 4`, 256-thread cooperative block/quartet) Direct Rys
// evaluation for Coulomb / range-separated RSH operators and seamless fallthrough
// to general isotropic two-body kernels.

#include "libaoint/gpu/contraction.h"

#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "driver_common.hpp"
#include "fock_kernels.cuh"
#include "general_2body_kernels.cuh"
#include "md_block_kernels.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kTier2FockThreads = 256;

// ---------------------------------------------------------------------------
// Step 1: GPU DSchwarz quartet screening kernel over a `(b_bra, b_ket)` window
// ---------------------------------------------------------------------------
__global__ void fock_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    double host_global_l1_max,
    double bucket_max_prod_abs_ps,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? *d_global_l1_max_opt : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    if (use_schwarz && eff_cutoff > 0.0 &&
        (bucket_max_prod_abs_ps * (4.0 * global_l1_max) < eff_cutoff)) {
        return;
    }

    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int b_rel = idx / ket_win_count;
    const int k_rel = idx % ket_win_count;
    const int bp_idx = bra_bucket_off + bra_win_begin + b_rel;
    const int kp_idx = ket_bucket_off + ket_win_begin + k_rel;

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    if (use_schwarz && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz && eff_cutoff > 0.0) {
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * dfac < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

// ---------------------------------------------------------------------------
// Step 2a: Tier-1 Low-L (`L_total <= 4`) 1-thread-per-quartet kernel
// ---------------------------------------------------------------------------
template <int La, int Lb, int Lc, int Ld>
__global__ __launch_bounds__(128) void fock_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    const QuartetTask task = tasks[tid];
    evaluate_and_scatter_tier1_quartet_device<La, Lb, Lc, Ld>(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
}

constexpr int pack_tier1_am4(int la, int lb, int lc, int ld) noexcept
{
    return (la << 9) | (lb << 6) | (lc << 3) | ld;
}

void dispatch_fock_tier1_kernel(
    int la, int lb, int lc, int ld,
    unsigned int max_tasks,
    cudaStream_t stream,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* d_D_batch,
    const std::uint8_t* d_sym_flags,
    bool single_d_is_sym,
    double* d_J_batch,
    double* d_K_batch)
{
    constexpr unsigned int kThreads = 128u;
    const unsigned int blocks = (max_tasks + kThreads - 1u) / kThreads;
    if (blocks == 0) return;

#define LIBAOINT_CASE_T1(A, B, C, D_AM) \
    case pack_tier1_am4(A, B, C, D_AM): \
        fock_tier1_kernel<A, B, C, D_AM><<<blocks, kThreads, 0, stream>>>( \
            d_tasks, d_num_tasks, d_shell_pairs, d_shells, d_prim_pairs, \
            rsh, prescale, tables, nbf, ndens, d_D_batch, d_sym_flags, \
            single_d_is_sym, d_J_batch, d_K_batch); \
        break

    switch (pack_tier1_am4(la, lb, lc, ld)) {
    LIBAOINT_CASE_T1(0, 0, 0, 0);
    LIBAOINT_CASE_T1(1, 0, 0, 0); LIBAOINT_CASE_T1(0, 1, 0, 0);
    LIBAOINT_CASE_T1(0, 0, 1, 0); LIBAOINT_CASE_T1(0, 0, 0, 1);
    LIBAOINT_CASE_T1(2, 0, 0, 0); LIBAOINT_CASE_T1(0, 2, 0, 0);
    LIBAOINT_CASE_T1(0, 0, 2, 0); LIBAOINT_CASE_T1(0, 0, 0, 2);
    LIBAOINT_CASE_T1(1, 1, 0, 0); LIBAOINT_CASE_T1(1, 0, 1, 0); LIBAOINT_CASE_T1(1, 0, 0, 1);
    LIBAOINT_CASE_T1(0, 1, 1, 0); LIBAOINT_CASE_T1(0, 1, 0, 1); LIBAOINT_CASE_T1(0, 0, 1, 1);
    LIBAOINT_CASE_T1(3, 0, 0, 0); LIBAOINT_CASE_T1(0, 3, 0, 0);
    LIBAOINT_CASE_T1(0, 0, 3, 0); LIBAOINT_CASE_T1(0, 0, 0, 3);
    LIBAOINT_CASE_T1(2, 1, 0, 0); LIBAOINT_CASE_T1(2, 0, 1, 0); LIBAOINT_CASE_T1(2, 0, 0, 1);
    LIBAOINT_CASE_T1(1, 2, 0, 0); LIBAOINT_CASE_T1(0, 2, 1, 0); LIBAOINT_CASE_T1(0, 2, 0, 1);
    LIBAOINT_CASE_T1(1, 0, 2, 0); LIBAOINT_CASE_T1(0, 1, 2, 0); LIBAOINT_CASE_T1(0, 0, 2, 1);
    LIBAOINT_CASE_T1(1, 0, 0, 2); LIBAOINT_CASE_T1(0, 1, 0, 2); LIBAOINT_CASE_T1(0, 0, 1, 2);
    LIBAOINT_CASE_T1(1, 1, 1, 0); LIBAOINT_CASE_T1(1, 1, 0, 1);
    LIBAOINT_CASE_T1(1, 0, 1, 1); LIBAOINT_CASE_T1(0, 1, 1, 1);
    LIBAOINT_CASE_T1(4, 0, 0, 0); LIBAOINT_CASE_T1(0, 4, 0, 0);
    LIBAOINT_CASE_T1(0, 0, 4, 0); LIBAOINT_CASE_T1(0, 0, 0, 4);
    LIBAOINT_CASE_T1(3, 1, 0, 0); LIBAOINT_CASE_T1(3, 0, 1, 0); LIBAOINT_CASE_T1(3, 0, 0, 1);
    LIBAOINT_CASE_T1(1, 3, 0, 0); LIBAOINT_CASE_T1(0, 3, 1, 0); LIBAOINT_CASE_T1(0, 3, 0, 1);
    LIBAOINT_CASE_T1(1, 0, 3, 0); LIBAOINT_CASE_T1(0, 1, 3, 0); LIBAOINT_CASE_T1(0, 0, 3, 1);
    LIBAOINT_CASE_T1(1, 0, 0, 3); LIBAOINT_CASE_T1(0, 1, 0, 3); LIBAOINT_CASE_T1(0, 0, 1, 3);
    LIBAOINT_CASE_T1(2, 2, 0, 0); LIBAOINT_CASE_T1(2, 0, 2, 0); LIBAOINT_CASE_T1(2, 0, 0, 2);
    LIBAOINT_CASE_T1(0, 2, 2, 0); LIBAOINT_CASE_T1(0, 2, 0, 2); LIBAOINT_CASE_T1(0, 0, 2, 2);
    LIBAOINT_CASE_T1(2, 1, 1, 0); LIBAOINT_CASE_T1(2, 1, 0, 1); LIBAOINT_CASE_T1(2, 0, 1, 1);
    LIBAOINT_CASE_T1(1, 2, 1, 0); LIBAOINT_CASE_T1(1, 2, 0, 1); LIBAOINT_CASE_T1(0, 2, 1, 1);
    LIBAOINT_CASE_T1(1, 1, 2, 0); LIBAOINT_CASE_T1(1, 0, 2, 1); LIBAOINT_CASE_T1(0, 1, 2, 1);
    LIBAOINT_CASE_T1(1, 1, 0, 2); LIBAOINT_CASE_T1(1, 0, 1, 2); LIBAOINT_CASE_T1(0, 1, 1, 2);
    LIBAOINT_CASE_T1(1, 1, 1, 1);
    default: break;
    }

#undef LIBAOINT_CASE_T1
}

// ---------------------------------------------------------------------------
// Step 2a-MD: On-Chip McMurchie-Davidson AO-Hermite Fock Kernels with Dual
//   `C_top` Separation (`5 <= L_total <= 12`, `la, lb, lc, ld <= 4`, persistent
//   or bounded chunked `d_e_tilde`, `0 B` global DRAM ERI scratch, factorized
//   `J` & `K` with 0 intra-quartet atomic serialization!).
//
//   Dual `C_top` separation splits both inner (`q`) and outer (`p`) Hermite
//   indices into `[0 .. n_low - 1]` (dense low-order `E_tilde`, 33%..75% smaller)
//   and `[n_low .. nherm - 1]` (constant sparse `tables.pair_top_csr`):
//     - Inner top order skips global `E_tilde` loads completely (and in
//       `fock_hermite_block_kernel`, is hoisted OUT of the `ii` primitive loop
//       by accumulating `s_R_top` in idle `s_TK[0..454]`).
//     - Outer top order accumulates `s_W_top` across ALL `io` outer primitives
//       and executes its Stage-2 `J`/`K` contraction ONCE per quartet after the
//       `io` loop using sparse `C_top` with 0 extra bytes of shared memory!
//
//   - `fock_hermite_4warp_kernel<512, 172>`: 4 warps = 4 quartets/block,
//     `22.4 KB` shared -> **4 blocks/SM = 160 concurrent quartets on GTX 1060!**
//   - `fock_hermite_4warp_kernel<1024, 292>`: 4 warps = 4 quartets/block,
//     `42.6 KB` shared -> **2 blocks/SM = 80 concurrent quartets on GTX 1060!**
//   - `fock_hermite_block_kernel`: 128 threads = 1 quartet/block (`<= (ff|ff)`),
//     `43.6 KB` shared -> **2 blocks/SM = 20 concurrent quartets, 0 B DRAM!**
// ---------------------------------------------------------------------------
template <int GroupSize>
__device__ LIBAOINT_GPU_FORCEINLINE void fock_hermite_sync_group_device() noexcept
{
    if constexpr (GroupSize == 32) {
        __syncwarp(0xffffffffu);
    } else {
        __syncthreads();
    }
}

__device__ inline void init_fock_hermite_tuv_device(
    int l_out,
    int l_in,
    const ::libaoint::detail::GpuHermiteTables12& H12,
    std::uint8_t s_tuv[][3]) noexcept
{
    if (threadIdx.x == 0) {
        const int max_pair_ord = (l_out > l_in) ? l_out : l_in;
        for (int ord = 0; ord <= max_pair_ord; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H12.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();
}

// Single-pass dual-`C_top` Stage-1 contraction (`4warp` kernels, 0 B extra shared):
// splits low-order dense (`q < n_low_in`) and top-order sparse (`top_in`) loops
// into disjoint register live ranges to avoid register spills at 4 blocks/SM.
template <int GroupSize>
__device__ inline void fock_hermite_stage1_dual_top_device(
    int gid,
    int dim_in,
    int l_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    bool use_top_in,
    const GpuPairTopCsr* __restrict__ top_in,
    double sigma_out,
    double sigma_in,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ g_e_in,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    if (n_low_in > 0) {
        const int n_ai_blk = (dim_in + 3) >> 2;
        const int stage1_jobs = n_ai_blk * nherm_out;
        for (int job = gid; job < stage1_jobs; job += GroupSize) {
            const int ai_blk = job / nherm_out;
            const int p = job % nherm_out;
            const int ai0 = ai_blk * 4;
            const int tp = static_cast<int>(s_tuv[p][0]);
            const int up = static_cast<int>(s_tuv[p][1]);
            const int vp = static_cast<int>(s_tuv[p][2]);
            const bool v1 = (ai0 + 1 < dim_in);
            const bool v2 = (ai0 + 2 < dim_in);
            const bool v3 = (ai0 + 3 < dim_in);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;

            for (int q = 0; q < n_low_in; ++q) {
                const int tq = static_cast<int>(s_tuv[q][0]);
                const int uq = static_cast<int>(s_tuv[q][1]);
                const int vq = static_cast<int>(s_tuv[q][2]);
                const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
                const double rv = (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
                const double* ge = g_e_in + q * dim_in + ai0;
                s0 = std::fma(gpu_ldg(ge), rv, s0);
                if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
                if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
                if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
            }

            if (p < n_low_out) {
                s_W_low[(ai0 + 0) * n_low_out + p] += s0;
                if (v1) s_W_low[(ai0 + 1) * n_low_out + p] += s1;
                if (v2) s_W_low[(ai0 + 2) * n_low_out + p] += s2;
                if (v3) s_W_low[(ai0 + 3) * n_low_out + p] += s3;
            } else {
                const int pt = p - n_low_out;
                s_W_top[(ai0 + 0) * n_top_out + pt] =
                    std::fma(sigma_out, s0, s_W_top[(ai0 + 0) * n_top_out + pt]);
                if (v1) {
                    s_W_top[(ai0 + 1) * n_top_out + pt] =
                        std::fma(sigma_out, s1, s_W_top[(ai0 + 1) * n_top_out + pt]);
                }
                if (v2) {
                    s_W_top[(ai0 + 2) * n_top_out + pt] =
                        std::fma(sigma_out, s2, s_W_top[(ai0 + 2) * n_top_out + pt]);
                }
                if (v3) {
                    s_W_top[(ai0 + 3) * n_top_out + pt] =
                        std::fma(sigma_out, s3, s_W_top[(ai0 + 3) * n_top_out + pt]);
                }
            }
        }
    }

    if (use_top_in) {
        const int stage1_jobs = dim_in * nherm_out;
        for (int job = gid; job < stage1_jobs; job += GroupSize) {
            const int ai = job / nherm_out;
            const int p = job % nherm_out;
            double tsum = 0.0;
            if (l_in == 0) {
                tsum = s_R[p];
            } else {
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const int nz_end = static_cast<int>(top_in->row_ptr[ai + 1]);
                for (int nz = static_cast<int>(top_in->row_ptr[ai]); nz < nz_end; ++nz) {
                    const int q = n_low_in + static_cast<int>(top_in->q_top[nz]);
                    const int h_pq = gpu_hermite_index(
                        tp + static_cast<int>(s_tuv[q][0]),
                        up + static_cast<int>(s_tuv[q][1]),
                        vp + static_cast<int>(s_tuv[q][2]));
                    tsum = std::fma(gpu_ldg(&top_in->val[nz]), s_R[h_pq], tsum);
                }
            }
            if (p < n_low_out) {
                s_W_low[ai * n_low_out + p] =
                    std::fma(sigma_in, tsum, s_W_low[ai * n_low_out + p]);
            } else {
                const int pt = p - n_low_out;
                s_W_top[ai * n_top_out + pt] =
                    std::fma(sigma_out * sigma_in, tsum, s_W_top[ai * n_top_out + pt]);
            }
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

// Low-order-only Stage-1 contraction (`block` kernel, `q = 0 .. n_low_in - 1`).
template <int GroupSize>
__device__ inline void fock_hermite_stage1_low_device(
    int gid,
    int dim_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    double sigma_out,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R,
    const double* __restrict__ g_e_in,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    const int n_ai_blk = (dim_in + 3) >> 2;
    const int stage1_jobs = n_ai_blk * nherm_out;
    for (int job = gid; job < stage1_jobs; job += GroupSize) {
        const int ai_blk = job / nherm_out;
        const int p = job % nherm_out;
        const int ai0 = ai_blk * 4;
        const int tp = static_cast<int>(s_tuv[p][0]);
        const int up = static_cast<int>(s_tuv[p][1]);
        const int vp = static_cast<int>(s_tuv[p][2]);
        const bool v1 = (ai0 + 1 < dim_in);
        const bool v2 = (ai0 + 2 < dim_in);
        const bool v3 = (ai0 + 3 < dim_in);
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int q = 0; q < n_low_in; ++q) {
            const int tq = static_cast<int>(s_tuv[q][0]);
            const int uq = static_cast<int>(s_tuv[q][1]);
            const int vq = static_cast<int>(s_tuv[q][2]);
            const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
            const double rv = (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
            const double* ge = g_e_in + q * dim_in + ai0;
            s0 = std::fma(gpu_ldg(ge), rv, s0);
            if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
            if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
            if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
        }
        if (p < n_low_out) {
            s_W_low[(ai0 + 0) * n_low_out + p] += s0;
            if (v1) s_W_low[(ai0 + 1) * n_low_out + p] += s1;
            if (v2) s_W_low[(ai0 + 2) * n_low_out + p] += s2;
            if (v3) s_W_low[(ai0 + 3) * n_low_out + p] += s3;
        } else {
            const int pt = p - n_low_out;
            s_W_top[(ai0 + 0) * n_top_out + pt] =
                std::fma(sigma_out, s0, s_W_top[(ai0 + 0) * n_top_out + pt]);
            if (v1) {
                s_W_top[(ai0 + 1) * n_top_out + pt] =
                    std::fma(sigma_out, s1, s_W_top[(ai0 + 1) * n_top_out + pt]);
            }
            if (v2) {
                s_W_top[(ai0 + 2) * n_top_out + pt] =
                    std::fma(sigma_out, s2, s_W_top[(ai0 + 2) * n_top_out + pt]);
            }
            if (v3) {
                s_W_top[(ai0 + 3) * n_top_out + pt] =
                    std::fma(sigma_out, s3, s_W_top[(ai0 + 3) * n_top_out + pt]);
            }
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

// Hoisted inner top-order Stage-1 contraction (`block` kernel, runs ONCE after
// the entire `ii` primitive loop using pre-summed `s_R_top[n_low_in .. nherm_L - 1]`).
template <int GroupSize>
__device__ inline void fock_hermite_stage1_top_from_rsum_device(
    int gid,
    int dim_in,
    int l_in,
    int nherm_out,
    int n_low_out,
    int n_top_out,
    int n_low_in,
    const GpuPairTopCsr* __restrict__ top_in,
    double sigma_out,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_R_top,
    double* __restrict__ s_W_low,
    double* __restrict__ s_W_top) noexcept
{
    const int stage1_jobs = dim_in * nherm_out;
    for (int job = gid; job < stage1_jobs; job += GroupSize) {
        const int ai = job / nherm_out;
        const int p = job % nherm_out;
        double tsum = 0.0;
        if (l_in == 0) {
            tsum = s_R_top[p];
        } else {
            const int tp = static_cast<int>(s_tuv[p][0]);
            const int up = static_cast<int>(s_tuv[p][1]);
            const int vp = static_cast<int>(s_tuv[p][2]);
            const int nz_end = static_cast<int>(top_in->row_ptr[ai + 1]);
            for (int nz = static_cast<int>(top_in->row_ptr[ai]); nz < nz_end; ++nz) {
                const int q = n_low_in + static_cast<int>(top_in->q_top[nz]);
                const int h_pq = gpu_hermite_index(
                    tp + static_cast<int>(s_tuv[q][0]),
                    up + static_cast<int>(s_tuv[q][1]),
                    vp + static_cast<int>(s_tuv[q][2]));
                tsum = std::fma(gpu_ldg(&top_in->val[nz]), s_R_top[h_pq], tsum);
            }
        }
        if (p < n_low_out) {
            s_W_low[ai * n_low_out + p] += tsum;
        } else {
            const int pt = p - n_low_out;
            s_W_top[ai * n_top_out + pt] =
                std::fma(sigma_out, tsum, s_W_top[ai * n_top_out + pt]);
        }
    }
    fock_hermite_sync_group_device<GroupSize>();
}

template <int GroupSize>
__device__ inline void fock_hermite_stage2_jk_device(
    int gid,
    int do1, int do2,
    int di1, int di2,
    int nherm_out,
    std::size_t off_o1, std::size_t off_o2,
    std::size_t off_i1, std::size_t off_i2,
    double scale,
    const double* __restrict__ s_W,
    const double* __restrict__ g_e_out,
    double* s_R,
    double* s_T,
    double* s_K,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch) noexcept
{
    if (nherm_out <= 0) return;
    const int dim_out = do1 * do2;
    const int dim_in = di1 * di2;
    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;
    const std::size_t mat_elems = nbf * nbf;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
        double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

        // Factorized O(dim * nherm) Coulomb J contraction (`s_R` holds v_out & u_in)
        if (J != nullptr) {
            double* v_out = s_R;
            double* u_in = s_R + nherm_out;
            for (int p = gid; p < nherm_out; p += GroupSize) {
                double sv = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    const double d_in_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                        : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    sv = std::fma(s_W[ai * nherm_out + p], d_in_s, sv);
                }
                v_out[p] = sv;

                double su = 0.0;
                const double* e_p = g_e_out + p * dim_out;
                for (int ao = 0; ao < dim_out; ++ao) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    const double d_out_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                        : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                    su = std::fma(gpu_ldg(e_p + ao), d_out_s, su);
                }
                u_in[p] = su;
            }
            fock_hermite_sync_group_device<GroupSize>();

            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                double sum = 0.0;
                for (int p = 0; p < nherm_out; ++p) {
                    sum = std::fma(gpu_ldg(g_e_out + p * dim_out + ao), v_out[p], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    gpu_atomic_add_f64(J + mu * nbf + nu, val);
                }
            }
            for (int ai = gid; ai < dim_in; ai += GroupSize) {
                double sum = 0.0;
                const double* w_ai = s_W + ai * nherm_out;
                for (int p = 0; p < nherm_out; ++p) {
                    sum = std::fma(w_ai[p], u_in[p], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    gpu_atomic_add_f64(J + kap * nbf + lam, val);
                }
            }
            fock_hermite_sync_group_device<GroupSize>();
        }

        // Factorized zero-intra-atomic Exchange K contraction
        if (K != nullptr) {
            const int k_passes = d_is_sym ? 1 : 2;
            for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                const bool trD = (kp_pass != 0);
                for (int idx = gid; idx < nK; idx += GroupSize) s_K[idx] = 0.0;
                fock_hermite_sync_group_device<GroupSize>();

                for (int p = 0; p < nherm_out; ++p) {
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_W[(c * di2 + d) * nherm_out + p], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();

                    const double* e_p = g_e_out + p * dim_out;
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = e_p + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(gpu_ldg(e_a + b), t_cb[b], kv);
                            }
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(gpu_ldg(e_p + a * do2 + b), t_ca[a], kv);
                            }
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = e_p + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(gpu_ldg(e_a + b), t_db[b], kv);
                            }
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(gpu_ldg(e_p + a * do2 + b), t_da[a], kv);
                            }
                        }
                        s_K[idx] += kv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();
                }

                for (int idx = gid; idx < nK; idx += GroupSize) {
                    const double val = scale * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0;
                    std::size_t r_i = 0;
                    if (idx < n_ca) {
                        r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                        r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                        r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    }
                    if (!trD) {
                        gpu_atomic_add_f64(K + r_o * nbf + r_i, val);
                    } else {
                        gpu_atomic_add_f64(K + r_i * nbf + r_o, val);
                    }
                }
                fock_hermite_sync_group_device<GroupSize>();
            }
        }
    }
}

// Hoisted outer top-order Stage-2 `J`/`K` contraction (runs ONCE per quartet
// AFTER the entire `io` outer primitive loop using constant sparse `top_out`
// and dead `s_W` as `s_e_top_row[dim_out]` — 0 global `E_tilde` reads!).
template <int GroupSize>
__device__ inline void fock_hermite_stage2_jk_top_device(
    int gid,
    int do1, int do2,
    int di1, int di2,
    int l_out,
    int n_top_out,
    const GpuPairTopCsr* __restrict__ top_out,
    std::size_t off_o1, std::size_t off_o2,
    std::size_t off_i1, std::size_t off_i2,
    double scale,
    const double* __restrict__ s_W_top,
    double* __restrict__ s_e_top_row,
    double* s_R,
    double* s_T,
    double* s_K,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch) noexcept
{
    if (n_top_out <= 0) return;
    const int dim_out = do1 * do2;
    const int dim_in = di1 * di2;
    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;
    const std::size_t mat_elems = nbf * nbf;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
        double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

        if (J != nullptr) {
            double* v_out = s_R;
            double* u_in = s_R + n_top_out;
            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                s_e_top_row[ao] = d_is_sym
                    ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                    : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
            }
            for (int pt = gid; pt < n_top_out; pt += GroupSize) {
                double sv = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    const double d_in_s = d_is_sym
                        ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                        : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    sv = std::fma(s_W_top[ai * n_top_out + pt], d_in_s, sv);
                }
                v_out[pt] = sv;
            }
            fock_hermite_sync_group_device<GroupSize>();

            if (l_out == 0) {
                if (gid == 0) u_in[0] = s_e_top_row[0];
            } else {
                for (int pt = gid; pt < n_top_out; pt += GroupSize) {
                    double su = 0.0;
                    for (int ao = 0; ao < dim_out; ++ao) {
                        const double d_ao = s_e_top_row[ao];
                        const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                        for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                            if (static_cast<int>(top_out->q_top[nz]) == pt) {
                                su = std::fma(gpu_ldg(&top_out->val[nz]), d_ao, su);
                            }
                        }
                    }
                    u_in[pt] = su;
                }
            }
            fock_hermite_sync_group_device<GroupSize>();

            for (int ao = gid; ao < dim_out; ao += GroupSize) {
                double sum = 0.0;
                if (l_out == 0) {
                    sum = v_out[0];
                } else {
                    const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                    for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                        sum = std::fma(
                            gpu_ldg(&top_out->val[nz]),
                            v_out[static_cast<int>(top_out->q_top[nz])],
                            sum);
                    }
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                    const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                    gpu_atomic_add_f64(J + mu * nbf + nu, val);
                }
            }
            for (int ai = gid; ai < dim_in; ai += GroupSize) {
                double sum = 0.0;
                const double* w_ai = s_W_top + ai * n_top_out;
                for (int pt = 0; pt < n_top_out; ++pt) {
                    sum = std::fma(w_ai[pt], u_in[pt], sum);
                }
                const double val = scale * sum;
                if (val != 0.0) {
                    const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                    const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                    gpu_atomic_add_f64(J + kap * nbf + lam, val);
                }
            }
            fock_hermite_sync_group_device<GroupSize>();
        }

        if (K != nullptr) {
            const int k_passes = d_is_sym ? 1 : 2;
            for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                const bool trD = (kp_pass != 0);
                for (int idx = gid; idx < nK; idx += GroupSize) s_K[idx] = 0.0;
                fock_hermite_sync_group_device<GroupSize>();

                for (int pt = 0; pt < n_top_out; ++pt) {
                    for (int ao = gid; ao < dim_out; ao += GroupSize) {
                        double cv = 0.0;
                        if (l_out == 0) {
                            cv = 1.0;
                        } else {
                            const int nz_end = static_cast<int>(top_out->row_ptr[ao + 1]);
                            for (int nz = static_cast<int>(top_out->row_ptr[ao]); nz < nz_end; ++nz) {
                                if (static_cast<int>(top_out->q_top[nz]) == pt) {
                                    cv = gpu_ldg(&top_out->val[nz]);
                                    break;
                                }
                            }
                        }
                        s_e_top_row[ao] = cv;
                    }
                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_W_top[(c * di2 + d) * n_top_out + pt], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();

                    for (int idx = gid; idx < nK; idx += GroupSize) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = s_e_top_row + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(e_a[b], t_cb[b], kv);
                            }
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(s_e_top_row[a * do2 + b], t_ca[a], kv);
                            }
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = s_e_top_row + a * do2;
                            for (int b = 0; b < do2; ++b) {
                                kv = std::fma(e_a[b], t_db[b], kv);
                            }
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) {
                                kv = std::fma(s_e_top_row[a * do2 + b], t_da[a], kv);
                            }
                        }
                        s_K[idx] += kv;
                    }
                    fock_hermite_sync_group_device<GroupSize>();
                }

                for (int idx = gid; idx < nK; idx += GroupSize) {
                    const double val = scale * s_K[idx];
                    if (val == 0.0) continue;
                    std::size_t r_o = 0;
                    std::size_t r_i = 0;
                    if (idx < n_ca) {
                        r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                        r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                    } else if (idx < n_ca + n_cb) {
                        const int loc = idx - n_ca;
                        r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                        r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                    } else if (idx < n_ca + n_cb + n_da) {
                        const int loc = idx - (n_ca + n_cb);
                        r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    } else {
                        const int loc = idx - (n_ca + n_cb + n_da);
                        r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                        r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                    }
                    if (!trD) {
                        gpu_atomic_add_f64(K + r_o * nbf + r_i, val);
                    } else {
                        gpu_atomic_add_f64(K + r_i * nbf + r_o, val);
                    }
                }
                fock_hermite_sync_group_device<GroupSize>();
            }
        }
    }
}

template <int MaxW, int MaxR>
__global__ __launch_bounds__(128, (MaxW <= 512) ? 4 : 2)
void fock_hermite_4warp_kernel(
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    int outer_e_idx_base,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    bool outer_e_low_only,
    int inner_e_idx_base,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    bool inner_e_low_only,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_W_warp[4][MaxW];
    __shared__ double s_R_warp[4][MaxR];
    __shared__ std::uint8_t s_tuv[165][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);
    init_fock_hermite_tuv_device(l_out, l_in, *tables.hermite12, s_tuv);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 4u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 4u;
    double* s_W = s_W_warp[warp_id];
    double* s_R = s_R_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i, o2 = op_entry.j;
        const int i1 = ip_entry.i, i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1], so2 = shells[o2];
        const GpuShellData si1 = shells[i1], si2 = shells[i2];
        const int do1 = so1.dim_out, do2 = so2.dim_out, dim_out = do1 * do2;
        const int di1 = si1.dim_out, di2 = si2.dim_out, dim_in = di1 * di2;
        const int nK = (di1 + di2) * (do1 + do2);

        const GpuPairTopCsr* top_out = (l_out >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  so1.l, static_cast<GpuAxisMode>(so1.axis_mode),
                  so2.l, static_cast<GpuAxisMode>(so2.axis_mode))]
            : nullptr;
        const GpuPairTopCsr* top_in = (l_in >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  si1.l, static_cast<GpuAxisMode>(si1.axis_mode),
                  si2.l, static_cast<GpuAxisMode>(si2.axis_mode))]
            : nullptr;
        const bool use_top_out = (l_out == 0) || (top_out != nullptr && top_out->valid != 0);
        const bool use_top_in = (l_in == 0) || (top_in != nullptr && top_in->valid != 0);
        const int n_low_out = use_top_out
            ? ((l_out > 0) ? gpu_num_hermite(l_out - 1) : 0)
            : nherm_out;
        const int n_top_out = nherm_out - n_low_out;
        const int n_low_in = use_top_in
            ? ((l_in > 0) ? gpu_num_hermite(l_in - 1) : 0)
            : nherm_in;

        const int w_low_total = dim_in * n_low_out;
        const int w_top_total = dim_in * n_top_out;
        double* s_W_low = s_W;
        double* s_W_top = s_W + (MaxW - w_top_total);

        const int e_out_stride = (outer_e_low_only ? n_low_out : nherm_out) * dim_out;
        const int e_in_stride = (inner_e_low_only ? n_low_in : nherm_in) * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const double in_top_sign = ((l_in & 1) != 0) ? -1.0 : 1.0;

        const std::int64_t o_e_base =
            (n_low_out > 0 && outer_e_offsets != nullptr && outer_e_tilde != nullptr)
                ? outer_e_offsets[static_cast<int>(o_pair_idx) - outer_e_idx_base]
                : -1;
        const std::int64_t i_e_base =
            (n_low_in > 0 && inner_e_offsets != nullptr && inner_e_tilde != nullptr)
                ? inner_e_offsets[static_cast<int>(i_pair_idx) - inner_e_idx_base]
                : -1;
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        for (int idx = lane; idx < w_top_total; idx += 32) s_W_top[idx] = 0.0;
        __syncwarp(0xffffffffu);

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            const double sigma_out =
                use_top_out ? (op.pref * gpu_int_pow_small(op.half_inv, l_out)) : 1.0;
            for (int idx = lane; idx < w_low_total; idx += 32) s_W_low[idx] = 0.0;
            __syncwarp(0xffffffffu);

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op.zeta * ip.zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(L_tot, rho, pq, base_pref, rsh, tables, s_R);

                const double sigma_in =
                    use_top_in ? (in_top_sign * ip.pref * gpu_int_pow_small(ip.half_inv, l_in)) : 0.0;
                const double* g_e_in = (n_low_in > 0)
                    ? (inner_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_stride)
                    : nullptr;
                fock_hermite_stage1_dual_top_device<32>(
                    lane, dim_in, l_in, nherm_out, n_low_out, n_top_out, n_low_in,
                    use_top_in, top_in, sigma_out, sigma_in,
                    s_tuv, s_R, g_e_in, s_W_low, s_W_top);
            }

            if (n_low_out > 0) {
                const double* g_e_out =
                    outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_stride;
                fock_hermite_stage2_jk_device<32>(
                    lane, do1, do2, di1, di2, n_low_out,
                    static_cast<std::size_t>(so1.bf_offset),
                    static_cast<std::size_t>(so2.bf_offset),
                    static_cast<std::size_t>(si1.bf_offset),
                    static_cast<std::size_t>(si2.bf_offset),
                    scale, s_W_low, g_e_out, s_R, s_R, s_R + nK,
                    nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
            }
        }

        if (n_top_out > 0) {
            fock_hermite_stage2_jk_top_device<32>(
                lane, do1, do2, di1, di2, l_out, n_top_out, top_out,
                static_cast<std::size_t>(so1.bf_offset),
                static_cast<std::size_t>(so2.bf_offset),
                static_cast<std::size_t>(si1.bf_offset),
                static_cast<std::size_t>(si2.bf_offset),
                scale, s_W_top, s_W, s_R, s_R, s_R + nK,
                nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
        }
    }
}

// 128-thread block-cooperative on-chip AO-Hermite Fock kernel for large quartets
// (`1024 < w_per_q <= 4116`, `nK <= 400`, `L_tot <= 12`, e.g. `(fd|dd)`..`(ff|ff)`).
// Static shared memory: `(4116 + 455 + 800 + 13) * 8 + 495 = 43,567 B < 49,152 B`!
__global__ __launch_bounds__(128, 2) void fock_hermite_block_kernel(
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    int outer_e_idx_base,
    const std::int64_t* __restrict__ outer_e_offsets,
    const double* __restrict__ outer_e_tilde,
    bool outer_e_low_only,
    int inner_e_idx_base,
    const std::int64_t* __restrict__ inner_e_offsets,
    const double* __restrict__ inner_e_tilde,
    bool inner_e_low_only,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_W[4116];
    __shared__ double s_R[455];
    __shared__ double s_TK[800];  // [0..454] reused as `s_R_top` during `ii` loop; [0..399]/[400..799] as `s_T`/`s_K` in Stage 2
    __shared__ double s_G[13];
    __shared__ std::uint8_t s_tuv[165][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const auto& H12 = *tables.hermite12;
    const int L_tot = l_out + l_in;
    const int nherm_L = gpu_num_hermite(L_tot);
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);
    init_fock_hermite_tuv_device(l_out, l_in, H12, s_tuv);

    double* s_T = s_TK;
    double* s_K = s_TK + 400;
    double* s_R_top = s_TK;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i, o2 = op_entry.j;
        const int i1 = ip_entry.i, i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1], so2 = shells[o2];
        const GpuShellData si1 = shells[i1], si2 = shells[i2];
        const int do1 = so1.dim_out, do2 = so2.dim_out, dim_out = do1 * do2;
        const int di1 = si1.dim_out, di2 = si2.dim_out, dim_in = di1 * di2;

        const GpuPairTopCsr* top_out = (l_out >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  so1.l, static_cast<GpuAxisMode>(so1.axis_mode),
                  so2.l, static_cast<GpuAxisMode>(so2.axis_mode))]
            : nullptr;
        const GpuPairTopCsr* top_in = (l_in >= 1)
            ? &tables.pair_top_csr[gpu_pair_top_csr_table_index(
                  si1.l, static_cast<GpuAxisMode>(si1.axis_mode),
                  si2.l, static_cast<GpuAxisMode>(si2.axis_mode))]
            : nullptr;
        const bool use_top_out = (l_out == 0) || (top_out != nullptr && top_out->valid != 0);
        const bool use_top_in = (l_in == 0) || (top_in != nullptr && top_in->valid != 0);
        const int n_low_out = use_top_out
            ? ((l_out > 0) ? gpu_num_hermite(l_out - 1) : 0)
            : nherm_out;
        const int n_top_out = nherm_out - n_low_out;
        const int n_low_in = use_top_in
            ? ((l_in > 0) ? gpu_num_hermite(l_in - 1) : 0)
            : nherm_in;

        const int w_low_total = dim_in * n_low_out;
        const int w_top_total = dim_in * n_top_out;
        double* s_W_low = s_W;
        double* s_W_top = s_W + (4116 - w_top_total);

        const int e_out_stride = (outer_e_low_only ? n_low_out : nherm_out) * dim_out;
        const int e_in_stride = (inner_e_low_only ? n_low_in : nherm_in) * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const double in_top_sign = ((l_in & 1) != 0) ? -1.0 : 1.0;

        const std::int64_t o_e_base =
            (n_low_out > 0 && outer_e_offsets != nullptr && outer_e_tilde != nullptr)
                ? outer_e_offsets[static_cast<int>(o_pair_idx) - outer_e_idx_base]
                : -1;
        const std::int64_t i_e_base =
            (n_low_in > 0 && inner_e_offsets != nullptr && inner_e_tilde != nullptr)
                ? inner_e_offsets[static_cast<int>(i_pair_idx) - inner_e_idx_base]
                : -1;
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        for (int idx = tid; idx < w_top_total; idx += 128) s_W_top[idx] = 0.0;
        __syncthreads();

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            const double sigma_out =
                use_top_out ? (op.pref * gpu_int_pow_small(op.half_inv, l_out)) : 1.0;
            for (int idx = tid; idx < w_low_total; idx += 128) s_W_low[idx] = 0.0;
            if (use_top_in) {
                for (int h = n_low_in + tid; h < nherm_L; h += 128) s_R_top[h] = 0.0;
            }
            __syncthreads();

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_compact12_device(
                        L_tot, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_tot, H12, s_G, pq, s_R);

                if (use_top_in) {
                    const double sigma_in =
                        in_top_sign * ip.pref * gpu_int_pow_small(ip.half_inv, l_in);
                    for (int h = n_low_in + tid; h < nherm_L; h += 128) {
                        s_R_top[h] = std::fma(sigma_in, s_R[h], s_R_top[h]);
                    }
                }

                if (n_low_in > 0) {
                    const double* g_e_in =
                        inner_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_stride;
                    fock_hermite_stage1_low_device<128>(
                        tid, dim_in, nherm_out, n_low_out, n_top_out, n_low_in,
                        sigma_out, s_tuv, s_R, g_e_in, s_W_low, s_W_top);
                } else {
                    __syncthreads();
                }
            }

            if (use_top_in) {
                fock_hermite_stage1_top_from_rsum_device<128>(
                    tid, dim_in, l_in, nherm_out, n_low_out, n_top_out, n_low_in,
                    top_in, sigma_out, s_tuv, s_R_top, s_W_low, s_W_top);
            }

            if (n_low_out > 0) {
                const double* g_e_out =
                    outer_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_stride;
                fock_hermite_stage2_jk_device<128>(
                    tid, do1, do2, di1, di2, n_low_out,
                    static_cast<std::size_t>(so1.bf_offset),
                    static_cast<std::size_t>(so2.bf_offset),
                    static_cast<std::size_t>(si1.bf_offset),
                    static_cast<std::size_t>(si2.bf_offset),
                    scale, s_W_low, g_e_out, s_R, s_T, s_K,
                    nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
            }
        }

        if (n_top_out > 0) {
            fock_hermite_stage2_jk_top_device<128>(
                tid, do1, do2, di1, di2, l_out, n_top_out, top_out,
                static_cast<std::size_t>(so1.bf_offset),
                static_cast<std::size_t>(so2.bf_offset),
                static_cast<std::size_t>(si1.bf_offset),
                static_cast<std::size_t>(si2.bf_offset),
                scale, s_W_top, s_W, s_R, s_T, s_K,
                nbf, ndens, D_batch, d_sym_flags, single_d_is_sym, J_batch, K_batch);
        }
    }
}

// ---------------------------------------------------------------------------
// Step 2b: Tier-2 Block-Cooperative PH-CYL Direct Rys + Fused 4-Axis PH Transform + Fock Scatter
// (`L_total > 4`, up to `(ii|ii)` l <= 6). Static shared memory <= 46.2 KB (< 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kTier2FockThreads) void fock_tier2_block_rys_kernel(
    int la, int lb, int lc, int ld,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch)
{
    __shared__ PhCylBlockShared sh;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    init_ph_cyl_block_tables_device<kTier2FockThreads>(la, lb, lc, ld, sh);

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* vrr_block = (global_vrr_scratch != nullptr)
        ? (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2401u)
        : nullptr;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const double* cur = eval_ph_cyl_quartet_block_device<kTier2FockThreads>(
            si, sj, sk, sl, bp_entry, kp_entry,
            prim_pairs, prim_pairs, rsh, 1.0, tables,
            sh, cart_buf, xform_buf, vrr_block);

        // Parallel 8-fold Fock scatter (`sh.vrr[0..783]` reused for `s_j_ab` coalescing)
        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int out_ab = d0 * d1;
        const int out_cd = d2 * d3;
        const int total_out = out_ab * out_cd;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);
        const std::size_t mat_elems = nbf * nbf;

        double* s_j_ab = sh.vrr;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym =
                (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
            double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
            double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

            if (J != nullptr) {
                for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kTier2FockThreads) {
                    s_j_ab[ab] = 0.0;
                }
                __syncthreads();
            }

            for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kTier2FockThreads) {
                const double g = scale * cur[idx];
                if (g == 0.0) continue;

                const int ab = idx / out_cd;
                const int cd = idx % out_cd;
                const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
                const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
                const std::size_t kap = off_k + static_cast<std::size_t>(cd / d3);
                const std::size_t lam = off_l + static_cast<std::size_t>(cd % d3);

                if (J != nullptr) {
                    const double d_ij_sum =
                        d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                                 : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                    const double d_kl_sum =
                        d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                                 : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                    gpu_atomic_add_f64(s_j_ab + ab, g * d_kl_sum);
                    gpu_atomic_add_f64(J + kap * nbf + lam, g * d_ij_sum);
                }

                if (K != nullptr) {
                    gpu_atomic_add_f64(K + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
                    gpu_atomic_add_f64(K + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
                    gpu_atomic_add_f64(K + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
                    gpu_atomic_add_f64(K + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
                    if (!d_is_sym) {
                        gpu_atomic_add_f64(K + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
                        gpu_atomic_add_f64(K + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
                        gpu_atomic_add_f64(K + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
                        gpu_atomic_add_f64(K + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
                    }
                }
            }

            if (J != nullptr) {
                __syncthreads();
                for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kTier2FockThreads) {
                    const double v = s_j_ab[ab];
                    if (v != 0.0) {
                        const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
                        const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
                        gpu_atomic_add_f64(J + mu * nbf + nu, v);
                    }
                }
                __syncthreads();
            }
        }
        if (J_batch == nullptr) {
            __syncthreads();
        }
    }
}

}  // namespace

void rys_or_general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            std::string(caller) + ": bra pair range exceeds [0, num_bra_pairs()]");
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t batch_elems = checked_mul_size(ndens, mat_elems, caller);
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }

    const bool want_J = (J_or_d_J != nullptr);
    const bool want_K = (K_or_d_K != nullptr);
    if (batch_elems > 0 && (want_J || want_K)) {
        if (D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null density matrix buffer");
        }
        if ((want_J && buffers_overlap(D_or_d_D, batch_elems, J_or_d_J, batch_elems)) ||
            (want_K && buffers_overlap(D_or_d_D, batch_elems, K_or_d_K, batch_elems)) ||
            (want_J && want_K && buffers_overlap(J_or_d_J, batch_elems, K_or_d_K, batch_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": D, J, and K buffers must not overlap");
        }
        if (!io_is_device) {
            validate_host_finite(D_or_d_D, batch_elems, "D", caller);
        }
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_fock_batch_range_gpu(
            ev, bra_pair_begin, bra_pair_end, ndens,
            D_or_d_D, J_or_d_J, K_or_d_K, io_is_device, ws, cutoff, dnorms_envelope);
        return;
    }

    if (batch_elems == 0 || (!want_J && !want_K)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        if (want_J) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                J_or_d_J, 0, batch_elems * sizeof(double), stream));
        }
        if (want_K) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                K_or_d_K, 0, batch_elems * sizeof(double), stream));
        }
    } else {
        if (want_J) std::fill_n(J_or_d_J, batch_elems, 0.0);
        if (want_K) std::fill_n(K_or_d_K, batch_elems, 0.0);
    }

    if (ev.is_zero_operator() || bra_pair_begin == bra_pair_end) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz =
        (ext_sb == nullptr) && (eff_cutoff > 0.0) &&
        (ev.screening_method() != ScreeningMethod::Invalid);

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream);

    constexpr int kMaxTaskChunk = 262144;
    GpuScratchScope fock_scope(ws_impl.scratch_arena, stream);
    QuartetTask* d_tasks = fock_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = fock_scope.alloc<unsigned int>(1u);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    const unsigned int max_md_4warp_blocks =
        static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count));
    const unsigned int max_md_block_blocks =
        static_cast<unsigned int>(std::max(1, 32 * ws_impl.multi_processor_count));

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);

    const AmBucketStats bkt = compute_am_bucket_stats(bcache);
    bool any_md_candidate = false;
    for (int b = 0; b < kNumAmBuckets; ++b) {
        if (bcache.bucket_counts[static_cast<std::size_t>(b)] <= 0) continue;
        const int la = b / (kGpuMaxL + 1);
        const int lb = b % (kGpuMaxL + 1);
        if (la <= 4 && lb <= 4 && (la + lb) >= 3) any_md_candidate = true;
    }

    const bool have_e_cache =
        any_md_candidate && bcache.ensure_e_tilde_cache(tables_view, stream);

    constexpr std::size_t kMaxFockBatchChunk = 16u;
    constexpr std::size_t kMaxDeviceDoublesCap = 64u * 1024u * 1024u;  // 512 MB cap
    const std::size_t matrices_per_dens = 1u + (want_J ? 1u : 0u) + (want_K ? 1u : 0u);
    const std::size_t elems_per_dens = mat_elems * matrices_per_dens;
    const std::size_t mem_chunk_cap =
        io_is_device
            ? kMaxFockBatchChunk
            : std::max<std::size_t>(1u, kMaxDeviceDoublesCap / std::max<std::size_t>(1u, elems_per_dens));
    const std::size_t chunk_cap = std::min(kMaxFockBatchChunk, mem_chunk_cap);

    std::vector<std::uint8_t> host_sym_flags;
    std::uint8_t* d_sym_all = nullptr;
    if (!io_is_device) {
        host_sym_flags.assign(ndens, 0u);
        for (std::size_t m = 0; m < ndens; ++m) {
            host_sym_flags[m] =
                is_exact_symmetric_host_matrix(D_or_d_D + m * mat_elems, nbf) ? 1u : 0u;
        }
    } else {
        d_sym_all = fock_scope.alloc<std::uint8_t>(ndens);
        launch_detect_device_sym_flags(ndens, nbf, D_or_d_D, d_sym_all, stream);
    }

    const int nsh = bcache.nshells;
    const std::size_t nsh2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);

    double* d_env_pair_max = nullptr;
    double* d_env_row_max = nullptr;
    if (io_is_device && dnorms_envelope != nullptr && dnorms_envelope->global_l1_max > 0.0) {
        d_env_pair_max = fock_scope.upload(
            dnorms_envelope->pair_l1.data(), dnorms_envelope->pair_l1.size());
        d_env_row_max = fock_scope.upload(
            dnorms_envelope->row_l1_max.data(), dnorms_envelope->row_l1_max.size());
    }

    for (std::size_t chunk_start = 0; chunk_start < ndens; chunk_start += chunk_cap) {
        const std::size_t chunk_ndens = std::min(chunk_cap, ndens - chunk_start);
        const std::size_t chunk_elems = chunk_ndens * mat_elems;

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);

        const double* d_D_chunk = nullptr;
        double* d_J_chunk = nullptr;
        double* d_K_chunk = nullptr;
        const std::uint8_t* d_sym_chunk = nullptr;
        const std::uint8_t* d_k_mask = nullptr;
        bool single_d_sym = false;

        const double* d_pair_max = d_env_pair_max;
        const double* d_row_max = d_env_row_max;
        const double* d_global_l1_ptr = nullptr;
        double host_global_l1 = 0.0;

        if (!io_is_device) {
            ShellBlockNorms local_dn;
            const ShellBlockNorms* dn_ptr = dnorms_envelope;
            if (dn_ptr == nullptr) {
                if (chunk_ndens == 1u) {
                    local_dn = compute_shell_block_norms(
                        basis, D_or_d_D + chunk_start * mat_elems);
                } else {
                    local_dn = compute_batch_shell_block_norms(
                        basis, chunk_ndens, D_or_d_D + chunk_start * mat_elems);
                }
                dn_ptr = &local_dn;
            }
            host_global_l1 = dn_ptr->global_l1_max;
            if (!(host_global_l1 > 0.0)) continue;

            d_D_chunk = chunk_scope.upload(D_or_d_D + chunk_start * mat_elems, chunk_elems);
            d_pair_max = chunk_scope.upload(dn_ptr->pair_l1.data(), dn_ptr->pair_l1.size());
            d_row_max = chunk_scope.upload(dn_ptr->row_l1_max.data(), dn_ptr->row_l1_max.size());

            std::uint8_t* d_sym_buf = chunk_scope.upload(
                host_sym_flags.data() + chunk_start, chunk_ndens);
            d_k_mask = d_sym_buf;
            if (chunk_ndens == 1u) {
                single_d_sym = (host_sym_flags[chunk_start] != 0u);
            } else {
                d_sym_chunk = d_sym_buf;
            }

            if (want_J) d_J_chunk = chunk_scope.zero<double>(chunk_elems);
            if (want_K) d_K_chunk = chunk_scope.zero<double>(chunk_elems);
        } else {
            d_D_chunk = D_or_d_D + chunk_start * mat_elems;
            d_J_chunk = want_J ? (J_or_d_J + chunk_start * mat_elems) : nullptr;
            d_K_chunk = want_K ? (K_or_d_K + chunk_start * mat_elems) : nullptr;
            d_sym_chunk = d_sym_all + chunk_start;
            d_k_mask = d_sym_chunk;

            if (dnorms_envelope != nullptr) {
                host_global_l1 = dnorms_envelope->global_l1_max;
                if (!(host_global_l1 > 0.0)) continue;
            } else {
                double* d_pm_mut = chunk_scope.alloc<double>(nsh2);
                double* d_rm_mut = chunk_scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
                d_pair_max = d_pm_mut;
                d_row_max = d_rm_mut;
                d_global_l1_ptr = d_rm_mut + nsh;
                launch_compute_device_shell_l1_norms(
                    nsh, nbf, chunk_ndens, bcache.d_shells.data(),
                    d_D_chunk, nullptr,
                    d_pm_mut, d_rm_mut, d_rm_mut + nsh, stream);
            }
        }

        std::size_t tier2_cart_stride = 0;
        bool tier2_scratch_ready = false;
        double* d_tier2_cart = nullptr;
        double* d_tier2_xform = nullptr;
        double* d_tier2_vrr = nullptr;
        auto ensure_tier2_rys_scratch = [&]() {
            if (tier2_scratch_ready) return;
            const int max_nc = gpu_ncart(bcache.max_l);
            tier2_cart_stride =
                static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
            d_tier2_cart = chunk_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
            d_tier2_xform = chunk_scope.alloc<double>(max_tier2_blocks * tier2_cart_stride);
            const int max_l1 = bcache.max_l + 1;
            if (max_l1 * max_l1 * max_l1 * max_l1 > kPhCylSharedVrrMaxAxis) {
                d_tier2_vrr = chunk_scope.alloc<double>(max_tier2_blocks * 3u * 2401u);
            }
            tier2_scratch_ready = true;
        };

        const double max_global_dfac = 4.0 * host_global_l1;

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const auto ub_bra = static_cast<std::size_t>(b_bra);
            const int n_bra = bcache.bucket_counts[ub_bra];
            if (n_bra <= 0) continue;
            if (bkt.max_tri[ub_bra] < bra_pair_begin ||
                bkt.min_tri[ub_bra] >= bra_pair_end) {
                continue;
            }
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);
            const double max_bra_norm = bcache.host_bucket_max_norm[ub_bra];

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const auto ub_ket = static_cast<std::size_t>(b_ket);
                const int n_ket = bcache.bucket_counts[ub_ket];
                if (n_ket <= 0) continue;
                if (bkt.min_tri[ub_ket] > bkt.max_tri[ub_bra]) {
                    continue;
                }
                const double max_ket_norm = bcache.host_bucket_max_norm[ub_ket];
                const double bkt_prod_ps = max_bra_norm * max_ket_norm * abs_ps;

                if (use_schwarz && d_global_l1_ptr == nullptr &&
                    (bkt_prod_ps * max_global_dfac < eff_cutoff)) {
                    continue;
                }

                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;

                const int bra_off = bcache.bucket_offsets[ub_bra];
                const int ket_off = bcache.bucket_offsets[ub_ket];

                const int max_dim_bra = bkt.max_d1[ub_bra] * bkt.max_d2[ub_bra];
                const int max_dim_ket = bkt.max_d1[ub_ket] * bkt.max_d2[ub_ket];
                const int max_nK =
                    (bkt.max_d1[ub_bra] + bkt.max_d2[ub_bra]) *
                    (bkt.max_d1[ub_ket] + bkt.max_d2[ub_ket]);
                const int nherm_bra = gpu_num_hermite(la + lb);
                const int nherm_ket = gpu_num_hermite(lc + ld);
                const int w_bra_out = max_dim_ket * nherm_bra;
                const int w_ket_out = max_dim_bra * nherm_ket;
                const double avg_bra_nprim = bkt.avg_npp[ub_bra];
                const double avg_ket_nprim = bkt.avg_npp[ub_ket];
                const bool all_l_le_4 = (la <= 4 && lb <= 4 && lc <= 4 && ld <= 4);

                const bool bra_fits_4wa =
                    (l_total >= 5 && l_total <= 8) &&
                    (w_bra_out <= 512) && (2 * max_nK <= 172) && (2 * nherm_bra <= 172);
                const bool ket_fits_4wa =
                    (l_total >= 5 && l_total <= 8) &&
                    (w_ket_out <= 512) && (2 * max_nK <= 172) && (2 * nherm_ket <= 172);
                const bool bra_fits_4wb =
                    (l_total >= 5 && l_total <= 10) &&
                    (w_bra_out <= 1024) && (2 * max_nK <= 292) && (2 * nherm_bra <= 292);
                const bool ket_fits_4wb =
                    (l_total >= 5 && l_total <= 10) &&
                    (w_ket_out <= 1024) && (2 * max_nK <= 292) && (2 * nherm_ket <= 292);
                const bool bra_fits_blk =
                    (l_total >= 5 && l_total <= 12) &&
                    (w_bra_out <= 4116) && (max_nK <= 400) && (2 * nherm_bra <= 455);
                const bool ket_fits_blk =
                    (l_total >= 5 && l_total <= 12) &&
                    (w_ket_out <= 4116) && (max_nK <= 400) && (2 * nherm_ket <= 455);

                auto pick_ori = [&](bool can_bra, bool can_ket) noexcept -> bool {
                    if (can_bra && can_ket) {
                        if (avg_bra_nprim != avg_ket_nprim) {
                            return avg_bra_nprim < avg_ket_nprim;
                        }
                        return w_bra_out <= w_ket_out;
                    }
                    return can_bra;
                };

                bool outer_is_bra = true;
                bool use_md_4warp_a = false;
                bool use_md_4warp_b = false;
                bool use_md_block = false;
                if (all_l_le_4 && l_total >= 5) {
                    if (bra_fits_4wa || ket_fits_4wa) {
                        const bool prefer_b_for_nprim =
                            (bra_fits_4wb && !bra_fits_4wa && ket_fits_4wa &&
                             avg_ket_nprim >= 3.0 * avg_bra_nprim) ||
                            (ket_fits_4wb && !ket_fits_4wa && bra_fits_4wa &&
                             avg_bra_nprim >= 3.0 * avg_ket_nprim);
                        if (prefer_b_for_nprim) {
                            use_md_4warp_b = true;
                            outer_is_bra = pick_ori(bra_fits_4wb, ket_fits_4wb);
                        } else {
                            use_md_4warp_a = true;
                            outer_is_bra = pick_ori(bra_fits_4wa, ket_fits_4wa);
                        }
                    } else if (bra_fits_4wb || ket_fits_4wb) {
                        use_md_4warp_b = true;
                        outer_is_bra = pick_ori(bra_fits_4wb, ket_fits_4wb);
                    } else if (bra_fits_blk || ket_fits_blk) {
                        use_md_block = true;
                        outer_is_bra = pick_ori(bra_fits_blk, ket_fits_blk);
                    }
                }
                const bool use_md_bucket =
                    use_md_4warp_a || use_md_4warp_b || use_md_block;
                const int l_out = outer_is_bra ? (la + lb) : (lc + ld);
                const int l_in = outer_is_bra ? (lc + ld) : (la + lb);

                // When the persistent basis-wide `d_e_tilde` cache overflows its byte cap,
                // keep `l <= 4, 5 <= L <= 12` quartets on the fast dual-`C_top` AO-Hermite
                // MD kernels via bounded per-window LIFO scratch chunks (<= 32 MiB/side).
                constexpr std::size_t kFockOverflowETildeDoubles = 4u * 1024u * 1024u;
                const bool chunked_e_mode = use_md_bucket && !have_e_cache;
                const bool chunk_low_only = tables_view.all_pair_top_valid;

                auto next_e_window_count = [&](int bucket_off,
                                               int win_begin,
                                               int n_total,
                                               int max_pairs,
                                               bool& single_too_large) noexcept -> int {
                    single_too_large = false;
                    const int avail = std::min(max_pairs, n_total - win_begin);
                    if (!chunked_e_mode || avail <= 0) return avail;
                    std::size_t accum = 0;
                    int cnt = 0;
                    while (cnt < avail) {
                        const std::size_t need = bcache.pair_e_tilde_doubles(
                            bucket_off + win_begin + cnt, chunk_low_only);
                        if (cnt > 0 && need > kFockOverflowETildeDoubles - accum) {
                            break;
                        }
                        if (cnt == 0 && need > kFockOverflowETildeDoubles) {
                            single_too_large = true;
                            return 1;
                        }
                        accum += need;
                        ++cnt;
                    }
                    return std::max(1, cnt);
                };

                const int ket_step = std::min(n_ket, kMaxTaskChunk);
                for (int k_win = 0; k_win < n_ket; ) {
                    bool ket_single_too_large = false;
                    const int k_cnt = next_e_window_count(
                        ket_off, k_win, n_ket, ket_step, ket_single_too_large);
                    const int bra_step = std::max(1, kMaxTaskChunk / std::max(1, k_cnt));

                    GpuScratchScope ket_e_scope(ws_impl.scratch_arena, stream);
                    DeviceBasisCache::WindowETildeView ket_e_view{};
                    if (chunked_e_mode && !ket_single_too_large) {
                        ket_e_view = bcache.build_window_e_tilde_scratch(
                            ket_off + k_win, k_cnt, chunk_low_only,
                            tables_view, ket_e_scope, stream);
                    }

                    for (int b_win = 0; b_win < n_bra; ) {
                        bool bra_single_too_large = false;
                        const int b_cnt = next_e_window_count(
                            bra_off, b_win, n_bra, bra_step, bra_single_too_large);
                        const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                        fock_scope.memset_zero(d_task_count, 1u);
                        {
                            constexpr unsigned int kScrThreads = 256u;
                            const unsigned int scr_blocks =
                                (window_pairs + kScrThreads - 1u) / kScrThreads;
                            fock_screen_bucket_window_kernel<<<
                                scr_blocks, kScrThreads, 0, stream>>>(
                                bcache.d_shell_pairs.data(),
                                bra_off, b_win, b_cnt,
                                ket_off, k_win, k_cnt,
                                bra_pair_begin, bra_pair_end,
                                nsh,
                                d_pair_max,
                                d_row_max,
                                d_global_l1_ptr,
                                host_global_l1,
                                bkt_prod_ps,
                                want_J, want_K,
                                use_schwarz, eff_cutoff, abs_ps,
                                d_tasks,
                                d_task_count);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        const bool win_can_md =
                            use_md_bucket &&
                            (!chunked_e_mode ||
                             (!ket_single_too_large && !bra_single_too_large && ket_e_view.valid));

                        GpuScratchScope bra_e_scope(ws_impl.scratch_arena, stream);
                        DeviceBasisCache::WindowETildeView bra_e_view{};
                        if (win_can_md && chunked_e_mode) {
                            if (b_bra == b_ket && b_win == k_win && b_cnt == k_cnt) {
                                bra_e_view = ket_e_view;
                            } else {
                                bra_e_view = bcache.build_window_e_tilde_scratch(
                                    bra_off + b_win, b_cnt, chunk_low_only,
                                    tables_view, bra_e_scope, stream);
                            }
                        }

                        const int o_e_idx_base = chunked_e_mode
                            ? (outer_is_bra ? bra_e_view.pair_base : ket_e_view.pair_base)
                            : 0;
                        const std::int64_t* o_e_off = chunked_e_mode
                            ? (outer_is_bra ? bra_e_view.d_pair_offsets : ket_e_view.d_pair_offsets)
                            : bcache.d_pair_e_offsets.data();
                        const double* o_e_val = chunked_e_mode
                            ? (outer_is_bra ? bra_e_view.d_e_tilde : ket_e_view.d_e_tilde)
                            : bcache.d_e_tilde.data();
                        const bool o_e_low = chunked_e_mode
                            ? (outer_is_bra ? bra_e_view.low_order_only : ket_e_view.low_order_only)
                            : false;

                        const int i_e_idx_base = chunked_e_mode
                            ? (outer_is_bra ? ket_e_view.pair_base : bra_e_view.pair_base)
                            : 0;
                        const std::int64_t* i_e_off = chunked_e_mode
                            ? (outer_is_bra ? ket_e_view.d_pair_offsets : bra_e_view.d_pair_offsets)
                            : bcache.d_pair_e_offsets.data();
                        const double* i_e_val = chunked_e_mode
                            ? (outer_is_bra ? ket_e_view.d_e_tilde : bra_e_view.d_e_tilde)
                            : bcache.d_e_tilde.data();
                        const bool i_e_low = chunked_e_mode
                            ? (outer_is_bra ? ket_e_view.low_order_only : bra_e_view.low_order_only)
                            : false;

                        if (win_can_md && use_md_4warp_a) {
                            const unsigned int blocks = std::min(
                                (window_pairs + 3u) / 4u, max_md_4warp_blocks);
                            if (blocks > 0) {
                                fock_hermite_4warp_kernel<512, 172><<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    d_tasks, d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    o_e_idx_base, o_e_off, o_e_val, o_e_low,
                                    i_e_idx_base, i_e_off, i_e_val, i_e_low,
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (win_can_md && use_md_4warp_b) {
                            const unsigned int blocks = std::min(
                                (window_pairs + 3u) / 4u, max_md_4warp_blocks);
                            if (blocks > 0) {
                                fock_hermite_4warp_kernel<1024, 292><<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    d_tasks, d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    o_e_idx_base, o_e_off, o_e_val, o_e_low,
                                    i_e_idx_base, i_e_off, i_e_val, i_e_low,
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (win_can_md && use_md_block) {
                            const unsigned int blocks = std::min(
                                window_pairs, max_md_block_blocks);
                            if (blocks > 0) {
                                fock_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    d_tasks, d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    o_e_idx_base, o_e_off, o_e_val, o_e_low,
                                    i_e_idx_base, i_e_off, i_e_val, i_e_low,
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (l_total <= 4) {
                            dispatch_fock_tier1_kernel(
                                la, lb, lc, ld,
                                window_pairs,
                                stream,
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, chunk_ndens, d_D_chunk,
                                d_sym_chunk, single_d_sym,
                                d_J_chunk, d_K_chunk);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else {
                            ensure_tier2_rys_scratch();
                            const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                            if (blocks > 0) {
                                fock_tier2_block_rys_kernel<<<
                                    blocks, kTier2FockThreads, 0, stream>>>(
                                    la, lb, lc, ld,
                                    d_tasks, d_task_count,
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk,
                                    tier2_cart_stride,
                                    d_tier2_cart,
                                    d_tier2_xform,
                                    d_tier2_vrr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                        b_win += b_cnt;
                    }
                    k_win += k_cnt;
                }
            }
        }

        if (want_J) {
            launch_symmetrize_folded_fock_batch(chunk_ndens, nbf, d_J_chunk, nullptr, stream);
            if (!io_is_device) {
                chunk_scope.copy_d2h(J_or_d_J + chunk_start * mat_elems, d_J_chunk, chunk_elems);
            }
        }
        if (want_K) {
            launch_symmetrize_folded_fock_batch(chunk_ndens, nbf, d_K_chunk, d_k_mask, stream);
            if (!io_is_device) {
                chunk_scope.copy_d2h(K_or_d_K + chunk_start * mat_elems, d_K_chunk, chunk_elems);
            }
        }
        if (!io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace detail

void contract_fock(
    const Evaluator& ev,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_fock_range(ev, 0u, ev.num_bra_pairs(), D, J, K, ws, cutoff, dnorms);
}

void contract_fock_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* D,
    double* J,
    double* K,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_fock_batch_range_gpu(
        ev, bra_pair_begin, bra_pair_end, /*ndens=*/1u,
        D, J, K, /*io_is_device=*/false,
        ws, cutoff, dnorms, "libaoint::gpu::contract_fock");
}

ShellBlockNorms compute_batch_shell_block_norms(
    const BasisContext& basis,
    std::size_t ndens,
    const double* D_batch)
{
    constexpr const char* kCaller = "libaoint::gpu::compute_batch_shell_block_norms";
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    (void)detail::checked_mul_size(ndens, mat_elems, kCaller);
    if (ndens > 0 && mat_elems > 0 && D_batch == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null density batch pointer");
    }

    ShellBlockNorms env;
    env.nshells = nsh;
    env.nbf = nbf;
    env.pair_max.assign(n * n, 0.0);
    env.pair_l1.assign(n * n, 0.0);
    env.row_max.assign(n, 0.0);
    env.row_l1_max.assign(n, 0.0);
    env.global_max = 0.0;
    env.global_l1_max = 0.0;
    if (ndens == 0 || n == 0 || mat_elems == 0) return env;

    for (std::size_t m = 0; m < ndens; ++m) {
        const ShellBlockNorms dn_m =
            compute_shell_block_norms(basis, D_batch + m * mat_elems);
        for (std::size_t idx = 0; idx < n * n; ++idx) {
            env.pair_max[idx] = std::max(env.pair_max[idx], dn_m.pair_max[idx]);
            env.pair_l1[idx] = std::max(env.pair_l1[idx], dn_m.pair_l1[idx]);
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        double rmax = 0.0;
        double rl1 = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            rmax = std::max(rmax, env.pair_max[i * n + j]);
            rl1 = std::max(rl1, env.pair_l1[i * n + j]);
        }
        env.row_max[i] = rmax;
        env.row_l1_max[i] = rl1;
        env.global_max = std::max(env.global_max, rmax);
        env.global_l1_max = std::max(env.global_l1_max, rl1);
    }
    return env;
}

void contract_fock_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    contract_fock_batch_range(
        ev, 0u, ev.num_bra_pairs(), ndens, D_batch, J_batch, K_batch,
        ws, cutoff, dnorms_envelope);
}

void contract_fock_batch_range(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_batch,
    double* K_batch,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_fock_batch_range_gpu(
        ev, bra_pair_begin, bra_pair_end, ndens,
        D_batch, J_batch, K_batch, /*io_is_device=*/false,
        ws, cutoff, dnorms_envelope, "libaoint::gpu::contract_fock_batch");
}

}  // namespace libaoint::gpu
