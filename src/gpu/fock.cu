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
inline constexpr int kTier2SharedVrrMaxAxis = 1365;  // covers up to (hh|hh): 6^4 = 1296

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
__global__ void fock_tier1_kernel(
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

template <int La, int Lb, int Lc, int Ld>
void launch_tier1_if_match(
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
    if (la == La && lb == Lb && lc == Lc && ld == Ld) {
        constexpr unsigned int kThreads = 128u;
        const unsigned int blocks = (max_tasks + kThreads - 1u) / kThreads;
        if (blocks > 0) {
            fock_tier1_kernel<La, Lb, Lc, Ld><<<blocks, kThreads, 0, stream>>>(
                d_tasks, d_num_tasks, d_shell_pairs, d_shells, d_prim_pairs,
                rsh, prescale, tables, nbf, ndens, d_D_batch, d_sym_flags,
                single_d_is_sym, d_J_batch, d_K_batch);
        }
    }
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
#define LIBAOINT_TRY_T1(A, B, C, D_AM) \
    launch_tier1_if_match<A, B, C, D_AM>( \
        la, lb, lc, ld, max_tasks, stream, d_tasks, d_num_tasks, \
        d_shell_pairs, d_shells, d_prim_pairs, rsh, prescale, tables, \
        nbf, ndens, d_D_batch, d_sym_flags, single_d_is_sym, d_J_batch, d_K_batch)

    LIBAOINT_TRY_T1(0, 0, 0, 0);
    LIBAOINT_TRY_T1(1, 0, 0, 0); LIBAOINT_TRY_T1(0, 1, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 1, 0); LIBAOINT_TRY_T1(0, 0, 0, 1);
    LIBAOINT_TRY_T1(2, 0, 0, 0); LIBAOINT_TRY_T1(0, 2, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 2, 0); LIBAOINT_TRY_T1(0, 0, 0, 2);
    LIBAOINT_TRY_T1(1, 1, 0, 0); LIBAOINT_TRY_T1(1, 0, 1, 0); LIBAOINT_TRY_T1(1, 0, 0, 1);
    LIBAOINT_TRY_T1(0, 1, 1, 0); LIBAOINT_TRY_T1(0, 1, 0, 1); LIBAOINT_TRY_T1(0, 0, 1, 1);
    LIBAOINT_TRY_T1(3, 0, 0, 0); LIBAOINT_TRY_T1(0, 3, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 3, 0); LIBAOINT_TRY_T1(0, 0, 0, 3);
    LIBAOINT_TRY_T1(2, 1, 0, 0); LIBAOINT_TRY_T1(2, 0, 1, 0); LIBAOINT_TRY_T1(2, 0, 0, 1);
    LIBAOINT_TRY_T1(1, 2, 0, 0); LIBAOINT_TRY_T1(0, 2, 1, 0); LIBAOINT_TRY_T1(0, 2, 0, 1);
    LIBAOINT_TRY_T1(1, 0, 2, 0); LIBAOINT_TRY_T1(0, 1, 2, 0); LIBAOINT_TRY_T1(0, 0, 2, 1);
    LIBAOINT_TRY_T1(1, 0, 0, 2); LIBAOINT_TRY_T1(0, 1, 0, 2); LIBAOINT_TRY_T1(0, 0, 1, 2);
    LIBAOINT_TRY_T1(1, 1, 1, 0); LIBAOINT_TRY_T1(1, 1, 0, 1);
    LIBAOINT_TRY_T1(1, 0, 1, 1); LIBAOINT_TRY_T1(0, 1, 1, 1);
    LIBAOINT_TRY_T1(4, 0, 0, 0); LIBAOINT_TRY_T1(0, 4, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 4, 0); LIBAOINT_TRY_T1(0, 0, 0, 4);
    LIBAOINT_TRY_T1(3, 1, 0, 0); LIBAOINT_TRY_T1(3, 0, 1, 0); LIBAOINT_TRY_T1(3, 0, 0, 1);
    LIBAOINT_TRY_T1(1, 3, 0, 0); LIBAOINT_TRY_T1(0, 3, 1, 0); LIBAOINT_TRY_T1(0, 3, 0, 1);
    LIBAOINT_TRY_T1(1, 0, 3, 0); LIBAOINT_TRY_T1(0, 1, 3, 0); LIBAOINT_TRY_T1(0, 0, 3, 1);
    LIBAOINT_TRY_T1(1, 0, 0, 3); LIBAOINT_TRY_T1(0, 1, 0, 3); LIBAOINT_TRY_T1(0, 0, 1, 3);
    LIBAOINT_TRY_T1(2, 2, 0, 0); LIBAOINT_TRY_T1(2, 0, 2, 0); LIBAOINT_TRY_T1(2, 0, 0, 2);
    LIBAOINT_TRY_T1(0, 2, 2, 0); LIBAOINT_TRY_T1(0, 2, 0, 2); LIBAOINT_TRY_T1(0, 0, 2, 2);
    LIBAOINT_TRY_T1(2, 1, 1, 0); LIBAOINT_TRY_T1(2, 1, 0, 1); LIBAOINT_TRY_T1(2, 0, 1, 1);
    LIBAOINT_TRY_T1(1, 2, 1, 0); LIBAOINT_TRY_T1(1, 2, 0, 1); LIBAOINT_TRY_T1(0, 2, 1, 1);
    LIBAOINT_TRY_T1(1, 1, 2, 0); LIBAOINT_TRY_T1(1, 0, 2, 1); LIBAOINT_TRY_T1(0, 1, 2, 1);
    LIBAOINT_TRY_T1(1, 1, 0, 2); LIBAOINT_TRY_T1(1, 0, 1, 2); LIBAOINT_TRY_T1(0, 1, 1, 2);
    LIBAOINT_TRY_T1(1, 1, 1, 1);

#undef LIBAOINT_TRY_T1
}

// ---------------------------------------------------------------------------
// Step 2a-MD: On-Chip McMurchie-Davidson AO-Hermite Fock Kernels
//   (`4 <= L_total <= 12`, `la, lb, lc, ld <= 4`, pre-cached `d_e_tilde`,
//    `0 B` global DRAM scratch, factorized `J` & `K` with 0 intra-quartet
//    atomic serialization!).
//
//   - `fock_hermite_4warp_kernel<512, 172>`: 4 warps = 4 quartets/block,
//     `22.4 KB` shared -> **4 blocks/SM = 160 concurrent quartets on GTX 1060!**
//   - `fock_hermite_4warp_kernel<1024, 292>`: 4 warps = 4 quartets/block,
//     `42.6 KB` shared -> **2 blocks/SM = 80 concurrent quartets on GTX 1060!**
//   - `fock_hermite_block_kernel`: 128 threads = 1 quartet/block (`<= (ff|ff)`),
//     `43.6 KB` shared -> **2 blocks/SM = 20 concurrent quartets, 0 B DRAM!**
// ---------------------------------------------------------------------------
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
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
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
    const auto& H12 = *tables.hermite12;
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);

    if (tid == 0) {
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

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 4u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 4u;
    const std::size_t mat_elems = nbf * nbf;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_W = s_W_warp[warp_id];
    double* s_R = s_R_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i;
        const int o2 = op_entry.j;
        const int i1 = ip_entry.i;
        const int i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1];
        const GpuShellData so2 = shells[o2];
        const GpuShellData si1 = shells[i1];
        const GpuShellData si2 = shells[i2];

        const int do1 = so1.dim_out;
        const int do2 = so2.dim_out;
        const int dim_out = do1 * do2;
        const int di1 = si1.dim_out;
        const int di2 = si2.dim_out;
        const int dim_in = di1 * di2;
        const int w_total = dim_in * nherm_out;
        const int e_out_sz = nherm_out * dim_out;
        const int e_in_sz = nherm_in * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
        const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
        const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
        const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

        const std::int64_t o_e_base = pair_e_offsets[o_pair_idx];
        const std::int64_t i_e_base = pair_e_offsets[i_pair_idx];
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        const int n_ai_blk = (dim_in + 3) >> 2;
        const int stage1_jobs = n_ai_blk * nherm_out;
        const int n_cb = di1 * do2;
        const int n_ca = di1 * do1;
        const int n_db = di2 * do2;
        const int n_da = di2 * do1;
        const int nK = n_cb + n_ca + n_db + n_da;

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            for (int idx = lane; idx < w_total; idx += 32) s_W[idx] = 0.0;
            __syncwarp(kFullMask);

            // Stage-1: sum all `ii` inner primitives into `s_W[dim_in, nherm_out]`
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

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = lane; job < stage1_jobs; job += 32) {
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
                    for (int q = 0; q < nherm_in; ++q) {
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
                        const double rv =
                            (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
                        const double* ge = g_e_in + q * dim_in + ai0;
                        s0 = std::fma(gpu_ldg(ge), rv, s0);
                        if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
                        if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
                        if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
                    }
                    s_W[(ai0 + 0) * nherm_out + p] += s0;
                    if (v1) s_W[(ai0 + 1) * nherm_out + p] += s1;
                    if (v2) s_W[(ai0 + 2) * nherm_out + p] += s2;
                    if (v3) s_W[(ai0 + 3) * nherm_out + p] += s3;
                }
                __syncwarp(kFullMask);
            }

            const double* g_e_out =
                d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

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
                    for (int p = lane; p < nherm_out; p += 32) {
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
                    __syncwarp(kFullMask);

                    for (int ao = lane; ao < dim_out; ao += 32) {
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
                    for (int ai = lane; ai < dim_in; ai += 32) {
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
                    __syncwarp(kFullMask);
                }

                // Factorized zero-intra-atomic Exchange K contraction (`s_R` holds T & K_loc)
                if (K != nullptr) {
                    double* s_T = s_R;
                    double* s_K = s_R + nK;
                    const int k_passes = d_is_sym ? 1 : 2;
                    for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                        const bool trD = (kp_pass != 0);
                        for (int idx = lane; idx < nK; idx += 32) s_K[idx] = 0.0;
                        __syncwarp(kFullMask);

                        for (int p = 0; p < nherm_out; ++p) {
                            // Step K1: contract `s_W[:, p]` with `D` into 4 tiny T blocks
                            for (int idx = lane; idx < nK; idx += 32) {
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
                            __syncwarp(kFullMask);

                            // Step K2: contract `E_out[p, :]` with `s_T` into `s_K`
                            const double* e_p = g_e_out + p * dim_out;
                            for (int idx = lane; idx < nK; idx += 32) {
                                double kv = 0.0;
                                if (idx < n_ca) {
                                    // k_ac[a * di1 + c]
                                    const int a = idx / di1;
                                    const int c = idx % di1;
                                    const double* t_cb = s_T + c * do2;
                                    const double* e_a = e_p + a * do2;
                                    for (int b = 0; b < do2; ++b) {
                                        kv = std::fma(gpu_ldg(e_a + b), t_cb[b], kv);
                                    }
                                } else if (idx < n_ca + n_cb) {
                                    // k_bc[b * di1 + c]
                                    const int loc = idx - n_ca;
                                    const int b = loc / di1;
                                    const int c = loc % di1;
                                    const double* t_ca = s_T + n_cb + c * do1;
                                    for (int a = 0; a < do1; ++a) {
                                        kv = std::fma(gpu_ldg(e_p + a * do2 + b), t_ca[a], kv);
                                    }
                                } else if (idx < n_ca + n_cb + n_da) {
                                    // k_ad[a * di2 + d]
                                    const int loc = idx - (n_ca + n_cb);
                                    const int a = loc / di2;
                                    const int d = loc % di2;
                                    const double* t_db = s_T + n_cb + n_ca + d * do2;
                                    const double* e_a = e_p + a * do2;
                                    for (int b = 0; b < do2; ++b) {
                                        kv = std::fma(gpu_ldg(e_a + b), t_db[b], kv);
                                    }
                                } else {
                                    // k_bd[b * di2 + d]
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
                            __syncwarp(kFullMask);
                        }

                        // Flush `s_K` ONCE per `io` (`nK` global atomics instead of `4 * dim_out * dim_in`!)
                        for (int idx = lane; idx < nK; idx += 32) {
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
                        __syncwarp(kFullMask);
                    }
                }
            }
        }
    }
}

// 128-thread block-cooperative on-chip AO-Hermite Fock kernel for large quartets
// (`1024 < w_per_q <= 4116`, `nK <= 400`, `L_tot <= 12`, e.g. `(fd|dd)`..`(ff|ff)`).
// Static shared memory: `(4116 + 455 + 400 + 400 + 13) * 8 + 495 = 43,567 B < 49,152 B`!
__global__ __launch_bounds__(128, 2) void fock_hermite_block_kernel(
    int l_out,
    int l_in,
    bool outer_is_bra,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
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
    __shared__ double s_T[400];
    __shared__ double s_K[400];
    __shared__ double s_G[13];
    __shared__ std::uint8_t s_tuv[165][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const auto& H12 = *tables.hermite12;
    const int L_tot = l_out + l_in;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_in = gpu_num_hermite(l_in);

    if (tid == 0) {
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

    const std::size_t mat_elems = nbf * nbf;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const unsigned int o_pair_idx = outer_is_bra ? task.bra_pair_idx : task.ket_pair_idx;
        const unsigned int i_pair_idx = outer_is_bra ? task.ket_pair_idx : task.bra_pair_idx;
        const GpuShellPairEntry op_entry = shell_pairs[o_pair_idx];
        const GpuShellPairEntry ip_entry = shell_pairs[i_pair_idx];
        if (op_entry.nprim_pairs <= 0 || ip_entry.nprim_pairs <= 0) continue;

        const int o1 = op_entry.i;
        const int o2 = op_entry.j;
        const int i1 = ip_entry.i;
        const int i2 = ip_entry.j;
        const GpuShellData so1 = shells[o1];
        const GpuShellData so2 = shells[o2];
        const GpuShellData si1 = shells[i1];
        const GpuShellData si2 = shells[i2];

        const int do1 = so1.dim_out;
        const int do2 = so2.dim_out;
        const int dim_out = do1 * do2;
        const int di1 = si1.dim_out;
        const int di2 = si2.dim_out;
        const int dim_in = di1 * di2;
        const int w_total = dim_in * nherm_out;
        const int e_out_sz = nherm_out * dim_out;
        const int e_in_sz = nherm_in * dim_in;

        const double deg =
            ((o1 == o2) ? 0.5 : 1.0) *
            ((i1 == i2) ? 0.5 : 1.0) *
            ((o1 == i1 && o2 == i2) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
        const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
        const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
        const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

        const std::int64_t o_e_base = pair_e_offsets[o_pair_idx];
        const std::int64_t i_e_base = pair_e_offsets[i_pair_idx];
        const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
        const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

        const int n_ai_blk = (dim_in + 3) >> 2;
        const int stage1_jobs = n_ai_blk * nherm_out;
        const int n_cb = di1 * do2;
        const int n_ca = di1 * do1;
        const int n_db = di2 * do2;
        const int n_da = di2 * do1;
        const int nK = n_cb + n_ca + n_db + n_da;

        for (int io = 0; io < op_entry.nprim_pairs; ++io) {
            const GpuRysPreparedPair op = o_pp[io];
            for (int idx = tid; idx < w_total; idx += 128) s_W[idx] = 0.0;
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
                    double g_loc[13];
                    eval_rsh_r000_compact12_device(
                        L_tot, rho, pq, base_pref, rsh, tables.boys_grid_cheb, g_loc);
                    for (int m = 0; m <= L_tot; ++m) s_G[m] = g_loc[m];
                }
                __syncthreads();

                eval_tetrahedral_hermite_r12_inplace_block_device(L_tot, H12, s_G, pq, s_R);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                for (int job = tid; job < stage1_jobs; job += 128) {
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
                    for (int q = 0; q < nherm_in; ++q) {
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        const int h_pq = gpu_hermite_index(tp + tq, up + uq, vp + vq);
                        const double rv =
                            (((tq + uq + vq) & 1) != 0) ? -s_R[h_pq] : s_R[h_pq];
                        const double* ge = g_e_in + q * dim_in + ai0;
                        s0 = std::fma(gpu_ldg(ge), rv, s0);
                        if (v1) s1 = std::fma(gpu_ldg(ge + 1), rv, s1);
                        if (v2) s2 = std::fma(gpu_ldg(ge + 2), rv, s2);
                        if (v3) s3 = std::fma(gpu_ldg(ge + 3), rv, s3);
                    }
                    s_W[(ai0 + 0) * nherm_out + p] += s0;
                    if (v1) s_W[(ai0 + 1) * nherm_out + p] += s1;
                    if (v2) s_W[(ai0 + 2) * nherm_out + p] += s2;
                    if (v3) s_W[(ai0 + 3) * nherm_out + p] += s3;
                }
                __syncthreads();
            }

            const double* g_e_out =
                d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

            for (std::size_t dm = 0; dm < ndens; ++dm) {
                const double* D = D_batch + dm * mat_elems;
                const bool d_is_sym =
                    (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
                double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
                double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

                if (J != nullptr) {
                    double* v_out = s_R;
                    double* u_in = s_R + nherm_out;
                    for (int p = tid; p < nherm_out; p += 128) {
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
                    __syncthreads();

                    for (int ao = tid; ao < dim_out; ao += 128) {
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
                    for (int ai = tid; ai < dim_in; ai += 128) {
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
                    __syncthreads();
                }

                if (K != nullptr) {
                    const int k_passes = d_is_sym ? 1 : 2;
                    for (int kp_pass = 0; kp_pass < k_passes; ++kp_pass) {
                        const bool trD = (kp_pass != 0);
                        for (int idx = tid; idx < nK; idx += 128) s_K[idx] = 0.0;
                        __syncthreads();

                        for (int p = 0; p < nherm_out; ++p) {
                            for (int idx = tid; idx < nK; idx += 128) {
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
                            __syncthreads();

                            const double* e_p = g_e_out + p * dim_out;
                            for (int idx = tid; idx < nK; idx += 128) {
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
                            __syncthreads();
                        }

                        for (int idx = tid; idx < nK; idx += 128) {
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
                        __syncthreads();
                    }
                }
            }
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
    __shared__ double s_vrr[3 * kTier2SharedVrrMaxAxis];
    __shared__ double s_rot[3][3];
    __shared__ std::uint16_t s_bra_x[784];
    __shared__ std::uint16_t s_bra_y[784];
    __shared__ std::uint16_t s_bra_z[784];
    __shared__ std::uint16_t s_ket_x[784];
    __shared__ std::uint16_t s_ket_y[784];
    __shared__ std::uint16_t s_ket_z[784];
    __shared__ std::uint16_t s_rep_of_ab[784];
    __shared__ std::uint16_t s_ket_perm[784];
    __shared__ std::uint16_t s_rab_even_off[50];
    __shared__ std::uint16_t s_rab_odd_off[50];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;
    __shared__ int s_nRepAB;
    __shared__ int s_nRepAB_even;
    __shared__ int s_nCD_even;
    __shared__ bool s_is_coplanar;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int mmax = la + lb;
    const int nmax = lc + ld;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nAB = na * nb;
    const int nCD = nc * nd;
    const int ncart_4 = nAB * nCD;
    const int nroots = (mmax + nmax) / 2 + 1;

    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;
    const int prod_l1 = (ld + 1) * s_l;

    const int s_k_x = mmax + 1;
    const int s_l_x = (lc + 1) * s_k_x;
    const int len_x = (ld + 1) * s_l_x;
    const int len_y = (nmax + 1) * (mmax + 1);
    const int total_vrr = len_x + len_y + prod_l1;

    // Build `(la, lb, lc, ld)`-invariant PH-CYL representative & parity tables ONCE per block!
    if (tid == 0) {
        int epos = 0;
        for (int za = 0; za <= la; ++za) {
            for (int zb = 0; zb <= lb; ++zb) {
                const int rem = mmax - za - zb;
                s_rab_even_off[za * (lb + 1) + zb] = static_cast<std::uint16_t>(epos);
                epos += (rem >> 1) + 1;
            }
        }
        s_nRepAB_even = epos;
        int opos = epos;
        for (int za = 0; za <= la; ++za) {
            for (int zb = 0; zb <= lb; ++zb) {
                const int rem = mmax - za - zb;
                s_rab_odd_off[za * (lb + 1) + zb] = static_cast<std::uint16_t>(opos);
                opos += (rem + 1) >> 1;
            }
        }
        s_nRepAB = opos;

        int ke = 0;
        int ko = nCD;
        for (int cd = 0; cd < nCD; ++cd) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            const int ny = static_cast<int>(cc.ly) + static_cast<int>(cdv.ly);
            const int rcd = ((ny & 1) == 0) ? (ke++) : (--ko);
            s_ket_perm[cd] = static_cast<std::uint16_t>(rcd);
            s_ket_x[rcd] = static_cast<std::uint16_t>(cdv.lx * s_l_x + cc.lx * s_k_x);
            s_ket_y[rcd] = static_cast<std::uint16_t>(ny * (mmax + 1));
            s_ket_z[rcd] = static_cast<std::uint16_t>(cdv.lz * s_l + cc.lz * s_k);
        }
        s_nCD_even = ke;
    }
    __syncthreads();

    for (int ab = tid; ab < nAB; ab += kTier2FockThreads) {
        const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
        const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
        const int mx = static_cast<int>(ca.lx) + static_cast<int>(cb.lx);
        const int my = static_cast<int>(ca.ly) + static_cast<int>(cb.ly);
        const int zab = static_cast<int>(ca.lz) * (lb + 1) + static_cast<int>(cb.lz);
        const int rab =
            static_cast<int>(((my & 1) == 0) ? s_rab_even_off[zab] : s_rab_odd_off[zab]) +
            (mx >> 1);
        s_rep_of_ab[ab] = static_cast<std::uint16_t>(rab);
        s_bra_x[rab] = static_cast<std::uint16_t>(mx);
        s_bra_y[rab] = static_cast<std::uint16_t>(my);
        s_bra_z[rab] = static_cast<std::uint16_t>(cb.lz * s_j + ca.lz);
    }
    __syncthreads();

    const int nRepAB = s_nRepAB;
    const int nRepAB_even = s_nRepAB_even;
    const int nCD_even = s_nCD_even;
    const int nRep4 = nRepAB * nCD;
    const int n_ee = nRepAB_even * nCD_even;
    const int nCD_odd = nCD - nCD_even;
    const int n_oo = (nRepAB - nRepAB_even) * nCD_odd;
    const int n_cop_tot = n_ee + n_oo;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    const bool use_shared_vrr = (total_vrr <= 3 * kTier2SharedVrrMaxAxis);
    double* vrr_base = use_shared_vrr
                           ? s_vrr
                           : (global_vrr_scratch +
                              static_cast<std::size_t>(blockIdx.x) * 3u * 2401u);
    double* Ix = vrr_base;
    double* Iy = vrr_base + len_x;
    double* Iz = vrr_base + len_x + len_y;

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

        if (tid == 0) {
            bool cop = false;
            compute_ph_rotation_device(
                si.center, sj.center, sk.center, sl.center, s_rot, cop);
            s_is_coplanar = cop;
        }
        for (int idx = tid; idx < nRep4; idx += kTier2FockThreads) {
            cart_buf[idx] = 0.0;
        }
        __syncthreads();
        const bool is_coplanar = s_is_coplanar;

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            const double bp_m1_z =
                s_rot[2][0] * bp.minus_first[0] +
                s_rot[2][1] * bp.minus_first[1] +
                s_rot[2][2] * bp.minus_first[2];
            const double bp_m2_z =
                s_rot[2][0] * bp.minus_second[0] +
                s_rot[2][1] * bp.minus_second[1] +
                s_rot[2][2] * bp.minus_second[2];

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double dg0 = bp.center[0] - kp.center[0];
                const double dg1 = bp.center[1] - kp.center[1];
                const double dg2 = bp.center[2] - kp.center[2];
                const double pqx = s_rot[0][0] * dg0 + s_rot[0][1] * dg1 + s_rot[0][2] * dg2;
                const double pqy = is_coplanar
                    ? 0.0
                    : (s_rot[1][0] * dg0 + s_rot[1][1] * dg1 + s_rot[1][2] * dg2);
                const double pqz = s_rot[2][0] * dg0 + s_rot[2][1] * dg1 + s_rot[2][2] * dg2;

                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (bp.zeta * kp.zeta) * ex41;
                const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
                const double T = rho * (dg0 * dg0 + dg1 * dg1 + dg2 * dg2);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };
                const double kp_m1_x =
                    s_rot[0][0] * kp.minus_first[0] +
                    s_rot[0][1] * kp.minus_first[1] +
                    s_rot[0][2] * kp.minus_first[2];
                const double kp_m2_x =
                    s_rot[0][0] * kp.minus_second[0] +
                    s_rot[0][1] * kp.minus_second[1] +
                    s_rot[0][2] * kp.minus_second[2];
                const double kp_m1_z =
                    s_rot[2][0] * kp.minus_first[0] +
                    s_rot[2][1] * kp.minus_first[1] +
                    s_rot[2][2] * kp.minus_first[2];
                const double kp_m2_z =
                    s_rot[2][0] * kp.minus_second[0] +
                    s_rot[2][1] * kp.minus_second[1] +
                    s_rot[2][2] * kp.minus_second[2];

                for (int r = 0; r < total_roots; ++r) {
                    if (tid < 3) {
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        if (tid == 0) {
                            build_rys_vrr_1d_ph_device(
                                mmax, 0, lc, ld, 1.0,
                                std::fma(cx[0], tr, kp_m1_x),
                                std::fma(cx[0], tr, kp_m2_x),
                                -cpx[0] * tr, 0.0,
                                b10, b00, bp01, Ix);
                        } else if (tid == 1) {
                            build_rys_vrr_1d_ph_device(
                                mmax, 0, nmax, 0, s_prefW[r],
                                cx[1] * tr, 0.0,
                                -cpx[1] * tr, 0.0,
                                b10, b00, bp01, Iy);
                        } else {
                            build_rys_vrr_1d_ph_device(
                                la, lb, lc, ld, 1.0,
                                std::fma(cx[2], tr, kp_m1_z),
                                std::fma(cx[2], tr, kp_m2_z),
                                std::fma(-cpx[2], tr, bp_m1_z),
                                std::fma(-cpx[2], tr, bp_m2_z),
                                b10, b00, bp01, Iz);
                        }
                    }
                    __syncthreads();

                    if (is_coplanar) {
                        for (int idx = tid; idx < n_cop_tot; idx += kTier2FockThreads) {
                            int rab = 0;
                            int rcd = 0;
                            if (idx < n_ee) {
                                rab = idx / nCD_even;
                                rcd = idx % nCD_even;
                            } else {
                                const int rem_idx = idx - n_ee;
                                rab = nRepAB_even + (rem_idx / nCD_odd);
                                rcd = nCD_even + (rem_idx % nCD_odd);
                            }
                            const double vx = Ix[s_ket_x[rcd] + s_bra_x[rab]];
                            const double vy = Iy[s_ket_y[rcd] + s_bra_y[rab]];
                            const double vz = Iz[s_ket_z[rcd] + s_bra_z[rab]];
                            const int dst_i = rab * nCD + rcd;
                            cart_buf[dst_i] = std::fma(vx * vy, vz, cart_buf[dst_i]);
                        }
                    } else {
                        for (int idx = tid; idx < nRep4; idx += kTier2FockThreads) {
                            const int rab = idx / nCD;
                            const int rcd = idx % nCD;
                            const double vx = Ix[s_ket_x[rcd] + s_bra_x[rab]];
                            const double vy = Iy[s_ket_y[rcd] + s_bra_y[rab]];
                            const double vz = Iz[s_ket_z[rcd] + s_bra_z[rab]];
                            cart_buf[idx] = std::fma(vx * vy, vz, cart_buf[idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int idx = tid; idx < ncart_4; idx += kTier2FockThreads) {
            const int ab = idx / nCD;
            const int cd = idx % nCD;
            xform_buf[idx] = cart_buf[
                static_cast<int>(s_rep_of_ab[ab]) * nCD +
                static_cast<int>(s_ket_perm[cd])];
        }
        __syncthreads();

        const double* cur = block_ph_transform_4axis_scaled_device(
            s_rot, la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            1.0, *tables.fused_xform, s_vrr, xform_buf, cart_buf);

        // Parallel 8-fold Fock scatter (`s_vrr[0..783]` reused for `s_j_ab` coalescing)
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

        double* s_j_ab = s_vrr;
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
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk), stream);
    ws_impl.d_task_count.ensure(1u, stream);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    const unsigned int max_md_4warp_blocks =
        static_cast<unsigned int>(std::max(1, 64 * ws_impl.multi_processor_count));
    const unsigned int max_md_block_blocks =
        static_cast<unsigned int>(std::max(1, 32 * ws_impl.multi_processor_count));

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);

    // Precompute per-bucket exact `max_dim1`, `max_dim2`, `min_tri_idx`, `max_tri_idx`
    // so provably empty `(b_bra, b_ket)` pairs are skipped with 0 launches and MD tiers
    // know exact output/work bounds even for mixed pure/Cartesian bases.
    std::array<int, kNumAmBuckets> bkt_max_d1{};
    std::array<int, kNumAmBuckets> bkt_max_d2{};
    std::array<double, kNumAmBuckets> bkt_avg_nprim{};
    std::array<std::size_t, kNumAmBuckets> bkt_min_tri{};
    std::array<std::size_t, kNumAmBuckets> bkt_max_tri{};
    bkt_min_tri.fill(std::numeric_limits<std::size_t>::max());
    bkt_max_tri.fill(0u);
    bool any_md_candidate = false;

    for (int b = 0; b < kNumAmBuckets; ++b) {
        const int cnt = bcache.bucket_counts[static_cast<std::size_t>(b)];
        if (cnt <= 0) continue;
        const int off = bcache.bucket_offsets[static_cast<std::size_t>(b)];
        int md1 = 0, md2 = 0;
        std::size_t prim_sum = 0u;
        std::size_t mnt = std::numeric_limits<std::size_t>::max();
        std::size_t mxt = 0u;
        for (int k = 0; k < cnt; ++k) {
            const auto& e = bcache.host_shell_pairs[static_cast<std::size_t>(off + k)];
            md1 = std::max(md1, bcache.host_shells[static_cast<std::size_t>(e.i)].dim_out);
            md2 = std::max(md2, bcache.host_shells[static_cast<std::size_t>(e.j)].dim_out);
            prim_sum += static_cast<std::size_t>(e.nprim_pairs);
            mnt = std::min(mnt, e.tri_idx);
            mxt = std::max(mxt, e.tri_idx);
        }
        bkt_max_d1[static_cast<std::size_t>(b)] = md1;
        bkt_max_d2[static_cast<std::size_t>(b)] = md2;
        bkt_avg_nprim[static_cast<std::size_t>(b)] =
            static_cast<double>(prim_sum) / static_cast<double>(cnt);
        bkt_min_tri[static_cast<std::size_t>(b)] = mnt;
        bkt_max_tri[static_cast<std::size_t>(b)] = mxt;
        const int la = b / (kGpuMaxL + 1);
        const int lb = b % (kGpuMaxL + 1);
        if (la <= 4 && lb <= 4 && (la + lb) >= 3) any_md_candidate = true;
    }

    const bool have_e_cache =
        any_md_candidate && bcache.ensure_e_tilde_cache(tables_view, stream);

    std::size_t tier2_cart_stride = 0;
    bool tier2_scratch_ready = false;
    bool need_global_vrr = false;
    auto ensure_tier2_rys_scratch = [&]() {
        if (tier2_scratch_ready) return;
        const int max_nc = gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        ws_impl.d_block_cart_scratch.ensure(max_tier2_blocks * tier2_cart_stride, stream);
        ws_impl.d_block_xform_scratch.ensure(max_tier2_blocks * tier2_cart_stride, stream);
        const int max_l1 = bcache.max_l + 1;
        if (max_l1 * max_l1 * max_l1 * max_l1 > kTier2SharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(max_tier2_blocks * 3u * 2401u, stream);
        }
        tier2_scratch_ready = true;
    };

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
    if (!io_is_device) {
        host_sym_flags.assign(ndens, 0u);
        for (std::size_t m = 0; m < ndens; ++m) {
            host_sym_flags[m] =
                is_exact_symmetric_host_matrix(D_or_d_D + m * mat_elems, nbf) ? 1u : 0u;
        }
    } else {
        ws_impl.d_sym_flags.ensure(ndens, stream);
        launch_detect_device_sym_flags(
            ndens, nbf, D_or_d_D, ws_impl.d_sym_flags.data(), stream);
    }

    const int nsh = bcache.nshells;
    const std::size_t nsh2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);

    for (std::size_t chunk_start = 0; chunk_start < ndens; chunk_start += chunk_cap) {
        const std::size_t chunk_ndens = std::min(chunk_cap, ndens - chunk_start);
        const std::size_t chunk_elems = chunk_ndens * mat_elems;

        const double* d_D_chunk = nullptr;
        double* d_J_chunk = nullptr;
        double* d_K_chunk = nullptr;
        const std::uint8_t* d_sym_chunk = nullptr;
        bool single_d_sym = false;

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

            ws_impl.d_D.upload(D_or_d_D + chunk_start * mat_elems, chunk_elems, stream);
            d_D_chunk = ws_impl.d_D.data();
            ws_impl.d_pair_max.upload(
                dn_ptr->pair_l1.data(), dn_ptr->pair_l1.size(), stream);
            ws_impl.d_row_max.upload(
                dn_ptr->row_l1_max.data(), dn_ptr->row_l1_max.size(), stream);

            if (chunk_ndens == 1u) {
                single_d_sym = (host_sym_flags[chunk_start] != 0u);
                ws_impl.d_sym_flags.upload(host_sym_flags.data() + chunk_start, 1u, stream);
            } else {
                ws_impl.d_sym_flags.upload(
                    host_sym_flags.data() + chunk_start, chunk_ndens, stream);
                d_sym_chunk = ws_impl.d_sym_flags.data();
            }

            if (want_J) {
                ws_impl.d_J.zero(chunk_elems, stream);
                d_J_chunk = ws_impl.d_J.data();
            }
            if (want_K) {
                ws_impl.d_K.zero(chunk_elems, stream);
                d_K_chunk = ws_impl.d_K.data();
            }
        } else {
            d_D_chunk = D_or_d_D + chunk_start * mat_elems;
            d_J_chunk = want_J ? (J_or_d_J + chunk_start * mat_elems) : nullptr;
            d_K_chunk = want_K ? (K_or_d_K + chunk_start * mat_elems) : nullptr;
            d_sym_chunk = ws_impl.d_sym_flags.data() + chunk_start;

            if (dnorms_envelope != nullptr) {
                host_global_l1 = dnorms_envelope->global_l1_max;
                if (!(host_global_l1 > 0.0)) continue;
                if (chunk_start == 0) {
                    ws_impl.d_pair_max.upload(
                        dnorms_envelope->pair_l1.data(), dnorms_envelope->pair_l1.size(), stream);
                    ws_impl.d_row_max.upload(
                        dnorms_envelope->row_l1_max.data(),
                        dnorms_envelope->row_l1_max.size(), stream);
                }
            } else {
                ws_impl.d_pair_max.ensure(nsh2, stream);
                ws_impl.d_row_max.ensure(static_cast<std::size_t>(nsh) + 1u, stream);
                d_global_l1_ptr = ws_impl.d_row_max.data() + nsh;
                launch_compute_device_shell_l1_norms(
                    nsh, nbf, chunk_ndens, bcache.d_shells.data(),
                    d_D_chunk, nullptr,
                    ws_impl.d_pair_max.data(),
                    ws_impl.d_row_max.data(),
                    ws_impl.d_row_max.data() + nsh,
                    stream);
            }
        }

        const double max_global_dfac = 4.0 * host_global_l1;

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            if (bkt_max_tri[static_cast<std::size_t>(b_bra)] < bra_pair_begin ||
                bkt_min_tri[static_cast<std::size_t>(b_bra)] >= bra_pair_end) {
                continue;
            }
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);
            const double max_bra_norm = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                if (bkt_min_tri[static_cast<std::size_t>(b_ket)] >
                    bkt_max_tri[static_cast<std::size_t>(b_bra)]) {
                    continue;
                }
                const double max_ket_norm =
                    bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                const double bkt_prod_ps = max_bra_norm * max_ket_norm * abs_ps;

                if (use_schwarz && d_global_l1_ptr == nullptr &&
                    (bkt_prod_ps * max_global_dfac < eff_cutoff)) {
                    continue;
                }

                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

                const int max_dim_bra =
                    bkt_max_d1[static_cast<std::size_t>(b_bra)] *
                    bkt_max_d2[static_cast<std::size_t>(b_bra)];
                const int max_dim_ket =
                    bkt_max_d1[static_cast<std::size_t>(b_ket)] *
                    bkt_max_d2[static_cast<std::size_t>(b_ket)];
                const int max_nK =
                    (bkt_max_d1[static_cast<std::size_t>(b_bra)] +
                     bkt_max_d2[static_cast<std::size_t>(b_bra)]) *
                    (bkt_max_d1[static_cast<std::size_t>(b_ket)] +
                     bkt_max_d2[static_cast<std::size_t>(b_ket)]);
                const int nherm_bra = gpu_num_hermite(la + lb);
                const int nherm_ket = gpu_num_hermite(lc + ld);
                const int w_bra_out = max_dim_ket * nherm_bra;
                const int w_ket_out = max_dim_bra * nherm_ket;
                const double avg_bra_nprim = bkt_avg_nprim[static_cast<std::size_t>(b_bra)];
                const double avg_ket_nprim = bkt_avg_nprim[static_cast<std::size_t>(b_ket)];
                const bool all_l_le_4 = (la <= 4 && lb <= 4 && lc <= 4 && ld <= 4);

                // Prefer placing the LOWER-contraction (`avg_nprim`) side on `outer` so
                // Stage-2 `J`/`K` contraction and global atomics run `min(K_bra, K_ket)`
                // times instead of `max(K_bra, K_ket)` times!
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
                if (have_e_cache && all_l_le_4 && l_total >= 5) {
                    if (bra_fits_4wa || ket_fits_4wa) {
                        // If one side has drastically lower contraction (e.g. uncontracted d/f
                        // vs contracted s/p) and fits in 4-warp B, prefer 4-warp B with the
                        // uncontracted outer over 4-warp A repeating Stage-2 4x+ times!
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
                const int l_out = outer_is_bra ? (la + lb) : (lc + ld);
                const int l_in = outer_is_bra ? (lc + ld) : (la + lb);

                const int ket_step = std::min(n_ket, kMaxTaskChunk);
                for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                    const int k_cnt = std::min(ket_step, n_ket - k_win);
                    const int bra_step = std::max(1, kMaxTaskChunk / std::max(1, k_cnt));

                    for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                        const int b_cnt = std::min(bra_step, n_bra - b_win);
                        const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                        ws_impl.d_task_count.zero(1u, stream);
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
                                ws_impl.d_pair_max.data(),
                                ws_impl.d_row_max.data(),
                                d_global_l1_ptr,
                                host_global_l1,
                                bkt_prod_ps,
                                want_J, want_K,
                                use_schwarz, eff_cutoff, abs_ps,
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (use_md_4warp_a) {
                            const unsigned int blocks = std::min(
                                (window_pairs + 3u) / 4u, max_md_4warp_blocks);
                            if (blocks > 0) {
                                fock_hermite_4warp_kernel<512, 172><<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    bcache.d_pair_e_offsets.data(),
                                    bcache.d_e_tilde.data(),
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (use_md_4warp_b) {
                            const unsigned int blocks = std::min(
                                (window_pairs + 3u) / 4u, max_md_4warp_blocks);
                            if (blocks > 0) {
                                fock_hermite_4warp_kernel<1024, 292><<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    bcache.d_pair_e_offsets.data(),
                                    bcache.d_e_tilde.data(),
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else if (use_md_block) {
                            const unsigned int blocks = std::min(
                                window_pairs, max_md_block_blocks);
                            if (blocks > 0) {
                                fock_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
                                    l_out, l_in, outer_is_bra,
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    bcache.d_pair_e_offsets.data(),
                                    bcache.d_e_tilde.data(),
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
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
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
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, d_D_chunk,
                                    d_sym_chunk, single_d_sym,
                                    d_J_chunk, d_K_chunk,
                                    tier2_cart_stride,
                                    ws_impl.d_block_cart_scratch.data(),
                                    ws_impl.d_block_xform_scratch.data(),
                                    need_global_vrr ? ws_impl.d_block_vrr_scratch.data() : nullptr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    }
                }
            }
        }

        if (want_J) {
            launch_symmetrize_folded_fock_batch(chunk_ndens, nbf, d_J_chunk, nullptr, stream);
            if (!io_is_device) {
                ws_impl.d_J.download(J_or_d_J + chunk_start * mat_elems, chunk_elems, stream);
            }
        }
        if (want_K) {
            const std::uint8_t* k_mask =
                io_is_device ? d_sym_chunk : ws_impl.d_sym_flags.data();
            launch_symmetrize_folded_fock_batch(chunk_ndens, nbf, d_K_chunk, k_mask, stream);
            if (!io_is_device) {
                ws_impl.d_K.download(K_or_d_K + chunk_start * mat_elems, chunk_elems, stream);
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
