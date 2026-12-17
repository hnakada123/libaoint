// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/contraction.h"

#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "fock_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

bool is_exact_symmetric_host_matrix(const double* D, std::size_t nbf) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

bool host_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_shell_block_norms_gpu(const ShellBlockNorms& dn)
{
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_fock: ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    "libaoint::gpu::contract_fock: ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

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
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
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

    // All (La, Lb, Lc, Ld) combinations with La + Lb + Lc + Ld <= 4 (0 <= L <= 4)
    // Sum == 0 (1)
    LIBAOINT_TRY_T1(0, 0, 0, 0);
    // Sum == 1 (4)
    LIBAOINT_TRY_T1(1, 0, 0, 0); LIBAOINT_TRY_T1(0, 1, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 1, 0); LIBAOINT_TRY_T1(0, 0, 0, 1);
    // Sum == 2 (10)
    LIBAOINT_TRY_T1(2, 0, 0, 0); LIBAOINT_TRY_T1(0, 2, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 2, 0); LIBAOINT_TRY_T1(0, 0, 0, 2);
    LIBAOINT_TRY_T1(1, 1, 0, 0); LIBAOINT_TRY_T1(1, 0, 1, 0); LIBAOINT_TRY_T1(1, 0, 0, 1);
    LIBAOINT_TRY_T1(0, 1, 1, 0); LIBAOINT_TRY_T1(0, 1, 0, 1); LIBAOINT_TRY_T1(0, 0, 1, 1);
    // Sum == 3 (20)
    LIBAOINT_TRY_T1(3, 0, 0, 0); LIBAOINT_TRY_T1(0, 3, 0, 0);
    LIBAOINT_TRY_T1(0, 0, 3, 0); LIBAOINT_TRY_T1(0, 0, 0, 3);
    LIBAOINT_TRY_T1(2, 1, 0, 0); LIBAOINT_TRY_T1(2, 0, 1, 0); LIBAOINT_TRY_T1(2, 0, 0, 1);
    LIBAOINT_TRY_T1(1, 2, 0, 0); LIBAOINT_TRY_T1(0, 2, 1, 0); LIBAOINT_TRY_T1(0, 2, 0, 1);
    LIBAOINT_TRY_T1(1, 0, 2, 0); LIBAOINT_TRY_T1(0, 1, 2, 0); LIBAOINT_TRY_T1(0, 0, 2, 1);
    LIBAOINT_TRY_T1(1, 0, 0, 2); LIBAOINT_TRY_T1(0, 1, 0, 2); LIBAOINT_TRY_T1(0, 0, 1, 2);
    LIBAOINT_TRY_T1(1, 1, 1, 0); LIBAOINT_TRY_T1(1, 1, 0, 1);
    LIBAOINT_TRY_T1(1, 0, 1, 1); LIBAOINT_TRY_T1(0, 1, 1, 1);
    // Sum == 4 (35)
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
// Step 2b: Tier-2 Block-Cooperative Rys + 4-Axis Transform + Fock Scatter
// (`L_total > 4`, up to `(ii|ii)` l <= 6).
// 1 Thread Block (256 threads) = 1 Quartet in a grid-stride loop.
// Static shared memory <= 42.7 KB (< 48 KB limit on Pascal `sm_61`).
// ---------------------------------------------------------------------------
inline constexpr int kTier2FockThreads = 256;
inline constexpr int kTier2SharedVrrMaxAxis = 1365;  // covers up to (hh|hh): 6^4 = 1296

__device__ void block_transform_xl_axis_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);
    const int total_out = outer * dim_out * inner;

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kTier2FockThreads) {
            const int tmp = idx / inner;
            const int c = tmp % dim_in;
            dst[idx] = corr[c] * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kTier2FockThreads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;

        const double* s_blk = src + o * dim_in * inner + in;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner], sum);
        }
        dst[idx] = sum;
    }
}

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
    // Shared memory layout (~42.5 KB total, well below 48 KB limit on sm_61):
    //   - s_vrr: 3 * 1365 doubles = 32,760 B (reused for s_j_ab[784] during J scatter!)
    //   - s_bra_{x,y,z}, s_ket_{x,y,z}: 6 * 784 uint16_t = 9,408 B
    //   - s_t2[26], s_prefW[26], s_total_roots: 424 B
    __shared__ double s_vrr[3 * kTier2SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[784];
    __shared__ std::uint16_t s_bra_y[784];
    __shared__ std::uint16_t s_bra_z[784];
    __shared__ std::uint16_t s_ket_x[784];
    __shared__ std::uint16_t s_ket_y[784];
    __shared__ std::uint16_t s_ket_z[784];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nAB = na * nb;
    const int nCD = nc * nd;
    const int ncart_4 = nAB * nCD;
    const int nroots = (la + lb + lc + ld) / 2 + 1;

    const int s_j = la + 1;
    const int s_k = (lb + 1) * s_j;
    const int s_l = (lc + 1) * s_k;
    const int prod_l1 = (ld + 1) * s_l;

    // Precompute 2-shell CCA lookup tables once for this entire homogeneous block.
    for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kTier2FockThreads) {
        const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
        const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
        s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_j + ca.lx);
        s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_j + ca.ly);
        s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_j + ca.lz);
    }
    for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kTier2FockThreads) {
        const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
        const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
        s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_l + cc.lx * s_k);
        s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_l + cc.ly * s_k);
        s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_l + cc.lz * s_k);
    }
    __syncthreads();

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    const bool use_shared_vrr = (prod_l1 <= kTier2SharedVrrMaxAxis);
    double* vrr_base = use_shared_vrr
                           ? s_vrr
                           : (global_vrr_scratch +
                              static_cast<std::size_t>(blockIdx.x) * 3u * 2401u);
    double* Ix = vrr_base;
    double* Iy = vrr_base + prod_l1;
    double* Iz = vrr_base + 2 * prod_l1;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart_4; idx += kTier2FockThreads) {
            cart_buf[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0) {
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

                for (int r = 0; r < total_roots; ++r) {
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_prefW[r] : 1.0;
                        double* axis_dst = (ax == 0) ? Ix : ((ax == 1) ? Iy : Iz);
                        build_rys_vrr_1d_device(
                            la, lb, lc, ld, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x); idx < ncart_4;
                         idx += kTier2FockThreads) {
                        const int ab = idx / nCD;
                        const int cd = idx % nCD;
                        const double vx = Ix[s_ket_x[cd] + s_bra_x[ab]];
                        const double vy = Iy[s_ket_y[cd] + s_bra_y[ab]];
                        const double vz = Iz[s_ket_z[cd] + s_bra_z[ab]];
                        cart_buf[idx] = std::fma(vx * vy, vz, cart_buf[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        // Parallel 4-axis transform (`xl_cartesian` -> `GpuAxisMode`)
        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int l_arr[4] = {la, lb, lc, ld};
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };
        int dims[4] = {na, nb, nc, nd};

        double* cur = cart_buf;
        double* nxt = xform_buf;
        for (int ax = 3; ax >= 0; --ax) {
            const int l_ax = l_arr[ax];
            const GpuAxisMode mode = m_arr[ax];
            if (l_ax == 0 || mode == GpuAxisMode::xl_cartesian ||
                (l_ax == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                continue;
            }
            int outer = 1, inner = 1;
            for (int q = 0; q < ax; ++q) outer *= dims[q];
            for (int q = ax + 1; q < 4; ++q) inner *= dims[q];
            block_transform_xl_axis_device(
                l_ax, mode, outer, inner, *tables.fused_xform, cur, nxt);
            __syncthreads();
            dims[ax] = gpu_axis_output_dim(l_ax, mode);
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        // Parallel 8-fold Fock scatter (`s_vrr[0..783]` reused for `s_j_ab` coalescing!)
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

        double* s_j_ab = s_vrr;  // max out_ab == 28 * 28 = 784 <= 3 * 1365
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

// ---------------------------------------------------------------------------
// Step 3: Folded symmetric Fock matrix symmetrization (matching CPU exactly)
// ---------------------------------------------------------------------------
__global__ void symmetrize_folded_fock_kernel(std::size_t nbf, double* __restrict__ M)
{
    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_tri) return;

    // Map linear upper-triangle index `idx` -> `(p, q)` with `0 <= p <= q < nbf`
    // via triangular root on `p*(p+1)/2`: let `r` be row index in lower triangle
    // `(r, c)` with `0 <= c <= r < nbf`, then `(p = c, q = r)`.
    const double disc = std::sqrt(8.0 * static_cast<double>(idx) + 1.0);
    std::size_t r = static_cast<std::size_t>((disc - 1.0) * 0.5);
    while ((r + 1u) * (r + 2u) / 2u <= idx) ++r;
    while (r * (r + 1u) / 2u > idx) --r;
    const std::size_t c = idx - r * (r + 1u) / 2u;

    if (c == r) {
        M[r * nbf + r] *= 2.0;
    } else {
        const double s = M[c * nbf + r] + M[r * nbf + c];
        M[c * nbf + r] = s;
        M[r * nbf + c] = s;
    }
}

}  // namespace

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
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::gpu::contract_fock: requires BraKet::xx_xx and deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::logic_error(
            "libaoint::gpu::contract_fock: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            "libaoint::gpu::contract_fock: bra pair range exceeds [0, num_bra_pairs()]");
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            ::libaoint::contract_fock_range(
                ev, bra_pair_begin, bra_pair_end, D, J, K,
                ws_impl.cpu_fallback_ws, cutoff, dnorms);
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::contract_fock: only Coulomb and range-separated Coulomb operators "
            "(coulomb, erf_coulomb, erfc_coulomb, erfx_coulomb) are supported on GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    const std::size_t nbf = basis.nbf();
    if (nbf != 0 && nbf > std::numeric_limits<std::size_t>::max() / nbf) {
        throw std::overflow_error("libaoint::gpu::contract_fock: matrix size overflow");
    }
    const std::size_t mat_elems = nbf * nbf;
    if (mat_elems == 0) return;

    const bool want_J = (J != nullptr);
    const bool want_K = (K != nullptr);
    if (!want_J && !want_K) return;
    if (D == nullptr) {
        throw std::invalid_argument("libaoint::gpu::contract_fock: null density matrix");
    }
    if ((want_J && detail::host_buffers_overlap(D, mat_elems, J, mat_elems)) ||
        (want_K && detail::host_buffers_overlap(D, mat_elems, K, mat_elems)) ||
        (want_J && want_K && detail::host_buffers_overlap(J, mat_elems, K, mat_elems))) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_fock: D, J, and K buffers must not overlap");
    }

    if (want_J) std::fill_n(J, mat_elems, 0.0);
    if (want_K) std::fill_n(K, mat_elems, 0.0);
    if (zero_op || bra_pair_begin == bra_pair_end) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const bool d_is_sym = detail::is_exact_symmetric_host_matrix(D, nbf);
    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dn_ptr->nshells != nsh ||
            dn_ptr->nbf != nbf ||
            dn_ptr->pair_max.size() != n * n ||
            dn_ptr->pair_l1.size() != n * n ||
            dn_ptr->row_max.size() != n ||
            dn_ptr->row_l1_max.size() != n) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_fock: ShellBlockNorms dimension mismatch");
        }
        detail::validate_shell_block_norms_gpu(*dn_ptr);
    } else {
        local_dn = compute_shell_block_norms(basis, D);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz =
        (ext_sb == nullptr) && (eff_cutoff > 0.0) &&
        (ev.screening_method() != ScreeningMethod::Invalid);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream);

    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_pair_max.upload(dn.pair_l1.data(), dn.pair_l1.size(), stream);
    ws_impl.d_row_max.upload(dn.row_l1_max.data(), dn.row_l1_max.size(), stream);

    if (want_J) ws_impl.d_J.zero(mat_elems, stream);
    if (want_K) ws_impl.d_K.zero(mat_elems, stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    // Pre-size Tier-2 per-block scratch buffers if basis contains higher-L shells (`max_l >= 2`).
    std::size_t tier2_cart_stride = 0;
    bool need_global_vrr = false;
    if (bcache.max_l >= 2 && (4 * bcache.max_l) > 4) {
        const int max_nc = detail::gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        ws_impl.d_block_cart_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        ws_impl.d_block_xform_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        const int max_l1 = bcache.max_l + 1;
        if (max_l1 * max_l1 * max_l1 * max_l1 > detail::kTier2SharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(max_tier2_blocks * 3u * 2401u);
        }
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double max_global_dfac = 4.0 * dn.global_l1_max;

    // Iterate over all non-empty angular-momentum bucket pairs `(b_bra, b_ket)`.
    // Note: because `tri_idx` order across shells does not strictly follow `l`,
    // both `b_ket <= b_bra` and `b_ket > b_bra` can contain canonical `kp.tri_idx <= bp.tri_idx`
    // pairs! The screening kernel enforces `kp.tri_idx <= bp.tri_idx` strictly without duplication.
    for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (detail::kGpuMaxL + 1);
        const int lb = b_bra % (detail::kGpuMaxL + 1);
        const double max_bra_norm = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double max_ket_norm = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];

            if (use_schwarz &&
                (max_bra_norm * max_ket_norm * abs_ps * max_global_dfac < eff_cutoff)) {
                continue;
            }

            const int lc = b_ket / (detail::kGpuMaxL + 1);
            const int ld = b_ket % (detail::kGpuMaxL + 1);
            const int l_total = la + lb + lc + ld;

            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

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
                        detail::fock_screen_bucket_window_kernel<<<
                            scr_blocks, kScrThreads, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bra_off, b_win, b_cnt,
                            ket_off, k_win, k_cnt,
                            bra_pair_begin, bra_pair_end,
                            bcache.nshells,
                            ws_impl.d_pair_max.data(),
                            ws_impl.d_row_max.data(),
                            dn.global_l1_max,
                            want_J, want_K,
                            use_schwarz, eff_cutoff, abs_ps,
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    if (l_total <= 4) {
                        detail::dispatch_fock_tier1_kernel(
                            la, lb, lc, ld,
                            window_pairs,
                            stream,
                            ws_impl.d_tasks.data(),
                            ws_impl.d_task_count.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bcache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            nbf, 1u, ws_impl.d_D.data(), nullptr, d_is_sym,
                            want_J ? ws_impl.d_J.data() : nullptr,
                            want_K ? ws_impl.d_K.data() : nullptr);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    } else {
                        const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                        if (blocks > 0) {
                            detail::fock_tier2_block_rys_kernel<<<
                                blocks, detail::kTier2FockThreads, 0, stream>>>(
                                la, lb, lc, ld,
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, 1u, ws_impl.d_D.data(), nullptr, d_is_sym,
                                want_J ? ws_impl.d_J.data() : nullptr,
                                want_K ? ws_impl.d_K.data() : nullptr,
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

    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    constexpr unsigned int kSymThreads = 256u;
    const auto sym_blocks =
        static_cast<unsigned int>((total_tri + kSymThreads - 1u) / kSymThreads);

    if (want_J) {
        detail::symmetrize_folded_fock_kernel<<<sym_blocks, kSymThreads, 0, stream>>>(
            nbf, ws_impl.d_J.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        ws_impl.d_J.download(J, mat_elems, stream);
    }
    if (want_K) {
        if (d_is_sym) {
            detail::symmetrize_folded_fock_kernel<<<sym_blocks, kSymThreads, 0, stream>>>(
                nbf, ws_impl.d_K.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        ws_impl.d_K.download(K, mat_elems, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

ShellBlockNorms compute_batch_shell_block_norms(
    const BasisContext& basis,
    std::size_t ndens,
    const double* D_batch)
{
    const int nsh = basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    const std::size_t nbf = basis.nbf();
    if (nbf != 0 && nbf > std::numeric_limits<std::size_t>::max() / nbf) {
        throw std::overflow_error(
            "libaoint::gpu::compute_batch_shell_block_norms: matrix size overflow");
    }
    const std::size_t mat_elems = nbf * nbf;
    if (ndens != 0 && mat_elems != 0 &&
        ndens > std::numeric_limits<std::size_t>::max() / mat_elems) {
        throw std::overflow_error(
            "libaoint::gpu::compute_batch_shell_block_norms: batch size overflow");
    }
    if (ndens > 0 && mat_elems > 0 && D_batch == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_batch_shell_block_norms: null density batch pointer");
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
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::gpu::contract_fock_batch: requires BraKet::xx_xx and deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::logic_error(
            "libaoint::gpu::contract_fock_batch: bra_basis and ket_basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::contract_fock_batch: cutoff must be finite");
    }
    const std::size_t total_bra_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > total_bra_pairs) {
        throw std::out_of_range(
            "libaoint::gpu::contract_fock_batch: bra pair range exceeds [0, num_bra_pairs()]");
    }

    const std::size_t nbf = basis.nbf();
    if (nbf != 0 && nbf > std::numeric_limits<std::size_t>::max() / nbf) {
        throw std::overflow_error(
            "libaoint::gpu::contract_fock_batch: matrix size overflow");
    }
    const std::size_t mat_elems = nbf * nbf;
    if (ndens != 0 && mat_elems != 0 &&
        ndens > std::numeric_limits<std::size_t>::max() / mat_elems) {
        throw std::overflow_error(
            "libaoint::gpu::contract_fock_batch: batch size overflow");
    }
    const std::size_t batch_elems = ndens * mat_elems;

    if (dnorms_envelope != nullptr) {
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dnorms_envelope->nshells != nsh ||
            dnorms_envelope->nbf != nbf ||
            dnorms_envelope->pair_max.size() != n * n ||
            dnorms_envelope->pair_l1.size() != n * n ||
            dnorms_envelope->row_max.size() != n ||
            dnorms_envelope->row_l1_max.size() != n) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_fock_batch: ShellBlockNorms dimension mismatch");
        }
        detail::validate_shell_block_norms_gpu(*dnorms_envelope);
    }

    const bool want_J = (J_batch != nullptr);
    const bool want_K = (K_batch != nullptr);
    if (batch_elems > 0 && (want_J || want_K)) {
        if (D_batch == nullptr) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_fock_batch: null density batch pointer");
        }
        if ((want_J && detail::host_buffers_overlap(D_batch, batch_elems, J_batch, batch_elems)) ||
            (want_K && detail::host_buffers_overlap(D_batch, batch_elems, K_batch, batch_elems)) ||
            (want_J && want_K &&
             detail::host_buffers_overlap(J_batch, batch_elems, K_batch, batch_elems))) {
            throw std::invalid_argument(
                "libaoint::gpu::contract_fock_batch: D_batch, J_batch, and K_batch must not overlap");
        }
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            if (batch_elems == 0 || (!want_J && !want_K)) return;
            for (std::size_t m = 0; m < ndens; ++m) {
                ::libaoint::contract_fock_range(
                    ev, bra_pair_begin, bra_pair_end,
                    D_batch + m * mat_elems,
                    want_J ? (J_batch + m * mat_elems) : nullptr,
                    want_K ? (K_batch + m * mat_elems) : nullptr,
                    ws_impl.cpu_fallback_ws, cutoff, nullptr);
            }
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::contract_fock_batch: only Coulomb and range-separated Coulomb operators "
            "(coulomb, erf_coulomb, erfc_coulomb, erfx_coulomb) are supported on GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (batch_elems == 0 || (!want_J && !want_K)) return;

    if (want_J) std::fill_n(J_batch, batch_elems, 0.0);
    if (want_K) std::fill_n(K_batch, batch_elems, 0.0);
    if (zero_op || bra_pair_begin == bra_pair_end) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz =
        (ext_sb == nullptr) && (eff_cutoff > 0.0) &&
        (ev.screening_method() != ScreeningMethod::Invalid);

    constexpr std::size_t kMaxFockBatchChunk = 16u;
    constexpr std::size_t kMaxDeviceDoublesCap = 64u * 1024u * 1024u;  // 512 MB cap
    const std::size_t matrices_per_dens =
        1u + (want_J ? 1u : 0u) + (want_K ? 1u : 0u);
    const std::size_t elems_per_dens = mat_elems * matrices_per_dens;
    const std::size_t mem_chunk_cap =
        std::max<std::size_t>(1u, kMaxDeviceDoublesCap / std::max<std::size_t>(1u, elems_per_dens));
    const std::size_t chunk_cap = std::min(kMaxFockBatchChunk, mem_chunk_cap);

    std::vector<std::uint8_t> host_sym_flags(ndens, 0u);
    for (std::size_t m = 0; m < ndens; ++m) {
        host_sym_flags[m] =
            detail::is_exact_symmetric_host_matrix(D_batch + m * mat_elems, nbf) ? 1u : 0u;
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::size_t tier2_cart_stride = 0;
    bool need_global_vrr = false;
    if (bcache.max_l >= 2 && (4 * bcache.max_l) > 4) {
        const int max_nc = detail::gpu_ncart(bcache.max_l);
        tier2_cart_stride =
            static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        ws_impl.d_block_cart_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        ws_impl.d_block_xform_scratch.ensure(max_tier2_blocks * tier2_cart_stride);
        const int max_l1 = bcache.max_l + 1;
        if (max_l1 * max_l1 * max_l1 * max_l1 > detail::kTier2SharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(max_tier2_blocks * 3u * 2401u);
        }
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);

    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    constexpr unsigned int kSymThreads = 256u;
    const auto sym_blocks =
        static_cast<unsigned int>((total_tri + kSymThreads - 1u) / kSymThreads);

    for (std::size_t chunk_start = 0; chunk_start < ndens; chunk_start += chunk_cap) {
        const std::size_t chunk_ndens = std::min(chunk_cap, ndens - chunk_start);
        const std::size_t chunk_elems = chunk_ndens * mat_elems;

        ShellBlockNorms local_dn;
        const ShellBlockNorms* dn_ptr = dnorms_envelope;
        if (dn_ptr == nullptr) {
            local_dn = compute_batch_shell_block_norms(
                basis, chunk_ndens, D_batch + chunk_start * mat_elems);
            dn_ptr = &local_dn;
        }
        const ShellBlockNorms& dn = *dn_ptr;
        if (!(dn.global_l1_max > 0.0)) continue;

        ws_impl.d_D.upload(D_batch + chunk_start * mat_elems, chunk_elems, stream);
        ws_impl.d_sym_flags.upload(host_sym_flags.data() + chunk_start, chunk_ndens, stream);
        ws_impl.d_pair_max.upload(dn.pair_l1.data(), dn.pair_l1.size(), stream);
        ws_impl.d_row_max.upload(dn.row_l1_max.data(), dn.row_l1_max.size(), stream);

        if (want_J) ws_impl.d_J.zero(chunk_elems, stream);
        if (want_K) ws_impl.d_K.zero(chunk_elems, stream);

        const double max_global_dfac = 4.0 * dn.global_l1_max;

        for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (detail::kGpuMaxL + 1);
            const int lb = b_bra % (detail::kGpuMaxL + 1);
            const double max_bra_norm = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

            for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                const double max_ket_norm =
                    bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];

                if (use_schwarz &&
                    (max_bra_norm * max_ket_norm * abs_ps * max_global_dfac < eff_cutoff)) {
                    continue;
                }

                const int lc = b_ket / (detail::kGpuMaxL + 1);
                const int ld = b_ket % (detail::kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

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
                            detail::fock_screen_bucket_window_kernel<<<
                                scr_blocks, kScrThreads, 0, stream>>>(
                                bcache.d_shell_pairs.data(),
                                bra_off, b_win, b_cnt,
                                ket_off, k_win, k_cnt,
                                bra_pair_begin, bra_pair_end,
                                bcache.nshells,
                                ws_impl.d_pair_max.data(),
                                ws_impl.d_row_max.data(),
                                dn.global_l1_max,
                                want_J, want_K,
                                use_schwarz, eff_cutoff, abs_ps,
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (l_total <= 4) {
                            detail::dispatch_fock_tier1_kernel(
                                la, lb, lc, ld,
                                window_pairs,
                                stream,
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data(),
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                nbf, chunk_ndens, ws_impl.d_D.data(),
                                ws_impl.d_sym_flags.data(), false,
                                want_J ? ws_impl.d_J.data() : nullptr,
                                want_K ? ws_impl.d_K.data() : nullptr);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        } else {
                            const unsigned int blocks = std::min(window_pairs, max_tier2_blocks);
                            if (blocks > 0) {
                                detail::fock_tier2_block_rys_kernel<<<
                                    blocks, detail::kTier2FockThreads, 0, stream>>>(
                                    la, lb, lc, ld,
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, chunk_ndens, ws_impl.d_D.data(),
                                    ws_impl.d_sym_flags.data(), false,
                                    want_J ? ws_impl.d_J.data() : nullptr,
                                    want_K ? ws_impl.d_K.data() : nullptr,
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
            for (std::size_t dm = 0; dm < chunk_ndens; ++dm) {
                detail::symmetrize_folded_fock_kernel<<<sym_blocks, kSymThreads, 0, stream>>>(
                    nbf, ws_impl.d_J.data() + dm * mat_elems);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            ws_impl.d_J.download(J_batch + chunk_start * mat_elems, chunk_elems, stream);
        }
        if (want_K) {
            for (std::size_t dm = 0; dm < chunk_ndens; ++dm) {
                if (host_sym_flags[chunk_start + dm] != 0u) {
                    detail::symmetrize_folded_fock_kernel<<<sym_blocks, kSymThreads, 0, stream>>>(
                        nbf, ws_impl.d_K.data() + dm * mat_elems);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
            ws_impl.d_K.download(K_batch + chunk_start * mat_elems, chunk_elems, stream);
        }

        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
