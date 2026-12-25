// SPDX-License-Identifier: Apache-2.0
//
// Unified CUDA GPU 4-centre Fock contraction driver (`J`, `K`, single & batch,
// host & zero-copy device I/O) with Tier-1 (`L_total <= 4`, 1-thread/quartet)
// and Tier-2 (`L_total > 4`, 256-thread cooperative block/quartet) Direct Rys
// evaluation for Coulomb / range-separated RSH operators and seamless fallthrough
// to general isotropic two-body kernels.

#include "libaoint/gpu/fock.h"

#include "libaoint/contraction.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "eri4c/fock_kernels.cuh"
#include "general_2body/general_2body_drivers.hpp"
#include "general_2body/schwarz_drivers.hpp"
#include "eri4c/fock_hermite.hpp"
#include "core/quartet_screening.hpp"
#include "eri4c/eri4c_drivers.hpp"
#include "core/workspace_gpu.hpp"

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

// ---------------------------------------------------------------------------
// Stages of `rys_or_general_contract_fock_batch_range_gpu`
// ---------------------------------------------------------------------------

inline constexpr int kMaxFockTaskChunk = 262144;        // quartet candidates per window
inline constexpr std::size_t kMaxFockBatchChunk = 16u;  // densities per chunk
inline constexpr std::size_t kMaxFockDeviceDoubles = 64u * 1024u * 1024u;      // 512 MB cap
inline constexpr std::size_t kFockOverflowETildeDoubles = 4u * 1024u * 1024u;  // 32 MiB per side

// Checks the arguments of one call and returns the size `ndens * nbf * nbf` of each batch.
std::size_t validate_fock_batch_args(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    const double* J_or_d_J,
    const double* K_or_d_K,
    bool io_is_device,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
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

    const std::size_t mat_elems = checked_mul_size(basis.nbf(), basis.nbf(), caller);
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
    return batch_elems;
}

// Settings of one call that all its density chunks and quartet windows share.
struct FockBatchContext {
    Workspace& ws;
    const BasisContext& basis;
    std::size_t bra_pair_begin;
    std::size_t bra_pair_end;
    GpuRshParams rsh;
    double prescale;
    double eff_cutoff;

    std::size_t nbf = 0;
    std::size_t mat_elems = 0;  // nbf * nbf
    bool use_schwarz = false;
    bool have_e_cache = false;  // `basis_cache` holds the E-tilde coefficients of all pairs
    AmBucketStats bkt{};
    QuartetTask* d_tasks = nullptr;  // [kMaxFockTaskChunk]
    unsigned int* d_task_count = nullptr;
};

// Densities, `J`, and `K` of one call, each `[ndens, nbf, nbf]`, in host or in device memory.
struct FockBatchIo {
    const double* D;
    double* J;  // null if not wanted
    double* K;  // null if not wanted
    bool is_device;
    const ShellBlockNorms* dnorms_envelope;  // optional bounds for all densities

    // Device I/O only, set by `prepare_device_fock_io`.
    const std::uint8_t* d_sym_flags = nullptr;  // [ndens]
    const double* d_env_pair_l1 = nullptr;
    const double* d_env_row_l1_max = nullptr;
};

// `ndens` densities on the device with their symmetry flags and shell-block L1 norms.
struct FockDensityChunk {
    std::size_t ndens = 0;
    const double* d_D = nullptr;
    double* d_J = nullptr;  // null if not wanted
    double* d_K = nullptr;  // null if not wanted
    const std::uint8_t* d_sym_flags = nullptr;  // [ndens], or null: `single_d_sym` applies
    bool single_d_sym = false;
    const std::uint8_t* d_k_mask = nullptr;  // [ndens] planes of `K` to symmetrize
    const double* d_pair_l1 = nullptr;
    const double* d_row_l1_max = nullptr;
    const double* d_global_l1 = nullptr;  // null: `host_global_l1` applies
    double host_global_l1 = 0.0;
};

void zero_fock_output(double* out, std::size_t elems, bool io_is_device, cudaStream_t stream)
{
    if (out == nullptr) return;
    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(out, 0, elems * sizeof(double), stream));
    } else {
        std::fill_n(out, elems, 0.0);
    }
}

// The MD kernels need `l <= 4` and `L_total >= 5`, hence a pair with `la + lb >= 3`.
bool has_fock_md_pairs(const DeviceBasisCache& bcache) noexcept
{
    for (int b = 0; b < kNumAmBuckets; ++b) {
        const int la = b / (kGpuMaxL + 1);
        const int lb = b % (kGpuMaxL + 1);
        if (bcache.bucket_counts[static_cast<std::size_t>(b)] > 0 &&
            la <= 4 && lb <= 4 && la + lb >= 3) {
            return true;
        }
    }
    return false;
}

// Densities per chunk; host I/O also bounds the device copies of `D`, `J`, and `K`.
std::size_t fock_density_chunk_size(const FockBatchIo& io, std::size_t mat_elems) noexcept
{
    if (io.is_device) return kMaxFockBatchChunk;
    const std::size_t matrices_per_dens =
        1u + (io.J != nullptr ? 1u : 0u) + (io.K != nullptr ? 1u : 0u);
    return std::clamp<std::size_t>(
        kMaxFockDeviceDoubles / (mat_elems * matrices_per_dens), 1u, kMaxFockBatchChunk);
}

// Detects the symmetric densities of the whole batch and uploads the norms of the envelope.
void prepare_device_fock_io(
    const FockBatchContext& ctx,
    std::size_t ndens,
    GpuScratchScope& scope,
    FockBatchIo& io)
{
    std::uint8_t* d_sym_flags = scope.alloc<std::uint8_t>(ndens);
    launch_detect_device_sym_flags(ndens, ctx.nbf, io.D, d_sym_flags, scope.stream());
    io.d_sym_flags = d_sym_flags;

    const ShellBlockNorms* dn = io.dnorms_envelope;
    if (dn != nullptr && dn->global_l1_max > 0.0) {
        io.d_env_pair_l1 = scope.upload(dn->pair_l1.data(), dn->pair_l1.size());
        io.d_env_row_l1_max = scope.upload(dn->row_l1_max.data(), dn->row_l1_max.size());
    }
}

// Uploads the host densities `[begin, begin + ndens)` and zeroes the device `J` and `K`.
// Returns false if these densities are all zero.
bool load_host_fock_densities(
    const FockBatchContext& ctx,
    const FockBatchIo& io,
    std::size_t begin,
    std::size_t ndens,
    GpuScratchScope& scope,
    FockDensityChunk& dens)
{
    const double* D = io.D + begin * ctx.mat_elems;
    const std::size_t elems = ndens * ctx.mat_elems;

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn = io.dnorms_envelope;
    if (dn == nullptr) {
        local_dn = (ndens == 1u) ? compute_shell_block_norms(ctx.basis, D)
                                 : compute_batch_shell_block_norms(ctx.basis, ndens, D);
        dn = &local_dn;
    }
    dens.host_global_l1 = dn->global_l1_max;
    if (!(dens.host_global_l1 > 0.0)) return false;

    std::vector<std::uint8_t> sym_flags(ndens, 0u);
    for (std::size_t m = 0; m < ndens; ++m) {
        sym_flags[m] = is_exact_symmetric_host_matrix(D + m * ctx.mat_elems, ctx.nbf) ? 1u : 0u;
    }

    dens.ndens = ndens;
    dens.d_D = scope.upload(D, elems);
    dens.d_pair_l1 = scope.upload(dn->pair_l1.data(), dn->pair_l1.size());
    dens.d_row_l1_max = scope.upload(dn->row_l1_max.data(), dn->row_l1_max.size());
    dens.d_k_mask = scope.upload(sym_flags.data(), ndens);
    if (ndens == 1u) {
        dens.single_d_sym = (sym_flags[0] != 0u);
    } else {
        dens.d_sym_flags = dens.d_k_mask;
    }
    if (io.J != nullptr) dens.d_J = scope.zero<double>(elems);
    if (io.K != nullptr) dens.d_K = scope.zero<double>(elems);
    return true;
}

// Counterpart for device I/O, which contracts in the buffers of the caller. Returns false if
// the envelope says that the densities are all zero.
bool load_device_fock_densities(
    const FockBatchContext& ctx,
    const FockBatchIo& io,
    std::size_t begin,
    std::size_t ndens,
    GpuScratchScope& scope,
    FockDensityChunk& dens)
{
    dens.ndens = ndens;
    dens.d_D = io.D + begin * ctx.mat_elems;
    if (io.J != nullptr) dens.d_J = io.J + begin * ctx.mat_elems;
    if (io.K != nullptr) dens.d_K = io.K + begin * ctx.mat_elems;
    dens.d_sym_flags = io.d_sym_flags + begin;
    dens.d_k_mask = dens.d_sym_flags;

    if (io.dnorms_envelope != nullptr) {
        dens.d_pair_l1 = io.d_env_pair_l1;
        dens.d_row_l1_max = io.d_env_row_l1_max;
        dens.host_global_l1 = io.dnorms_envelope->global_l1_max;
        return dens.host_global_l1 > 0.0;
    }

    const auto& bcache = GpuInternalAccess::impl(ctx.ws).basis_cache;
    const auto nsh = static_cast<std::size_t>(bcache.nshells);
    double* d_pair_l1 = scope.alloc<double>(nsh * nsh);
    double* d_row_l1_max = scope.alloc<double>(nsh + 1u);
    double* d_global_l1 = d_row_l1_max + nsh;
    launch_compute_device_shell_l1_norms(
        bcache.nshells, ctx.nbf, ndens, bcache.d_shells.data(), dens.d_D, nullptr,
        d_pair_l1, d_row_l1_max, d_global_l1, scope.stream());
    dens.d_pair_l1 = d_pair_l1;
    dens.d_row_l1_max = d_row_l1_max;
    dens.d_global_l1 = d_global_l1;
    return true;
}

// Completes the folded `J` and `K` of a chunk and, for host I/O, copies them to the host.
void finish_fock_density_chunk(
    const FockBatchContext& ctx,
    const FockBatchIo& io,
    std::size_t begin,
    const FockDensityChunk& dens,
    const GpuScratchScope& scope)
{
    auto finish_output = [&](double* d_out, const std::uint8_t* d_plane_mask, double* out) {
        if (d_out == nullptr) return;
        launch_symmetrize_folded_fock_batch(
            dens.ndens, ctx.nbf, d_out, d_plane_mask, scope.stream());
        if (!io.is_device) {
            scope.copy_d2h(out + begin * ctx.mat_elems, d_out, dens.ndens * ctx.mat_elems);
        }
    };
    finish_output(dens.d_J, nullptr, io.J);
    finish_output(dens.d_K, dens.d_k_mask, io.K);
    if (!io.is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(scope.stream()));
    }
}

// Pair of angular-momentum buckets `(la lb | lc ld)`.
struct FockBucketPair {
    std::size_t bra = 0;
    std::size_t ket = 0;
    int la = 0;
    int lb = 0;
    int lc = 0;
    int ld = 0;
    double max_prod_abs_ps = 0.0;  // largest product of pair norms times `|prescale|`

    int l_total() const noexcept { return la + lb + lc + ld; }
};

// Whether an AO-Hermite MD kernel evaluates a bucket pair, and with which side as the outer one.
// All other bucket pairs use the direct Rys kernels.
struct FockKernelChoice {
    bool use_md = false;
    FockHermiteVariant variant = FockHermiteVariant::Block;
    bool outer_is_bra = true;
};

FockKernelChoice choose_fock_kernel(const AmBucketStats& bkt, const FockBucketPair& bp) noexcept
{
    FockKernelChoice choice;
    const int l_total = bp.l_total();
    if (bp.la > 4 || bp.lb > 4 || bp.lc > 4 || bp.ld > 4 || l_total < 5) return choice;

    const int max_dim_bra = bkt.max_d1[bp.bra] * bkt.max_d2[bp.bra];
    const int max_dim_ket = bkt.max_d1[bp.ket] * bkt.max_d2[bp.ket];
    const int max_nK =
        (bkt.max_d1[bp.bra] + bkt.max_d2[bp.bra]) *
        (bkt.max_d1[bp.ket] + bkt.max_d2[bp.ket]);
    const int nherm_bra = gpu_num_hermite(bp.la + bp.lb);
    const int nherm_ket = gpu_num_hermite(bp.lc + bp.ld);
    const int w_bra_out = max_dim_ket * nherm_bra;
    const int w_ket_out = max_dim_bra * nherm_ket;
    const double avg_bra_nprim = bkt.avg_npp[bp.bra];
    const double avg_ket_nprim = bkt.avg_npp[bp.ket];

    // Shared-memory array sizes of `fock_hermite_4warp_kernel<512, 172>` and `<1024, 292>` and of
    // `fock_hermite_block_kernel`.
    auto fits_4wa = [&](int w_out, int nherm_out) noexcept {
        return l_total <= 8 && w_out <= 512 && 2 * max_nK <= 172 && 2 * nherm_out <= 172;
    };
    auto fits_4wb = [&](int w_out, int nherm_out) noexcept {
        return l_total <= 10 && w_out <= 1024 && 2 * max_nK <= 292 && 2 * nherm_out <= 292;
    };
    auto fits_blk = [&](int w_out, int nherm_out) noexcept {
        return l_total <= 12 && w_out <= 4116 && max_nK <= 400 && 2 * nherm_out <= 455;
    };
    const bool bra_fits_4wa = fits_4wa(w_bra_out, nherm_bra);
    const bool ket_fits_4wa = fits_4wa(w_ket_out, nherm_ket);
    const bool bra_fits_4wb = fits_4wb(w_bra_out, nherm_bra);
    const bool ket_fits_4wb = fits_4wb(w_ket_out, nherm_ket);
    const bool bra_fits_blk = fits_blk(w_bra_out, nherm_bra);
    const bool ket_fits_blk = fits_blk(w_ket_out, nherm_ket);

    // If both sides fit, the outer one is that with fewer primitive pairs, then smaller width.
    auto use_variant = [&](FockHermiteVariant variant, bool can_bra, bool can_ket) noexcept {
        choice.use_md = true;
        choice.variant = variant;
        if (can_bra && can_ket) {
            choice.outer_is_bra = (avg_bra_nprim != avg_ket_nprim)
                ? avg_bra_nprim < avg_ket_nprim
                : w_bra_out <= w_ket_out;
        } else {
            choice.outer_is_bra = can_bra;
        }
    };

    if (bra_fits_4wa || ket_fits_4wa) {
        // Take the larger 4-warp variant if only it can have the side with at most a third of
        // the other side's primitive pairs as the outer one.
        const bool prefer_b_for_nprim =
            (bra_fits_4wb && !bra_fits_4wa && ket_fits_4wa &&
             avg_ket_nprim >= 3.0 * avg_bra_nprim) ||
            (ket_fits_4wb && !ket_fits_4wa && bra_fits_4wa &&
             avg_bra_nprim >= 3.0 * avg_ket_nprim);
        if (prefer_b_for_nprim) {
            use_variant(FockHermiteVariant::Warp4Large, bra_fits_4wb, ket_fits_4wb);
        } else {
            use_variant(FockHermiteVariant::Warp4Small, bra_fits_4wa, ket_fits_4wa);
        }
    } else if (bra_fits_4wb || ket_fits_4wb) {
        use_variant(FockHermiteVariant::Warp4Large, bra_fits_4wb, ket_fits_4wb);
    } else if (bra_fits_blk || ket_fits_blk) {
        use_variant(FockHermiteVariant::Block, bra_fits_blk, ket_fits_blk);
    }
    return choice;
}

// Consecutive shell pairs of one bucket that form one side of a window.
struct FockPairRun {
    int count = 0;
    bool e_tilde_fits = true;
};

// Takes as many of the `max_count` pairs from `pair_begin` on as have E-tilde coefficients within
// `kFockOverflowETildeDoubles`, but at least one pair even if it exceeds this limit.
FockPairRun limit_fock_e_tilde_run(
    const DeviceBasisCache& bcache,
    int pair_begin,
    int max_count,
    bool low_order_only) noexcept
{
    FockPairRun run;
    std::size_t accum = 0;
    while (run.count < max_count) {
        const std::size_t need =
            bcache.pair_e_tilde_doubles(pair_begin + run.count, low_order_only);
        if (need > kFockOverflowETildeDoubles - accum) break;
        accum += need;
        ++run.count;
    }
    if (run.count == 0) {
        run.count = 1;
        run.e_tilde_fits = false;
    }
    return run;
}

// Launches the MD kernel for the quartets in `ctx.d_tasks`, which are at most `max_tasks`.
void launch_fock_md_window(
    const FockBatchContext& ctx,
    const FockDensityChunk& dens,
    const FockBucketPair& bp,
    const FockKernelChoice& choice,
    unsigned int max_tasks,
    const DeviceBasisCache::WindowETildeView& bra_e,
    const DeviceBasisCache::WindowETildeView& ket_e)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    const auto& bcache = ws_impl.basis_cache;
    const int mpc = ws_impl.multi_processor_count;
    const unsigned int blocks = (choice.variant == FockHermiteVariant::Block)
        ? std::min(max_tasks, static_cast<unsigned int>(std::max(1, 32 * mpc)))
        : std::min((max_tasks + 3u) / 4u, static_cast<unsigned int>(std::max(1, 64 * mpc)));

    const int l_bra = bp.la + bp.lb;
    const int l_ket = bp.lc + bp.ld;
    const auto& outer_e = choice.outer_is_bra ? bra_e : ket_e;
    const auto& inner_e = choice.outer_is_bra ? ket_e : bra_e;
    launch_fock_hermite_md(
        choice.variant, blocks,
        choice.outer_is_bra ? l_bra : l_ket,
        choice.outer_is_bra ? l_ket : l_bra,
        choice.outer_is_bra,
        ctx.d_tasks, ctx.d_task_count,
        bcache.d_shell_pairs.data(),
        bcache.d_shells.data(),
        bcache.d_prim_pairs.data(),
        outer_e.pair_base, outer_e.d_pair_offsets, outer_e.d_e_tilde, outer_e.low_order_only,
        inner_e.pair_base, inner_e.d_pair_offsets, inner_e.d_e_tilde, inner_e.low_order_only,
        ctx.rsh, ctx.prescale, *ws_impl.tables,
        ctx.nbf, dens.ndens, dens.d_D,
        dens.d_sym_flags, dens.single_d_sym,
        dens.d_J, dens.d_K, ws_impl.stream);
}

// Scratch of `fock_tier2_block_rys_kernel`, allocated at the first Tier-2 launch of a chunk.
struct FockTier2Scratch {
    GpuScratchScope& scope;
    std::size_t cart_stride = 0;
    double* d_cart = nullptr;
    double* d_xform = nullptr;
    double* d_vrr = nullptr;

    void ensure(int max_l, unsigned int blocks)
    {
        if (d_cart != nullptr) return;
        const int max_nc = gpu_ncart(max_l);
        cart_stride = static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
        d_cart = scope.alloc<double>(blocks * cart_stride);
        d_xform = scope.alloc<double>(blocks * cart_stride);
        const int max_l1 = max_l + 1;
        if (max_l1 * max_l1 * max_l1 * max_l1 > kPhCylSharedVrrMaxAxis) {
            d_vrr = scope.alloc<double>(blocks * 3u * 2401u);
        }
    }
};

// Launches the direct Rys kernel for the quartets in `ctx.d_tasks`: Tier-1 for `L_total <= 4`,
// otherwise Tier-2.
void launch_fock_rys_window(
    const FockBatchContext& ctx,
    const FockDensityChunk& dens,
    const FockBucketPair& bp,
    unsigned int max_tasks,
    FockTier2Scratch& tier2)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    const auto& bcache = ws_impl.basis_cache;
    cudaStream_t stream = ws_impl.stream;

    if (bp.l_total() <= 4) {
        dispatch_fock_tier1_kernel(
            bp.la, bp.lb, bp.lc, bp.ld,
            max_tasks,
            stream,
            ctx.d_tasks, ctx.d_task_count,
            bcache.d_shell_pairs.data(),
            bcache.d_shells.data(),
            bcache.d_prim_pairs.data(),
            ctx.rsh, ctx.prescale, *ws_impl.tables,
            ctx.nbf, dens.ndens, dens.d_D,
            dens.d_sym_flags, dens.single_d_sym,
            dens.d_J, dens.d_K);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    const auto max_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    tier2.ensure(bcache.max_l, max_blocks);
    fock_tier2_block_rys_kernel<<<
        std::min(max_tasks, max_blocks), kTier2FockThreads, 0, stream>>>(
        bp.la, bp.lb, bp.lc, bp.ld,
        ctx.d_tasks, ctx.d_task_count,
        bcache.d_shell_pairs.data(),
        bcache.d_shells.data(),
        bcache.d_prim_pairs.data(),
        ctx.rsh, ctx.prescale, *ws_impl.tables,
        ctx.nbf, dens.ndens, dens.d_D,
        dens.d_sym_flags, dens.single_d_sym,
        dens.d_J, dens.d_K,
        tier2.cart_stride, tier2.d_cart, tier2.d_xform, tier2.d_vrr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

// Contracts the quartets of one bucket pair in windows of at most `kMaxFockTaskChunk` candidates:
// screens each window on the device and launches the kernel for the quartets that remain.
void contract_fock_bucket_pair(
    const FockBatchContext& ctx,
    const FockDensityChunk& dens,
    const FockBucketPair& bp,
    FockTier2Scratch& tier2)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    const auto& bcache = ws_impl.basis_cache;
    cudaStream_t stream = ws_impl.stream;
    const int bra_off = bcache.bucket_offsets[bp.bra];
    const int ket_off = bcache.bucket_offsets[bp.ket];
    const int n_bra = bcache.bucket_counts[bp.bra];
    const int n_ket = bcache.bucket_counts[bp.ket];
    const FockKernelChoice choice = choose_fock_kernel(ctx.bkt, bp);

    // When the persistent basis-wide `d_e_tilde` cache overflows its byte cap, keep
    // `l <= 4, 5 <= L <= 12` quartets on the fast dual-`C_top` AO-Hermite MD kernels via
    // bounded per-window LIFO scratch chunks.
    const bool chunked_e_mode = choice.use_md && !ctx.have_e_cache;
    const bool low_order_only = ws_impl.tables->all_pair_top_valid;
    DeviceBasisCache::WindowETildeView cached_e;
    if (ctx.have_e_cache) {
        cached_e.d_pair_offsets = bcache.d_pair_e_offsets.data();
        cached_e.d_e_tilde = bcache.d_e_tilde.data();
        cached_e.valid = true;
    }

    for (int k_win = 0; k_win < n_ket;) {
        FockPairRun ket;
        ket.count = std::min(kMaxFockTaskChunk, n_ket - k_win);
        if (chunked_e_mode) {
            ket = limit_fock_e_tilde_run(bcache, ket_off + k_win, ket.count, low_order_only);
        }

        GpuScratchScope ket_scope(ws_impl.scratch_arena, stream);
        DeviceBasisCache::WindowETildeView ket_e = cached_e;
        if (chunked_e_mode && ket.e_tilde_fits) {
            ket_e = bcache.build_window_e_tilde_scratch(
                ket_off + k_win, ket.count, low_order_only,
                *ws_impl.tables, ket_scope, stream);
        }

        for (int b_win = 0; b_win < n_bra;) {
            FockPairRun bra;
            bra.count = std::min(kMaxFockTaskChunk / ket.count, n_bra - b_win);
            if (chunked_e_mode) {
                bra = limit_fock_e_tilde_run(bcache, bra_off + b_win, bra.count, low_order_only);
            }

            GpuScratchScope bra_scope(ws_impl.scratch_arena, stream);
            bra_scope.memset_zero(ctx.d_task_count, 1u);
            launch_screen_4c_fock_window(
                bcache.d_shell_pairs.data(),
                bra_off, b_win, bra.count,
                ket_off, k_win, ket.count,
                ctx.bra_pair_begin, ctx.bra_pair_end,
                bcache.nshells,
                dens.d_pair_l1,
                dens.d_row_l1_max,
                dens.d_global_l1,
                dens.host_global_l1,
                bp.max_prod_abs_ps,
                /*want_j=*/dens.d_J != nullptr, /*want_k=*/dens.d_K != nullptr,
                ctx.use_schwarz, /*is_deriv1=*/false, ctx.eff_cutoff, std::abs(ctx.prescale),
                ctx.d_tasks,
                ctx.d_task_count,
                stream);

            const auto max_tasks = static_cast<unsigned int>(bra.count * ket.count);
            if (choice.use_md && ket_e.valid && bra.e_tilde_fits) {
                DeviceBasisCache::WindowETildeView bra_e = ket_e;
                const bool same_run =
                    bp.bra == bp.ket && b_win == k_win && bra.count == ket.count;
                if (chunked_e_mode && !same_run) {
                    bra_e = bcache.build_window_e_tilde_scratch(
                        bra_off + b_win, bra.count, low_order_only,
                        *ws_impl.tables, bra_scope, stream);
                }
                launch_fock_md_window(ctx, dens, bp, choice, max_tasks, bra_e, ket_e);
            } else {
                launch_fock_rys_window(ctx, dens, bp, max_tasks, tier2);
            }
            b_win += bra.count;
        }
        k_win += ket.count;
    }
}

// Accumulates the folded `J` and `K` of a chunk over all quartets of the bra pair range.
void contract_fock_density_chunk(
    const FockBatchContext& ctx,
    const FockDensityChunk& dens,
    GpuScratchScope& chunk_scope)
{
    const auto& bcache = GpuInternalAccess::impl(ctx.ws).basis_cache;
    const AmBucketStats& bkt = ctx.bkt;
    const double abs_ps = std::abs(ctx.prescale);
    const double max_global_dfac = 4.0 * dens.host_global_l1;
    FockTier2Scratch tier2{chunk_scope};

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        FockBucketPair bp;
        bp.bra = static_cast<std::size_t>(b_bra);
        bp.la = b_bra / (kGpuMaxL + 1);
        bp.lb = b_bra % (kGpuMaxL + 1);
        if (bcache.bucket_counts[bp.bra] <= 0 ||
            bkt.max_tri[bp.bra] < ctx.bra_pair_begin ||
            bkt.min_tri[bp.bra] >= ctx.bra_pair_end) {
            continue;
        }

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            bp.ket = static_cast<std::size_t>(b_ket);
            bp.lc = b_ket / (kGpuMaxL + 1);
            bp.ld = b_ket % (kGpuMaxL + 1);
            if (bcache.bucket_counts[bp.ket] <= 0 ||
                bkt.min_tri[bp.ket] > bkt.max_tri[bp.bra]) {
                continue;
            }
            bp.max_prod_abs_ps =
                bcache.host_bucket_max_norm[bp.bra] * bcache.host_bucket_max_norm[bp.ket] * abs_ps;
            if (ctx.use_schwarz && dens.d_global_l1 == nullptr &&
                bp.max_prod_abs_ps * max_global_dfac < ctx.eff_cutoff) {
                continue;
            }
            contract_fock_bucket_pair(ctx, dens, bp, tier2);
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
    const std::size_t batch_elems = validate_fock_batch_args(
        ev, bra_pair_begin, bra_pair_end, ndens,
        D_or_d_D, J_or_d_J, K_or_d_K, io_is_device, cutoff, dnorms_envelope, caller);

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_fock_batch_range_gpu(
            ev, bra_pair_begin, bra_pair_end, ndens,
            D_or_d_D, J_or_d_J, K_or_d_K, io_is_device, ws, cutoff, dnorms_envelope);
        return;
    }

    if (batch_elems == 0 || (J_or_d_J == nullptr && K_or_d_K == nullptr)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    zero_fock_output(J_or_d_J, batch_elems, io_is_device, stream);
    zero_fock_output(K_or_d_K, batch_elems, io_is_device, stream);

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (ev.is_zero_operator() || bra_pair_begin == bra_pair_end ||
        !(std::abs(ev.prescaled_by()) > 0.0) || rsh.is_zero()) {
        return;
    }

    const BasisContext& basis = ev.bra_basis();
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
        ext_sb, want_auto_schwarz ? &eval_auto_pair_schwarz : nullptr,
        rsh_full, rsh_erf, rsh_omega,
        stream);

    GpuScratchScope fock_scope(ws_impl.scratch_arena, stream);
    FockBatchContext ctx{
        ws, basis, bra_pair_begin, bra_pair_end, rsh, ev.prescaled_by(), eff_cutoff};
    ctx.nbf = basis.nbf();
    ctx.mat_elems = ctx.nbf * ctx.nbf;
    ctx.use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    ctx.bkt = compute_am_bucket_stats(bcache);
    ctx.d_tasks = fock_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxFockTaskChunk));
    ctx.d_task_count = fock_scope.alloc<unsigned int>(1u);
    ctx.have_e_cache =
        has_fock_md_pairs(bcache) && bcache.ensure_e_tilde_cache(*ws_impl.tables, stream);

    FockBatchIo io{D_or_d_D, J_or_d_J, K_or_d_K, io_is_device, dnorms_envelope};
    if (io_is_device) prepare_device_fock_io(ctx, ndens, fock_scope, io);

    const std::size_t chunk_cap = fock_density_chunk_size(io, ctx.mat_elems);
    for (std::size_t begin = 0; begin < ndens; begin += chunk_cap) {
        const std::size_t chunk_ndens = std::min(chunk_cap, ndens - begin);
        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        FockDensityChunk dens;
        const bool nonzero = io_is_device
            ? load_device_fock_densities(ctx, io, begin, chunk_ndens, chunk_scope, dens)
            : load_host_fock_densities(ctx, io, begin, chunk_ndens, chunk_scope, dens);
        if (!nonzero) continue;
        contract_fock_density_chunk(ctx, dens, chunk_scope);
        finish_fock_density_chunk(ctx, io, begin, dens, chunk_scope);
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
