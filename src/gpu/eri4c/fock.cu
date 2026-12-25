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
        ext_sb, want_auto_schwarz ? &eval_auto_pair_schwarz : nullptr,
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
                        launch_screen_4c_fock_window(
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
                            use_schwarz, /*is_deriv1=*/false, eff_cutoff, abs_ps,
                            d_tasks,
                            d_task_count,
                            stream);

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

                        if (win_can_md) {
                            const FockHermiteVariant variant = use_md_4warp_a
                                ? FockHermiteVariant::Warp4Small
                                : (use_md_4warp_b ? FockHermiteVariant::Warp4Large
                                                  : FockHermiteVariant::Block);
                            const unsigned int blocks = use_md_block
                                ? std::min(window_pairs, max_md_block_blocks)
                                : std::min((window_pairs + 3u) / 4u, max_md_4warp_blocks);
                            launch_fock_hermite_md(
                                variant, blocks, l_out, l_in, outer_is_bra,
                                d_tasks, d_task_count,
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bcache.d_prim_pairs.data(),
                                o_e_idx_base, o_e_off, o_e_val, o_e_low,
                                i_e_idx_base, i_e_off, i_e_val, i_e_low,
                                rsh, prescale, tables_view,
                                nbf, chunk_ndens, d_D_chunk,
                                d_sym_chunk, single_d_sym,
                                d_J_chunk, d_K_chunk, stream);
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
