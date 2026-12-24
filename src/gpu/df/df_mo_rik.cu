// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 13 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`) 1-pass 2-index MO
// full transformation and bounded-VRAM direct RI-K orbital exchange matrices:
//   - `gpu::contract_3c_mo_transform`
//   - `gpu::contract_3c_mo_transform_aux_range`
//   - `gpu::contract_3c_ri_exchange`
//   - `gpu::contract_3c_ri_exchange_batch`
//   - `gpu::contract_3c_ri_exchange_asymmetric[_batch]`

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "df/df_driver_common.hpp"
#include "df/df_mo_rik_kernels.cuh"
#include "general_2body/general_2body_drivers.hpp"
#include "core/linalg.cuh"
#include "df/df_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr std::size_t kMaxRiKHalfTransformDoubles = 64u << 20;  // 64M doubles (512 MB)
inline constexpr std::size_t kRiKMetricTileRows = 128u;
inline constexpr std::size_t kRikMetricTileRows = 128u;
inline constexpr std::size_t kMaxRikAsymBtildeDoubles = 8u << 20;     // 8M doubles (64 MB)
inline constexpr std::size_t kMaxRikAsymRightDoubles = 16u << 20;     // 16M doubles (128 MB)
inline constexpr std::size_t kMaxRikOutDoubles = 32u << 20;           // 32M doubles (256 MB)

// ---------------------------------------------------------------------------
// 1. 1-Pass 2-Index MO Transform Tier-1 & Tier-2 CUDA kernels
//    - Tier-1 (`lp + l_hi + l_lo <= 4`): 0 B static shared memory.
//    - Tier-2 (`lp + l_hi + l_lo > 4`, 128 threads = 1 triplet):
//      Static shared memory = 36,612 B (`35.75 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_mo_transform_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_B_mo_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart0[54];
    double cart1[54];
    contract_3c_mo_transform_serial_device<64, 15>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_bra, sub_nbra, d_C_ket, sub_nket,
        rsh, prescale, tables,
        cart0, cart1, d_B_mo_out);
}

struct Df3cMoCartBlockPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int n_hi;
    int n_lo;
    int ncart3;
    int s_k;
    int s_l;
    double* cart0;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&)[3]) const noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDf3cBatchThreads) {
            const int ic = idx % n_lo;
            const int tmp = idx / n_lo;
            const int ib_c = tmp % n_hi;
            const int ia = tmp / n_hi;
            const GpuCcaComp cp = gpu_cca_component(lp, ia);
            const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
            cart0[idx] +=
                vrr_x[cl.lx * s_l + ch.lx * s_k + cp.lx] *
                vrr_y[cl.ly * s_l + ch.ly * s_k + cp.ly] *
                vrr_z[cl.lz * s_l + ch.lz * s_k + cp.lz];
        }
    }
};

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_mo_transform_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_B_mo_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kDf3cHalfSmallCartCap];
    __shared__ double s_small1[kDf3cHalfSmallCartCap];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        const bool use_small = (ncart3 <= kDf3cHalfSmallCartCap);
        double* cart0 = use_small
            ? s_small0
            : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* cart1 = use_small
            ? s_small1
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = tid; idx < ncart3; idx += kDf3cBatchThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cMoCartBlockPolicy policy{lp, l_hi, l_lo, n_hi, n_lo, ncart3, meta.s_k, meta.s_l, cart0};
        for_each_df3c_rys_vrr_root_device<0>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const double* blk = block_transform_3axis_scaled_device(
            lp, l_hi, l_lo,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform, cart0, cart1);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        double* s_c_ket = s_vrr;
        double* s_t_quarter = s_vrr + 28 * kDf3cMoTier2TileQ;

        for (std::size_t q0 = 0;
             q0 < sub_nket;
             q0 += static_cast<std::size_t>(kDf3cMoTier2TileQ)) {
            const std::size_t rem_q = sub_nket - q0;
            const int q_cnt = static_cast<int>(
                rem_q < static_cast<std::size_t>(kDf3cMoTier2TileQ)
                    ? rem_q
                    : static_cast<std::size_t>(kDf3cMoTier2TileQ));

            const int n_cket_lo = dim_lo * q_cnt;
            for (int idx = tid; idx < n_cket_lo; idx += kDf3cBatchThreads) {
                const int c = idx / q_cnt;
                const int qt = idx % q_cnt;
                s_c_ket[idx] =
                    d_C_ket[(bf_lo + static_cast<std::size_t>(c)) * sub_nket +
                            (q0 + static_cast<std::size_t>(qt))];
            }
            __syncthreads();

            const int n_tq_hi = dim_hi * q_cnt;
            const std::size_t total_pq = sub_nbra * static_cast<std::size_t>(q_cnt);
            for (int a = 0; a < dim_p; ++a) {
                const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                const double* blk_a = blk + a * dim_hi * dim_lo;

                for (int idx = tid; idx < n_tq_hi; idx += kDf3cBatchThreads) {
                    const int b = idx / q_cnt;
                    const int qt = idx % q_cnt;
                    const double* row_ab = blk_a + b * dim_lo;
                    double sum = 0.0;
                    for (int c = 0; c < dim_lo; ++c) {
                        sum = std::fma(row_ab[c], s_c_ket[c * q_cnt + qt], sum);
                    }
                    s_t_quarter[idx] = sum;
                }
                __syncthreads();

                double* dst_plane = d_B_mo_out + P_rel * sub_nbra * sub_nket + q0;
                for (std::size_t idx = static_cast<std::size_t>(tid);
                     idx < total_pq;
                     idx += static_cast<std::size_t>(kDf3cBatchThreads)) {
                    const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                    const int qt = static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                    double sum = 0.0;
                    for (int b = 0; b < dim_hi; ++b) {
                        const double cb =
                            d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                        sum = std::fma(cb, s_t_quarter[b * q_cnt + qt], sum);
                    }
                    if (sum != 0.0) {
                        gpu_atomic_add_f64(
                            dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
                    }
                }
                __syncthreads();
            }

            if (!same_obs) {
                const int n_cket_hi = dim_hi * q_cnt;
                for (int idx = tid; idx < n_cket_hi; idx += kDf3cBatchThreads) {
                    const int b = idx / q_cnt;
                    const int qt = idx % q_cnt;
                    s_c_ket[idx] =
                        d_C_ket[(bf_hi + static_cast<std::size_t>(b)) * sub_nket +
                                (q0 + static_cast<std::size_t>(qt))];
                }
                __syncthreads();

                const int n_tq_lo = dim_lo * q_cnt;
                for (int a = 0; a < dim_p; ++a) {
                    const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                    const double* blk_a = blk + a * dim_hi * dim_lo;

                    for (int idx = tid; idx < n_tq_lo; idx += kDf3cBatchThreads) {
                        const int c = idx / q_cnt;
                        const int qt = idx % q_cnt;
                        double sum = 0.0;
                        for (int b = 0; b < dim_hi; ++b) {
                            sum = std::fma(blk_a[b * dim_lo + c], s_c_ket[b * q_cnt + qt], sum);
                        }
                        s_t_quarter[idx] = sum;
                    }
                    __syncthreads();

                    double* dst_plane = d_B_mo_out + P_rel * sub_nbra * sub_nket + q0;
                    for (std::size_t idx = static_cast<std::size_t>(tid);
                         idx < total_pq;
                         idx += static_cast<std::size_t>(kDf3cBatchThreads)) {
                        const std::size_t p = idx / static_cast<std::size_t>(q_cnt);
                        const int qt = static_cast<int>(idx % static_cast<std::size_t>(q_cnt));
                        double sum = 0.0;
                        for (int c = 0; c < dim_lo; ++c) {
                            const double cb =
                                d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                            sum = std::fma(cb, s_t_quarter[c * q_cnt + qt], sum);
                        }
                        if (sum != 0.0) {
                            gpu_atomic_add_f64(
                                dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

}  // namespace

void rys_or_general_contract_3c_mo_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_or_d,
    std::size_t nmo_bra,
    const double* C_ket_or_d,
    std::size_t nmo_ket,
    double* B_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_bra_elems = checked_mul_size(nbf, nmo_bra, caller);
    const std::size_t c_ket_elems = checked_mul_size(nbf, nmo_ket, caller);
    const std::size_t mo_pair_elems = checked_mul_size(nmo_bra, nmo_ket, caller);
    const std::size_t b_elems = checked_mul_size(naux_sub, mo_pair_elems, caller);

    if (c_bra_elems > 0 && C_bra_or_d == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null C_bra_mo buffer");
    }
    if (c_ket_elems > 0 && C_ket_or_d == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null C_ket_mo buffer");
    }
    if (!io_is_device) {
        validate_host_finite(C_bra_or_d, c_bra_elems, "C_bra_mo", caller);
        if (C_ket_or_d != C_bra_or_d || c_ket_elems != c_bra_elems) {
            validate_host_finite(C_ket_or_d, c_ket_elems, "C_ket_mo", caller);
        }
    }
    if (b_elems > 0) {
        if (B_mo_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null B_mo_out buffer");
        }
        if (buffers_overlap(C_bra_or_d, c_bra_elems, B_mo_out_or_d, b_elems) ||
            buffers_overlap(C_ket_or_d, c_ket_elems, B_mo_out_or_d, b_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": MO input and B_mo_out buffers must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_mo_transform_aux_range_gpu(
            ev, aux_sh_begin, aux_sh_end,
            C_bra_or_d, nmo_bra, C_ket_or_d, nmo_ket, B_mo_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (b_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(B_mo_out_or_d, 0, b_elems * sizeof(double), stream));
        } else {
            std::fill_n(B_mo_out_or_d, b_elems, 0.0);
        }
    }
    if (b_elems == 0 || nbf == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/!io_is_device, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (obs_cache.host_shell_pairs.empty()) return;

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const std::size_t global_aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(aux_sh_begin)];
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    struct AuxCand {
        int p = 0;
        int l = 0;
        int np = 1;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    DfTaskWaveLauncher<Df3cContractTask> waves;

    auto flush_mo_waves = [&](std::size_t bf_base,
                              const double* d_c_bra,
                              std::size_t sub_nbra,
                              const double* d_c_ket,
                              std::size_t sub_nket,
                              double* d_b_out) {
        waves.flush(
            ws_impl.scratch_arena, stream,
            [&](const Df3cContractTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                df_3c_mo_transform_tier1_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                    d_t1, static_cast<int>(n_t1), bf_base,
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_bra, sub_nbra, d_c_ket, sub_nket,
                    ctx.rsh, ctx.prescale, tables_view, d_b_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            },
            [&](const Df3cContractTask* d_t2, std::size_t n_t2, int max_nc3,
                GpuScratchScope& wave_scope) {
                std::size_t cap_blocks = static_cast<std::size_t>(max_tier2_blocks);
                std::size_t stride = 0;
                double* d_cart_scr = nullptr;
                double* d_xform_scr = nullptr;
                if (max_nc3 > kDf3cHalfSmallCartCap) {
                    stride = static_cast<std::size_t>(max_nc3);
                    const std::size_t mem_cap = std::max<std::size_t>(
                        1u, kMaxDf3cBatchDeviceDoubles / (2u * stride));
                    cap_blocks = std::min(cap_blocks, mem_cap);
                }
                const unsigned int grid = static_cast<unsigned int>(
                    std::min<std::size_t>(n_t2, cap_blocks));
                if (stride > 0) {
                    const std::size_t need = static_cast<std::size_t>(grid) * stride;
                    d_cart_scr = wave_scope.alloc<double>(need);
                    d_xform_scr = wave_scope.alloc<double>(need);
                }
                df_3c_mo_transform_tier2_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                    d_t2, static_cast<int>(n_t2), bf_base,
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_bra, sub_nbra, d_c_ket, sub_nket,
                    ctx.rsh, ctx.prescale, tables_view,
                    d_cart_scr, d_xform_scr, stride, d_b_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            });
    };

    if (io_is_device) {
        for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.nprim_pairs <= 0) continue;
            aux_cands.push_back({p, sp.l, gpu_ncart(sp.l), 1.0});
        }
        if (aux_cands.empty()) return;

        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const int li = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
            const int lj = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
            const int l_obs_sum = li + lj;
            const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);
            for (const auto& ac : aux_cands) {
                const Df3cContractTask t{ac.p, pair_idx};
                if (ac.l + l_obs_sum <= 4) {
                    waves.push_tier1(t);
                } else {
                    waves.push_tier2(t, ac.np * n_obs2);
                }
                if (waves.size() >= kMaxDf3cBatchTasksPerWave) {
                    flush_mo_waves(
                        global_aux_bf0, C_bra_or_d, nmo_bra, C_ket_or_d, nmo_ket, B_mo_out_or_d);
                }
            }
        }
        flush_mo_waves(global_aux_bf0, C_bra_or_d, nmo_bra, C_ket_or_d, nmo_ket, B_mo_out_or_d);
        return;
    }

    const std::size_t max_aux_shell_dim = max_aux_shell_size(aux_basis, aux_sh_begin, aux_sh_end);
    const std::size_t ket_cap = std::max<std::size_t>(
        1u, std::min(nmo_ket, kMaxDf3cBatchDeviceDoubles / max_aux_shell_dim));
    const std::size_t bra_cap = std::max<std::size_t>(
        1u, std::min(nmo_bra,
                     kMaxDf3cBatchDeviceDoubles /
                         std::max<std::size_t>(1u, max_aux_shell_dim * ket_cap)));

    std::vector<double> host_b_sub;

    for (std::size_t p0 = 0; p0 < nmo_bra; p0 += bra_cap) {
        GpuScratchScope bra_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_nbra = std::min(bra_cap, nmo_bra - p0);
        const bool full_bra = (sub_nbra == nmo_bra);

        const std::vector<double> bra_shell_l1 =
            compute_shell_mo_col_l1_max(obs_basis, C_bra_or_d, nmo_bra, p0, p0 + sub_nbra);
        double max_bra_l1 = 0.0;
        for (const double v : bra_shell_l1) max_bra_l1 = std::max(max_bra_l1, v);
        if (!(max_bra_l1 > 0.0)) continue;

        double* d_c_bra = bra_scope.alloc<double>(nbf * sub_nbra);
        slice_matrix_cols_to_device_ptr(
            C_bra_or_d, /*src_is_device=*/false, nbf, nmo_bra, p0, sub_nbra, d_c_bra, stream);

        for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_cap) {
            GpuScratchScope ket_scope(ws_impl.scratch_arena, stream);
            const std::size_t sub_nket = std::min(ket_cap, nmo_ket - q0);
            const bool full_ket = (sub_nket == nmo_ket);
            const bool same_mo_slice =
                (C_bra_or_d == C_ket_or_d && nmo_bra == nmo_ket && p0 == q0 && sub_nbra == sub_nket);

            std::vector<double> ket_shell_l1;
            double max_ket_l1 = 0.0;
            if (same_mo_slice) {
                ket_shell_l1 = bra_shell_l1;
                max_ket_l1 = max_bra_l1;
            } else {
                ket_shell_l1 =
                    compute_shell_mo_col_l1_max(obs_basis, C_ket_or_d, nmo_ket, q0, q0 + sub_nket);
                for (const double v : ket_shell_l1) max_ket_l1 = std::max(max_ket_l1, v);
            }
            if (!(max_ket_l1 > 0.0)) continue;

            const double* d_c_ket_ptr = d_c_bra;
            if (!same_mo_slice) {
                double* d_ck = ket_scope.alloc<double>(nbf * sub_nket);
                slice_matrix_cols_to_device_ptr(
                    C_ket_or_d, /*src_is_device=*/false, nbf, nmo_ket, q0, sub_nket, d_ck, stream);
                d_c_ket_ptr = d_ck;
            }

            const std::size_t sub_plane = sub_nbra * sub_nket;
            const auto chunks = partition_aux_chunks(
                aux_basis, aux_sh_begin, aux_sh_end, sub_plane, kMaxDf3cBatchDeviceDoubles);

            for (const auto& ch : chunks) {
                const std::size_t chunk_elems = ch.nbf_chunk * sub_plane;
                aux_cands.clear();
                aux_cands.reserve(static_cast<std::size_t>(ch.sh_end - ch.sh_begin));
                for (int p = ch.sh_begin; p < ch.sh_end; ++p) {
                    const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                    if (sp.nprim_pairs <= 0) continue;
                    const double an = ctx.use_sb ? ctx.sb->aux_schwarz_norm(p) : 1.0;
                    if (ctx.use_sb && !(an > 0.0)) continue;
                    aux_cands.push_back({p, sp.l, gpu_ncart(sp.l), an});
                }
                if (aux_cands.empty()) continue;
                if (ctx.use_sb && aux_cands.size() > 1) {
                    std::stable_sort(
                        aux_cands.begin(), aux_cands.end(),
                        [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
                }
                const double max_aux_norm = aux_cands.front().norm;

                GpuScratchScope ch_scope(ws_impl.scratch_arena, stream);
                double* d_b_chunk = ch_scope.zero<double>(chunk_elems);

                for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                    const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                    const auto ui = static_cast<std::size_t>(kp.i);
                    const auto uj = static_cast<std::size_t>(kp.j);
                    const double f_mo = (kp.i == kp.j)
                        ? (bra_shell_l1[ui] * ket_shell_l1[ui])
                        : (bra_shell_l1[ui] * ket_shell_l1[uj] +
                           bra_shell_l1[uj] * ket_shell_l1[ui]);
                    if (!(f_mo > 0.0)) continue;

                    double obs_fac = 0.0;
                    if (ctx.use_sb) {
                        obs_fac = ctx.sb->schwarz_norm(kp.i, kp.j) * ctx.sb_scale * ctx.abs_ps * f_mo;
                        if (max_aux_norm * obs_fac < ctx.eff_cutoff) continue;
                    }

                    const int li = obs_shells[ui].contr[0].l;
                    const int lj = obs_shells[uj].contr[0].l;
                    const int l_obs_sum = li + lj;
                    const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);

                    for (const auto& ac : aux_cands) {
                        if (ctx.use_sb && ac.norm * obs_fac < ctx.eff_cutoff) break;
                        const Df3cContractTask t{ac.p, pair_idx};
                        if (ac.l + l_obs_sum <= 4) {
                            waves.push_tier1(t);
                        } else {
                            waves.push_tier2(t, ac.np * n_obs2);
                        }
                        if (waves.size() >= kMaxDf3cBatchTasksPerWave) {
                            flush_mo_waves(
                                ch.bf_begin, d_c_bra, sub_nbra, d_c_ket_ptr, sub_nket, d_b_chunk);
                        }
                    }
                }
                flush_mo_waves(ch.bf_begin, d_c_bra, sub_nbra, d_c_ket_ptr, sub_nket, d_b_chunk);

                const std::size_t rel_p0 = ch.bf_begin - global_aux_bf0;
                if (full_bra && full_ket) {
                    ch_scope.copy_d2h(
                        B_mo_out_or_d + rel_p0 * mo_pair_elems, d_b_chunk, chunk_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_b_sub.resize(chunk_elems);
                    ch_scope.copy_d2h(host_b_sub.data(), d_b_chunk, chunk_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t pr = 0; pr < ch.nbf_chunk; ++pr) {
                        double* dst_P = B_mo_out_or_d + (rel_p0 + pr) * mo_pair_elems;
                        const double* src_P = host_b_sub.data() + pr * sub_plane;
                        for (std::size_t pm = 0; pm < sub_nbra; ++pm) {
                            std::copy_n(
                                src_P + pm * sub_nket,
                                sub_nket,
                                dst_P + (p0 + pm) * nmo_ket + q0);
                        }
                    }
                }
            }
        }
    }
}

void rys_or_general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_or_d_m,
    std::size_t nsets,
    const double* const* C_mo_sets_or_d,
    const std::size_t* nmo_per_set,
    double* K_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t k_batch_elems = checked_mul_size(nsets, nbf2, caller);
    const std::size_t naux2 = checked_mul_size(naux, naux, caller);

    if (nsets > 0) {
        if (C_mo_sets_or_d == nullptr || nmo_per_set == nullptr) {
            throw std::invalid_argument(
                std::string(caller) + ": null C_mo_sets or nmo_per_set");
        }
    }
    if (k_batch_elems > 0 && K_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null K_batch_out buffer");
    }

    std::size_t nmo_total = 0u;
    for (std::size_t s = 0; s < nsets; ++s) {
        const std::size_t ns = nmo_per_set[s];
        nmo_total = checked_add_size(nmo_total, ns, caller);
        const std::size_t cs_elems = checked_mul_size(nbf, ns, caller);
        if (cs_elems > 0 && C_mo_sets_or_d[s] == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_mo_sets[s] buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C_mo_sets_or_d[s], cs_elems, "C_mo_sets[s]", caller);
        }
        if (k_batch_elems > 0 &&
            buffers_overlap(C_mo_sets_or_d[s], cs_elems, K_batch_or_d, k_batch_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": C_mo_sets[s] and K_batch_out must not overlap");
        }
    }
    if (nmo_total > 0 && nbf > 0 && naux > 0) {
        if (metric_or_d_m == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null metric_inv_aux buffer");
        }
        if (!io_is_device) {
            validate_host_finite(metric_or_d_m, naux2, "metric_inv_aux", caller);
        }
        if (buffers_overlap(metric_or_d_m, naux2, K_batch_or_d, k_batch_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": metric_inv_aux and K_batch_out must not overlap");
        }
    } else if (!io_is_device && metric_or_d_m != nullptr && naux2 > 0) {
        validate_host_finite(metric_or_d_m, naux2, "metric_inv_aux", caller);
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_ri_exchange_batch_gpu(
            ev, metric_or_d_m, nsets, C_mo_sets_or_d, nmo_per_set, K_batch_or_d,
            io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (k_batch_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_or_d, 0, k_batch_elems * sizeof(double), stream));
        } else {
            std::fill_n(K_batch_or_d, k_batch_elems, 0.0);
        }
    }
    if (k_batch_elems == 0 || naux == 0 || nmo_total == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);
    if (ws_impl.basis_cache.host_shell_pairs.empty()) return;

    const std::size_t max_aux_shell_dim = max_aux_shell_size(aux_basis, 0, aux_basis.nshells());
    const std::size_t set_batch_cap = io_is_device
        ? nsets
        : std::max<std::size_t>(
              1u, std::min(nsets, kMaxDf3cBatchDeviceDoubles / std::max<std::size_t>(1u, nbf2)));

    std::vector<std::size_t> grp_offs;
    std::vector<double> host_c_sub;
    std::vector<double> host_m_tile;

    for (std::size_t set_beg = 0; set_beg < nsets; set_beg += set_batch_cap) {
        GpuScratchScope set_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_nsets = std::min(set_batch_cap, nsets - set_beg);
        grp_offs.assign(sub_nsets + 1u, 0u);
        for (std::size_t s = 0; s < sub_nsets; ++s) {
            grp_offs[s + 1u] = grp_offs[s] + nmo_per_set[set_beg + s];
        }
        const std::size_t grp_nmo = grp_offs[sub_nsets];
        if (grp_nmo == 0) continue;

        double* d_K_dst = io_is_device
            ? (K_batch_or_d + set_beg * nbf2)
            : set_scope.zero<double>(sub_nsets * nbf2);

        const std::size_t full_aux_plane = naux * nbf;
        std::size_t mo_chunk_cap = grp_nmo;
        if (full_aux_plane > 0 && full_aux_plane <= kMaxRiKHalfTransformDoubles) {
            mo_chunk_cap = std::max<std::size_t>(
                1u, std::min(grp_nmo, kMaxRiKHalfTransformDoubles / full_aux_plane));
        } else {
            const std::size_t min_plane = std::max<std::size_t>(1u, max_aux_shell_dim * nbf);
            mo_chunk_cap = std::max<std::size_t>(
                1u, std::min(grp_nmo, kMaxRiKHalfTransformDoubles / min_plane));
        }

        for (std::size_t m0 = 0; m0 < grp_nmo; m0 += mo_chunk_cap) {
            GpuScratchScope mo_scope(ws_impl.scratch_arena, stream);
            const std::size_t sub_nmo = std::min(mo_chunk_cap, grp_nmo - m0);
            const std::size_t m1 = m0 + sub_nmo;

            const double* d_C_sub_ptr = nullptr;
            std::vector<double> c_shell_l1;

            if (io_is_device) {
                if (sub_nsets == 1u && m0 == 0u && sub_nmo == nmo_per_set[set_beg]) {
                    d_C_sub_ptr = C_mo_sets_or_d[set_beg];
                } else {
                    double* d_c_pack = mo_scope.zero<double>(nbf * sub_nmo);
                    for (std::size_t s = 0; s < sub_nsets; ++s) {
                        const std::size_t s_g0 = grp_offs[s];
                        const std::size_t s_g1 = grp_offs[s + 1u];
                        const std::size_t ov0 = std::max(m0, s_g0);
                        const std::size_t ov1 = std::min(m1, s_g1);
                        if (ov0 >= ov1) continue;
                        copy_strided_cols_device(
                            nbf,
                            C_mo_sets_or_d[set_beg + s], nmo_per_set[set_beg + s], ov0 - s_g0,
                            d_c_pack, sub_nmo, ov0 - m0,
                            ov1 - ov0,
                            stream);
                    }
                    d_C_sub_ptr = d_c_pack;
                }
            } else {
                host_c_sub.assign(nbf * sub_nmo, 0.0);
                for (std::size_t s = 0; s < sub_nsets; ++s) {
                    const std::size_t s_g0 = grp_offs[s];
                    const std::size_t s_g1 = grp_offs[s + 1u];
                    const std::size_t ov0 = std::max(m0, s_g0);
                    const std::size_t ov1 = std::min(m1, s_g1);
                    if (ov0 >= ov1) continue;
                    const std::size_t w = ov1 - ov0;
                    const std::size_t src_col0 = ov0 - s_g0;
                    const std::size_t dst_col0 = ov0 - m0;
                    const std::size_t ns = nmo_per_set[set_beg + s];
                    const double* C_s = C_mo_sets_or_d[set_beg + s];
                    for (std::size_t mu = 0; mu < nbf; ++mu) {
                        std::copy_n(C_s + mu * ns + src_col0, w,
                                    host_c_sub.data() + mu * sub_nmo + dst_col0);
                    }
                }
                c_shell_l1 =
                    compute_shell_mo_col_l1_max(obs_basis, host_c_sub.data(), sub_nmo, 0u, sub_nmo);
                double max_c_l1 = 0.0;
                for (const double v : c_shell_l1) max_c_l1 = std::max(max_c_l1, v);
                if (!(max_c_l1 > 0.0)) continue;

                d_C_sub_ptr = mo_scope.upload(host_c_sub.data(), host_c_sub.size());
            }

            const std::size_t ld_row = nbf * sub_nmo;
            const auto aux_chunks =
                partition_aux_chunks(aux_basis, ld_row, kMaxRiKHalfTransformDoubles);
            if (aux_chunks.empty()) continue;

            const bool single_aux_chunk = (aux_chunks.size() == 1u);
            const std::size_t p_tile_cap = std::max<std::size_t>(
                1u,
                std::min(kRiKMetricTileRows,
                         kMaxRiKHalfTransformDoubles / std::max<std::size_t>(1u, ld_row)));
            const double* c_l1_ptr = io_is_device ? nullptr : c_shell_l1.data();

            for (std::size_t ca = 0; ca < aux_chunks.size(); ++ca) {
                GpuScratchScope ca_scope(ws_impl.scratch_arena, stream);
                const auto& ch_a = aux_chunks[ca];
                double* d_B_a = ca_scope.alloc<double>(ch_a.nbf_chunk * ld_row);
                eval_df3c_half_transform_chunk_to_device(
                    aux_basis, obs_basis, ch_a.sh_begin, ch_a.sh_end,
                    ctx.sb, ctx.sb_scale, ctx.use_sb, ctx.eff_cutoff,
                    c_l1_ptr, ctx.rsh, ctx.prescale, sub_nmo,
                    d_B_a, ws, d_C_sub_ptr);

                for (std::size_t cb = 0; cb < aux_chunks.size(); ++cb) {
                    GpuScratchScope cb_scope(ws_impl.scratch_arena, stream);
                    const auto& ch_b = aux_chunks[cb];
                    const double* d_B_b_ptr = d_B_a;
                    if (cb != ca) {
                        double* d_B_b = cb_scope.alloc<double>(ch_b.nbf_chunk * ld_row);
                        eval_df3c_half_transform_chunk_to_device(
                            aux_basis, obs_basis, ch_b.sh_begin, ch_b.sh_end,
                            ctx.sb, ctx.sb_scale, ctx.use_sb, ctx.eff_cutoff,
                            c_l1_ptr, ctx.rsh, ctx.prescale, sub_nmo,
                            d_B_b, ws, d_C_sub_ptr);
                        d_B_b_ptr = d_B_b;
                    }

                    const std::size_t max_p_tile = std::min(p_tile_cap, ch_a.nbf_chunk);
                    double* d_W_tile_ptr = cb_scope.alloc<double>(max_p_tile * ld_row);
                    double* d_M_tile_buf = io_is_device
                        ? nullptr
                        : cb_scope.alloc<double>(max_p_tile * ch_b.nbf_chunk);

                    for (std::size_t p0 = 0; p0 < ch_a.nbf_chunk; p0 += p_tile_cap) {
                        const std::size_t p_cnt = std::min(p_tile_cap, ch_a.nbf_chunk - p0);
                        const std::size_t global_P0 = ch_a.bf_begin + p0;

                        const double* d_M_tile_ptr = nullptr;
                        std::size_t m_lda = ch_b.nbf_chunk;
                        if (io_is_device) {
                            d_M_tile_ptr = metric_or_d_m + global_P0 * naux + ch_b.bf_begin;
                            m_lda = naux;
                        } else if (single_aux_chunk && ch_b.nbf_chunk == naux) {
                            cb_scope.copy_h2d(
                                d_M_tile_buf, metric_or_d_m + global_P0 * naux, p_cnt * naux);
                            d_M_tile_ptr = d_M_tile_buf;
                            m_lda = naux;
                        } else {
                            host_m_tile.resize(p_cnt * ch_b.nbf_chunk);
                            for (std::size_t pr = 0; pr < p_cnt; ++pr) {
                                std::copy_n(
                                    metric_or_d_m + (global_P0 + pr) * naux + ch_b.bf_begin,
                                    ch_b.nbf_chunk,
                                    host_m_tile.data() + pr * ch_b.nbf_chunk);
                            }
                            cb_scope.copy_h2d(d_M_tile_buf, host_m_tile.data(), host_m_tile.size());
                            d_M_tile_ptr = d_M_tile_buf;
                            m_lda = ch_b.nbf_chunk;
                        }

                        launch_gpu_dgemm(
                            /*trans_a=*/false,
                            /*trans_b=*/false,
                            /*M=*/p_cnt,
                            /*N=*/ld_row,
                            /*K=*/ch_b.nbf_chunk,
                            /*alpha=*/1.0,
                            d_M_tile_ptr,
                            m_lda,
                            d_B_b_ptr,
                            ld_row,
                            /*beta=*/0.0,
                            d_W_tile_ptr,
                            ld_row,
                            stream);

                        const double* d_B_a_slice = d_B_a + p0 * ld_row;
                        for (std::size_t s = 0; s < sub_nsets; ++s) {
                            const std::size_t s_g0 = grp_offs[s];
                            const std::size_t s_g1 = grp_offs[s + 1u];
                            const std::size_t ov0 = std::max(m0, s_g0);
                            const std::size_t ov1 = std::min(m1, s_g1);
                            if (ov0 >= ov1) continue;
                            launch_gpu_rik_outer_accum(
                                /*nplanes=*/1u,
                                p_cnt,
                                nbf,
                                /*ld_mo_a=*/sub_nmo,
                                /*col_beg_a=*/ov0 - m0,
                                /*ld_mo_b=*/sub_nmo,
                                /*col_beg_b=*/ov0 - m0,
                                /*col_width=*/ov1 - ov0,
                                /*alpha=*/1.0,
                                /*broadcast_a=*/false,
                                /*broadcast_b=*/false,
                                d_B_a_slice,
                                d_W_tile_ptr,
                                d_K_dst + s * nbf2,
                                stream);
                        }
                    }
                }
            }
        }

        if (!io_is_device) {
            set_scope.copy_d2h(K_batch_or_d + set_beg * nbf2, d_K_dst, sub_nsets * nbf2);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_or_d_m,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t k_batch_elems = checked_mul_size(nvecs, nbf2, caller);
    const std::size_t naux2 = checked_mul_size(naux, naux, caller);
    const std::size_t c_left_elems = checked_mul_size(nbf, nmo, caller);
    const std::size_t c_right_elems = checked_mul_size(nvecs, c_left_elems, caller);

    if (k_batch_elems > 0 && K_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null K_batch_out buffer");
    }
    if (nvecs > 0) {
        if (c_left_elems > 0 && C_left_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_left_mo buffer");
        }
        if (c_right_elems > 0 && C_right_batch_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_right_batch buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C_left_or_d, c_left_elems, "C_left_mo", caller);
            if (C_right_batch_or_d != C_left_or_d || c_right_elems != c_left_elems) {
                validate_host_finite(C_right_batch_or_d, c_right_elems, "C_right_batch", caller);
            }
        }
    }
    if (nvecs > 0 && nmo > 0 && nbf > 0 && naux > 0) {
        if (metric_or_d_m == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null metric_inv_aux buffer");
        }
        if (!io_is_device) {
            validate_host_finite(metric_or_d_m, naux2, "metric_inv_aux", caller);
        }
    } else if (!io_is_device && metric_or_d_m != nullptr && naux2 > 0) {
        validate_host_finite(metric_or_d_m, naux2, "metric_inv_aux", caller);
    }

    if (k_batch_elems > 0) {
        if ((nvecs > 0 && buffers_overlap(C_left_or_d, c_left_elems, K_batch_or_d, k_batch_elems)) ||
            buffers_overlap(C_right_batch_or_d, c_right_elems, K_batch_or_d, k_batch_elems) ||
            (metric_or_d_m != nullptr &&
             buffers_overlap(metric_or_d_m, naux2, K_batch_or_d, k_batch_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and K_batch_out buffers must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_ri_exchange_asymmetric_batch_gpu(
            ev, metric_or_d_m, C_left_or_d, nmo, nvecs, C_right_batch_or_d, K_batch_or_d,
            io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (k_batch_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_or_d, 0, k_batch_elems * sizeof(double), stream));
        } else {
            std::fill_n(K_batch_or_d, k_batch_elems, 0.0);
        }
    }
    if (k_batch_elems == 0 || naux == 0 || nmo == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/!io_is_device, ws_impl);
    if (ws_impl.basis_cache.host_shell_pairs.empty()) return;

    const bool use_sb = !io_is_device && ctx.use_sb;
    const std::size_t max_aux_sh_dim = max_aux_shell_size(aux_basis, 0, aux_basis.nshells());

    const std::size_t vec_batch_cap = io_is_device
        ? nvecs
        : std::max<std::size_t>(
              1u, std::min(nvecs, kMaxRikOutDoubles / std::max<std::size_t>(1u, nbf2)));

    const std::size_t full_aux_plane = naux * nbf;
    std::size_t mo_chunk_cap = nmo;
    if (full_aux_plane > 0 && full_aux_plane <= kMaxRikAsymBtildeDoubles) {
        mo_chunk_cap = std::max<std::size_t>(
            1u, std::min(nmo, kMaxRikAsymBtildeDoubles / full_aux_plane));
    } else {
        const std::size_t min_plane = std::max<std::size_t>(1u, max_aux_sh_dim * nbf);
        mo_chunk_cap = std::max<std::size_t>(
            1u, std::min(nmo, kMaxRikAsymBtildeDoubles / min_plane));
    }

    std::vector<double> host_c_pack;
    std::vector<double> host_mt_tile;

    for (std::size_t vec_beg = 0; vec_beg < nvecs; vec_beg += vec_batch_cap) {
        GpuScratchScope vec_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_nvecs = std::min(vec_batch_cap, nvecs - vec_beg);
        double* d_K_dst = io_is_device
            ? (K_batch_or_d + vec_beg * nbf2)
            : vec_scope.zero<double>(sub_nvecs * nbf2);

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_chunk_cap) {
            GpuScratchScope mo_scope(ws_impl.scratch_arena, stream);
            const std::size_t sub_nmo = std::min(mo_chunk_cap, nmo - m0);
            const std::size_t ld_left = nbf * sub_nmo;

            std::vector<double> left_sh_l1;
            const double* d_c_left_sub = nullptr;
            if (!io_is_device) {
                left_sh_l1 = compute_shell_mo_col_l1_max(
                    obs_basis, C_left_or_d, nmo, m0, m0 + sub_nmo);
                double max_left_l1 = 0.0;
                for (const double v : left_sh_l1) max_left_l1 = std::max(max_left_l1, v);
                if (!(max_left_l1 > 0.0)) continue;

                host_c_pack.resize(nbf * sub_nmo);
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    std::copy_n(C_left_or_d + mu * nmo + m0, sub_nmo,
                                host_c_pack.data() + mu * sub_nmo);
                }
                d_c_left_sub = mo_scope.upload(host_c_pack.data(), host_c_pack.size());
            } else if (m0 == 0u && sub_nmo == nmo) {
                d_c_left_sub = C_left_or_d;
            } else {
                double* d_tmp = mo_scope.alloc<double>(nbf * sub_nmo);
                slice_matrix_cols_to_device_ptr(
                    C_left_or_d, /*src_is_device=*/true,
                    nbf, nmo, m0, sub_nmo, d_tmp, stream);
                d_c_left_sub = d_tmp;
            }

            const auto aux_chunks =
                partition_aux_chunks(aux_basis, ld_left, kMaxRikAsymBtildeDoubles);
            if (aux_chunks.empty()) continue;

            std::size_t max_chunk_naux = 1u;
            for (const auto& ch : aux_chunks) {
                max_chunk_naux = std::max(max_chunk_naux, ch.nbf_chunk);
            }
            const std::size_t v_step = std::max<std::size_t>(
                1u,
                std::min(sub_nvecs,
                         kMaxRikAsymRightDoubles /
                             std::max<std::size_t>(1u, max_chunk_naux * ld_left)));
            const std::size_t q_tile_cap = std::max<std::size_t>(
                1u,
                std::min(kRikMetricTileRows,
                         kMaxRikAsymBtildeDoubles / std::max<std::size_t>(1u, ld_left)));
            const double* left_l1_ptr = io_is_device ? nullptr : left_sh_l1.data();

            for (std::size_t cq = 0; cq < aux_chunks.size(); ++cq) {
                GpuScratchScope cq_scope(ws_impl.scratch_arena, stream);
                const auto& ch_q = aux_chunks[cq];
                double* d_B_tilde_q = cq_scope.alloc<double>(ch_q.nbf_chunk * ld_left);

                for (std::size_t cp = 0; cp < aux_chunks.size(); ++cp) {
                    GpuScratchScope cp_scope(ws_impl.scratch_arena, stream);
                    const auto& ch_p = aux_chunks[cp];
                    double* d_B_p = cp_scope.alloc<double>(ch_p.nbf_chunk * ld_left);
                    eval_df3c_half_transform_chunk_to_device(
                        aux_basis, obs_basis, ch_p.sh_begin, ch_p.sh_end,
                        ctx.sb, ctx.sb_scale, use_sb, ctx.eff_cutoff,
                        left_l1_ptr, ctx.rsh, ctx.prescale, sub_nmo,
                        d_B_p, ws, d_c_left_sub);

                    if (io_is_device) {
                        launch_gpu_dgemm(
                            /*trans_a=*/true,
                            /*trans_b=*/false,
                            /*M=*/ch_q.nbf_chunk,
                            /*N=*/ld_left,
                            /*K=*/ch_p.nbf_chunk,
                            /*alpha=*/1.0,
                            metric_or_d_m + ch_p.bf_begin * naux + ch_q.bf_begin,
                            /*lda=*/naux,
                            d_B_p,
                            /*ldb=*/ld_left,
                            /*beta=*/(cp > 0u) ? 1.0 : 0.0,
                            d_B_tilde_q,
                            /*ldc=*/ld_left,
                            stream);
                    } else {
                        double* d_mt_tile = cp_scope.alloc<double>(q_tile_cap * ch_p.nbf_chunk);
                        for (std::size_t q0 = 0; q0 < ch_q.nbf_chunk; q0 += q_tile_cap) {
                            const std::size_t q_cnt = std::min(q_tile_cap, ch_q.nbf_chunk - q0);
                            host_mt_tile.resize(q_cnt * ch_p.nbf_chunk);
                            for (std::size_t qr = 0; qr < q_cnt; ++qr) {
                                const std::size_t gq = ch_q.bf_begin + q0 + qr;
                                double* dst_row = host_mt_tile.data() + qr * ch_p.nbf_chunk;
                                for (std::size_t pr = 0; pr < ch_p.nbf_chunk; ++pr) {
                                    const std::size_t gp = ch_p.bf_begin + pr;
                                    dst_row[pr] = metric_or_d_m[gp * naux + gq];
                                }
                            }
                            cp_scope.copy_h2d(d_mt_tile, host_mt_tile.data(), host_mt_tile.size());
                            launch_gpu_dgemm(
                                /*trans_a=*/false,
                                /*trans_b=*/false,
                                /*M=*/q_cnt,
                                /*N=*/ld_left,
                                /*K=*/ch_p.nbf_chunk,
                                /*alpha=*/1.0,
                                d_mt_tile,
                                /*lda=*/ch_p.nbf_chunk,
                                d_B_p,
                                /*ldb=*/ld_left,
                                /*beta=*/(cp > 0u) ? 1.0 : 0.0,
                                d_B_tilde_q + q0 * ld_left,
                                /*ldc=*/ld_left,
                                stream);
                        }
                    }
                }

                for (std::size_t v0 = 0; v0 < sub_nvecs; v0 += v_step) {
                    GpuScratchScope v_scope(ws_impl.scratch_arena, stream);
                    const std::size_t cur_nv = std::min(v_step, sub_nvecs - v0);
                    const std::size_t tot_r_nmo = cur_nv * sub_nmo;

                    const double* d_c_right_sub = nullptr;
                    std::vector<double> right_sh_l1;
                    if (io_is_device) {
                        if (cur_nv == 1u && m0 == 0u && sub_nmo == nmo) {
                            d_c_right_sub = C_right_batch_or_d + (vec_beg + v0) * c_left_elems;
                        } else {
                            double* d_cr = v_scope.alloc<double>(nbf * tot_r_nmo);
                            for (std::size_t v = 0; v < cur_nv; ++v) {
                                const double* d_Cr =
                                    C_right_batch_or_d + (vec_beg + v0 + v) * c_left_elems;
                                copy_strided_cols_device(
                                    nbf, d_Cr, nmo, m0,
                                    d_cr, tot_r_nmo, v * sub_nmo,
                                    sub_nmo, stream);
                            }
                            d_c_right_sub = d_cr;
                        }
                    } else {
                        host_c_pack.resize(nbf * tot_r_nmo);
                        for (std::size_t v = 0; v < cur_nv; ++v) {
                            const double* C_r =
                                C_right_batch_or_d + (vec_beg + v0 + v) * c_left_elems;
                            for (std::size_t mu = 0; mu < nbf; ++mu) {
                                std::copy_n(C_r + mu * nmo + m0, sub_nmo,
                                            host_c_pack.data() + mu * tot_r_nmo + v * sub_nmo);
                            }
                        }
                        right_sh_l1 = compute_shell_mo_col_l1_max(
                            obs_basis, host_c_pack.data(), tot_r_nmo, 0u, tot_r_nmo);
                        double max_right_l1 = 0.0;
                        for (const double v : right_sh_l1) {
                            max_right_l1 = std::max(max_right_l1, v);
                        }
                        if (!(max_right_l1 > 0.0)) continue;
                        d_c_right_sub = v_scope.upload(host_c_pack.data(), host_c_pack.size());
                    }

                    double* d_B_right = v_scope.alloc<double>(ch_q.nbf_chunk * nbf * tot_r_nmo);
                    eval_df3c_half_transform_chunk_to_device(
                        aux_basis, obs_basis, ch_q.sh_begin, ch_q.sh_end,
                        ctx.sb, ctx.sb_scale, use_sb, ctx.eff_cutoff,
                        io_is_device ? nullptr : right_sh_l1.data(),
                        ctx.rsh, ctx.prescale, tot_r_nmo,
                        d_B_right, ws, d_c_right_sub);

                    for (std::size_t v = 0; v < cur_nv; ++v) {
                        launch_gpu_rik_outer_accum(
                            /*nplanes=*/1u,
                            ch_q.nbf_chunk,
                            nbf,
                            /*ld_mo_a=*/sub_nmo,
                            /*col_beg_a=*/0u,
                            /*ld_mo_b=*/tot_r_nmo,
                            /*col_beg_b=*/v * sub_nmo,
                            /*col_width=*/sub_nmo,
                            /*alpha=*/1.0,
                            /*broadcast_a=*/false,
                            /*broadcast_b=*/false,
                            d_B_tilde_q,
                            d_B_right,
                            d_K_dst + (v0 + v) * nbf2,
                            stream);
                    }
                }
            }
        }

        if (!io_is_device) {
            vec_scope.copy_d2h(K_batch_or_d + vec_beg * nbf2, d_K_dst, sub_nvecs * nbf2);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace detail

void contract_3c_mo_transform(
    const Evaluator& ev,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_mo_transform: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const BasisContext& aux_basis =
        (ev.braket() == BraKet::xs_xx) ? ev.bra_basis() : ev.ket_basis();
    contract_3c_mo_transform_aux_range(
        ev, 0, aux_basis.nshells(), C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, ws, cutoff);
}

void contract_3c_mo_transform_aux_range(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_mo_transform_aux_range_gpu(
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, B_mo_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_mo_transform_aux_range");
}

void contract_3c_ri_exchange(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_out,
    Workspace& ws,
    double cutoff)
{
    const double* c_sets[1] = {C_mo};
    const std::size_t nmos[1] = {nmo};
    detail::rys_or_general_contract_3c_ri_exchange_batch_gpu(
        ev, metric_inv_aux, 1u, c_sets, nmos, K_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_ri_exchange");
}

void contract_3c_ri_exchange_batch(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_ri_exchange_batch_gpu(
        ev, metric_inv_aux, nsets, C_mo_sets, nmo_per_set, K_batch_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_ri_exchange_batch");
}


// ===========================================================================
// 1. Bilinear Asymmetric / Transition-Density RI-K Exchange (`d0`)
// ===========================================================================

void contract_3c_ri_exchange_asymmetric(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    const double* C_right_mo,
    std::size_t nmo,
    double* K_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
        ev, metric_inv_aux, C_left_mo, nmo, 1u, C_right_mo, K_out,
        /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_3c_ri_exchange_asymmetric");
}

void contract_3c_ri_exchange_asymmetric_batch(
    const Evaluator& ev,
    const double* metric_inv_aux,
    const double* C_left_mo,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch,
    double* K_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_ri_exchange_asymmetric_batch_gpu(
        ev, metric_inv_aux, C_left_mo, nmo, nvecs, C_right_batch, K_batch_out,
        /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_3c_ri_exchange_asymmetric_batch");
}

}  // namespace libaoint::gpu
