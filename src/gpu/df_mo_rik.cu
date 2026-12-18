// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 13 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`) 1-pass 2-index MO
// full transformation and bounded-VRAM direct RI-K orbital exchange matrices:
//   - `gpu::contract_3c_mo_transform`
//   - `gpu::contract_3c_mo_transform_aux_range`
//   - `gpu::contract_3c_ri_exchange`
//   - `gpu::contract_3c_ri_exchange_batch`

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "df_mo_rik_kernels.cuh"
#include "driver_common.hpp"
#include "general_2body_kernels.cuh"
#include "linalg.cuh"
#include "rys_device_drivers.hpp"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr std::size_t kMaxRiKHalfTransformDoubles = 16u << 20;  // 16M doubles (128 MB)
inline constexpr std::size_t kRiKMetricTileRows = 128u;

// ---------------------------------------------------------------------------
// 1. 1-Pass 2-Index MO Transform Tier-1 & Tier-2 CUDA kernels
//    - Tier-1 (`lp + l_hi + l_lo <= 4`): 0 B static shared memory.
//    - Tier-2 (`lp + l_hi + l_lo > 4`, 128 threads = 1 triplet):
//      Static shared memory = 36,612 B (`35.75 KB < 48 KB` Pascal sm_61 limit),
//      reusing `s_vrr` (`1,176` doubles) after the 3-axis transform as
//      `s_c_ket[28*16]` + `s_t_quarter[28*16]` (`896` doubles).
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

    double cart0[36];
    double cart1[36];
    contract_3c_mo_transform_serial_device<64, 15>(
        tasks[tid], aux_bf_base,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_bra, sub_nbra, d_C_ket, sub_nket,
        rsh, prescale, tables,
        cart0, cart1, d_B_mo_out);
}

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

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (tid == 0) {
                    const double base_pref =
                        kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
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
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        const int ax = tid;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo,
                            (ax == 1) ? s_pw[r] : 1.0,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01,
                            s_vrr + ax * 392);
                    }
                    __syncthreads();

                    const int n_obs2 = n_hi * n_lo;
                    for (int idx = tid; idx < ncart3; idx += kDf3cBatchThreads) {
                        const int ic = idx % n_lo;
                        const int tmp = idx / n_lo;
                        const int ib_c = tmp % n_hi;
                        const int ia = tmp / n_hi;
                        (void)n_obs2;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        cart0[idx] +=
                            vrr_x[cl.lx * s_l + ch.lx * s_k + cp.lx] *
                            vrr_y[cl.ly * s_l + ch.ly * s_k + cp.ly] *
                            vrr_z[cl.lz * s_l + ch.lz * s_k + cp.lz];
                    }
                    __syncthreads();
                }
            }
        }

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

        // Reuse `s_vrr` (1,176 doubles) for 2-stage MO micro-tiling:
        // `s_c_ket[28 * 16]` (448 doubles) + `s_t_quarter[28 * 16]` (448 doubles) = 896 <= 1176.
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

            // 1. Direct orientation `(mu in s_hi, nu in s_lo)`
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
                    gpu_atomic_add_f64(
                        dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
                }
                __syncthreads();
            }

            // 2. Transposed orientation `(nu in s_lo on bra, mu in s_hi on ket)` when `i != j`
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
                        gpu_atomic_add_f64(
                            dst_plane + p * sub_nket + static_cast<std::size_t>(qt), sum);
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

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (!io_is_device && sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign(rsh)) {
        auto_sb = build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);
    if (obs_cache.host_shell_pairs.empty()) return;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const std::size_t global_aux_bf0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];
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
    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;

    if (io_is_device) {
        GpuScratchScope scratch(ws_impl.scratch_arena, stream);
        for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.nprim_pairs <= 0) continue;
            aux_cands.push_back({p, sp.l, gpu_ncart(sp.l), 1.0});
        }
        if (aux_cands.empty()) return;

        int max_t2_ncart3 = 0;
        double* d_cart_scr = nullptr;
        double* d_xform_scr = nullptr;
        std::size_t allocated_stride_elems = 0;

        auto flush_dev_batch = [&]() {
            const std::size_t n_t1 = tier1_tasks.size();
            const std::size_t n_t2 = tier2_tasks.size();
            if (n_t1 + n_t2 == 0) return;

            upload_buf.clear();
            upload_buf.reserve(n_t1 + n_t2);
            upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
            upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                df_3c_mo_transform_tier1_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    global_aux_bf0,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    C_bra_or_d, nmo_bra,
                    C_ket_or_d, nmo_ket,
                    rsh, prescale, tables_view,
                    B_mo_out_or_d);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                std::size_t stride = 0;
                if (max_t2_ncart3 > kDf3cHalfSmallCartCap) {
                    stride = static_cast<std::size_t>(max_t2_ncart3);
                    const std::size_t need = static_cast<std::size_t>(grid) * stride;
                    if (need > allocated_stride_elems) {
                        d_cart_scr = scratch.alloc<double>(need);
                        d_xform_scr = scratch.alloc<double>(need);
                        allocated_stride_elems = need;
                    }
                }
                df_3c_mo_transform_tier2_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    global_aux_bf0,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    C_bra_or_d, nmo_bra,
                    C_ket_or_d, nmo_ket,
                    rsh, prescale, tables_view,
                    d_cart_scr, d_xform_scr, stride,
                    B_mo_out_or_d);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            tier1_tasks.clear();
            tier2_tasks.clear();
            max_t2_ncart3 = 0;
        };

        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const int li = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
            const int lj = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
            const int l_obs_sum = li + lj;
            const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);
            for (const auto& ac : aux_cands) {
                const Df3cContractTask t{ac.p, pair_idx};
                if (ac.l + l_obs_sum <= 4) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                    max_t2_ncart3 = std::max(max_t2_ncart3, ac.np * n_obs2);
                }
                if (tier1_tasks.size() + tier2_tasks.size() >= kMaxDf3cBatchTasksPerWave) {
                    flush_dev_batch();
                }
            }
        }
        flush_dev_batch();
        return;
    }

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    std::size_t max_aux_shell_dim = 1u;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_aux_shell_dim = std::max(max_aux_shell_dim, aux_basis.shell_size(p));
    }

    const std::size_t ket_cap = std::max<std::size_t>(
        1u, std::min(nmo_ket, kMaxDf3cBatchDeviceDoubles / max_aux_shell_dim));
    const std::size_t bra_cap = std::max<std::size_t>(
        1u, std::min(nmo_bra,
                     kMaxDf3cBatchDeviceDoubles /
                         std::max<std::size_t>(1u, max_aux_shell_dim * ket_cap)));

    std::vector<double> host_b_sub;

    for (std::size_t p0 = 0; p0 < nmo_bra; p0 += bra_cap) {
        const std::size_t sub_nbra = std::min(bra_cap, nmo_bra - p0);
        const bool full_bra = (sub_nbra == nmo_bra);

        const std::vector<double> bra_shell_l1 =
            compute_shell_mo_col_l1_max(obs_basis, C_bra_or_d, nmo_bra, p0, p0 + sub_nbra);
        double max_bra_l1 = 0.0;
        for (const double v : bra_shell_l1) max_bra_l1 = std::max(max_bra_l1, v);
        if (!(max_bra_l1 > 0.0)) continue;

        slice_matrix_cols_to_device(
            C_bra_or_d, /*src_is_device=*/false, nbf, nmo_bra, p0, sub_nbra, ws_impl.d_D, stream);

        for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_cap) {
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

            const double* d_c_ket_ptr = nullptr;
            if (same_mo_slice) {
                d_c_ket_ptr = ws_impl.d_D.data();
            } else {
                slice_matrix_cols_to_device(
                    C_ket_or_d, /*src_is_device=*/false, nbf, nmo_ket, q0, sub_nket,
                    ws_impl.d_J, stream);
                d_c_ket_ptr = ws_impl.d_J.data();
            }

            const std::size_t sub_plane = sub_nbra * sub_nket;
            int cur_aux = aux_sh_begin;
            while (cur_aux < aux_sh_end) {
                int next_aux = cur_aux + 1;
                while (next_aux < aux_sh_end) {
                    const std::size_t cand_naux = aux_basis.shell_range_nbf(cur_aux, next_aux + 1);
                    if (cand_naux * sub_plane > kMaxDf3cBatchDeviceDoubles) break;
                    ++next_aux;
                }

                const std::size_t chunk_naux = aux_basis.shell_range_nbf(cur_aux, next_aux);
                const std::size_t chunk_bf_base = aux_sh2bf[static_cast<std::size_t>(cur_aux)];
                const std::size_t chunk_elems = chunk_naux * sub_plane;
                if (chunk_elems == 0) {
                    cur_aux = next_aux;
                    continue;
                }

                aux_cands.clear();
                aux_cands.reserve(static_cast<std::size_t>(next_aux - cur_aux));
                for (int p = cur_aux; p < next_aux; ++p) {
                    const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                    if (sp.nprim_pairs <= 0) continue;
                    const double an = use_sb ? sb->aux_schwarz_norm(p) : 1.0;
                    if (use_sb && !(an > 0.0)) continue;
                    aux_cands.push_back({p, sp.l, gpu_ncart(sp.l), an});
                }
                if (aux_cands.empty()) {
                    cur_aux = next_aux;
                    continue;
                }
                if (use_sb && aux_cands.size() > 1) {
                    std::stable_sort(
                        aux_cands.begin(), aux_cands.end(),
                        [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
                }
                const double max_aux_norm = aux_cands.front().norm;

                GpuScratchScope scratch(ws_impl.scratch_arena, stream);
                ws_impl.d_df_out.zero(chunk_elems, stream);
                int max_t2_ncart3 = 0;
                double* d_cart_scr = nullptr;
                double* d_xform_scr = nullptr;
                std::size_t allocated_stride_elems = 0;

                auto flush_batch = [&]() {
                    const std::size_t n_t1 = tier1_tasks.size();
                    const std::size_t n_t2 = tier2_tasks.size();
                    if (n_t1 + n_t2 == 0) return;

                    upload_buf.clear();
                    upload_buf.reserve(n_t1 + n_t2);
                    upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
                    upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
                    ws_impl.d_df_3c_contract_tasks.upload(
                        upload_buf.data(), upload_buf.size(), stream);

                    if (n_t1 > 0) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                        df_3c_mo_transform_tier1_kernel<<<
                            grid, kDf3cBatchThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data(),
                            static_cast<int>(n_t1),
                            chunk_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_D.data(), sub_nbra,
                            d_c_ket_ptr, sub_nket,
                            rsh, prescale, tables_view,
                            ws_impl.d_df_out.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    if (n_t2 > 0) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        std::size_t stride = 0;
                        if (max_t2_ncart3 > kDf3cHalfSmallCartCap) {
                            stride = static_cast<std::size_t>(max_t2_ncart3);
                            const std::size_t need = static_cast<std::size_t>(grid) * stride;
                            if (need > allocated_stride_elems) {
                                d_cart_scr = scratch.alloc<double>(need);
                                d_xform_scr = scratch.alloc<double>(need);
                                allocated_stride_elems = need;
                            }
                        }
                        df_3c_mo_transform_tier2_kernel<<<
                            grid, kDf3cBatchThreads, 0, stream>>>(
                            ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                            static_cast<int>(n_t2),
                            chunk_bf_base,
                            aux_cache.d_shells.data(),
                            aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(),
                            obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            ws_impl.d_D.data(), sub_nbra,
                            d_c_ket_ptr, sub_nket,
                            rsh, prescale, tables_view,
                            d_cart_scr, d_xform_scr, stride,
                            ws_impl.d_df_out.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                    tier1_tasks.clear();
                    tier2_tasks.clear();
                    max_t2_ncart3 = 0;
                };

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
                    if (use_sb) {
                        obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * f_mo;
                        if (max_aux_norm * obs_fac < eff_cutoff) continue;
                    }

                    const int li = obs_shells[ui].contr[0].l;
                    const int lj = obs_shells[uj].contr[0].l;
                    const int l_obs_sum = li + lj;
                    const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);

                    for (const auto& ac : aux_cands) {
                        if (use_sb && ac.norm * obs_fac < eff_cutoff) break;
                        const Df3cContractTask t{ac.p, pair_idx};
                        if (ac.l + l_obs_sum <= 4) {
                            tier1_tasks.push_back(t);
                        } else {
                            tier2_tasks.push_back(t);
                            max_t2_ncart3 = std::max(max_t2_ncart3, ac.np * n_obs2);
                        }
                        if (tier1_tasks.size() + tier2_tasks.size() >=
                            kMaxDf3cBatchTasksPerWave) {
                            flush_batch();
                        }
                    }
                }
                flush_batch();

                const std::size_t rel_p0 = chunk_bf_base - global_aux_bf0;
                if (full_bra && full_ket) {
                    ws_impl.d_df_out.download(
                        B_mo_out_or_d + rel_p0 * mo_pair_elems, chunk_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_b_sub.resize(chunk_elems);
                    ws_impl.d_df_out.download(host_b_sub.data(), chunk_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t pr = 0; pr < chunk_naux; ++pr) {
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

                cur_aux = next_aux;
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

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (!io_is_device && sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        rsh_is_definite_sign(rsh)) {
        auto_sb = build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);
    if (obs_cache.host_shell_pairs.empty()) return;

    const bool use_sb = !io_is_device && (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    const int nsh_aux = aux_basis.nshells();
    const auto& aux_sh2bf = aux_basis.shell2bf();

    std::size_t max_aux_shell_dim = 1u;
    for (int p = 0; p < nsh_aux; ++p) {
        max_aux_shell_dim = std::max(max_aux_shell_dim, aux_basis.shell_size(p));
    }

    const std::size_t set_batch_cap = io_is_device
        ? nsets
        : std::max<std::size_t>(
              1u, std::min(nsets, kMaxDf3cBatchDeviceDoubles / std::max<std::size_t>(1u, nbf2)));

    std::vector<std::size_t> grp_offs;
    std::vector<double> host_c_sub;
    std::vector<double> host_m_tile;
    struct AuxChunkRange {
        int sh_begin = 0;
        int sh_end = 0;
        std::size_t bf_begin = 0;
        std::size_t nbf_chunk = 0;
    };
    std::vector<AuxChunkRange> aux_chunks;

    for (std::size_t set_beg = 0; set_beg < nsets; set_beg += set_batch_cap) {
        const std::size_t sub_nsets = std::min(set_batch_cap, nsets - set_beg);
        grp_offs.assign(sub_nsets + 1u, 0u);
        for (std::size_t s = 0; s < sub_nsets; ++s) {
            grp_offs[s + 1u] = grp_offs[s] + nmo_per_set[set_beg + s];
        }
        const std::size_t grp_nmo = grp_offs[sub_nsets];
        if (grp_nmo == 0) continue;

        double* d_K_dst = nullptr;
        if (io_is_device) {
            d_K_dst = K_batch_or_d + set_beg * nbf2;
        } else {
            ws_impl.d_K.zero(sub_nsets * nbf2, stream);
            d_K_dst = ws_impl.d_K.data();
        }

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
            const std::size_t sub_nmo = std::min(mo_chunk_cap, grp_nmo - m0);
            const std::size_t m1 = m0 + sub_nmo;

            const double* d_C_sub_ptr = nullptr;
            std::vector<double> c_shell_l1;

            if (io_is_device) {
                if (sub_nsets == 1u && m0 == 0u && sub_nmo == nmo_per_set[set_beg]) {
                    d_C_sub_ptr = C_mo_sets_or_d[set_beg];
                } else {
                    ws_impl.d_D.zero(nbf * sub_nmo, stream);
                    for (std::size_t s = 0; s < sub_nsets; ++s) {
                        const std::size_t s_g0 = grp_offs[s];
                        const std::size_t s_g1 = grp_offs[s + 1u];
                        const std::size_t ov0 = std::max(m0, s_g0);
                        const std::size_t ov1 = std::min(m1, s_g1);
                        if (ov0 >= ov1) continue;
                        copy_strided_cols_device(
                            nbf,
                            C_mo_sets_or_d[set_beg + s], nmo_per_set[set_beg + s], ov0 - s_g0,
                            ws_impl.d_D.data(), sub_nmo, ov0 - m0,
                            ov1 - ov0,
                            stream);
                    }
                    d_C_sub_ptr = ws_impl.d_D.data();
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

                ws_impl.d_D.upload(host_c_sub.data(), host_c_sub.size(), stream);
                d_C_sub_ptr = ws_impl.d_D.data();
            }

            const std::size_t ld_row = nbf * sub_nmo;
            aux_chunks.clear();
            int cur_sh = 0;
            while (cur_sh < nsh_aux) {
                int next_sh = cur_sh + 1;
                while (next_sh < nsh_aux) {
                    const std::size_t cand_naux = aux_basis.shell_range_nbf(cur_sh, next_sh + 1);
                    if (cand_naux * ld_row > kMaxRiKHalfTransformDoubles) break;
                    ++next_sh;
                }
                const std::size_t cn = aux_basis.shell_range_nbf(cur_sh, next_sh);
                if (cn > 0) {
                    aux_chunks.push_back({
                        cur_sh,
                        next_sh,
                        aux_sh2bf[static_cast<std::size_t>(cur_sh)],
                        cn,
                    });
                }
                cur_sh = next_sh;
            }
            if (aux_chunks.empty()) continue;

            const bool single_aux_chunk = (aux_chunks.size() == 1u);
            const std::size_t p_tile_cap = std::max<std::size_t>(
                1u,
                std::min(kRiKMetricTileRows,
                         kMaxRiKHalfTransformDoubles / std::max<std::size_t>(1u, ld_row)));
            const double* c_l1_ptr = io_is_device ? nullptr : c_shell_l1.data();

            for (std::size_t ca = 0; ca < aux_chunks.size(); ++ca) {
                const auto& ch_a = aux_chunks[ca];
                ws_impl.d_df_out.ensure(ch_a.nbf_chunk * ld_row, stream);
                eval_df3c_half_transform_chunk_to_device(
                    aux_basis, obs_basis, ch_a.sh_begin, ch_a.sh_end,
                    sb, sb_scale, use_sb, eff_cutoff,
                    c_l1_ptr, rsh, prescale, sub_nmo,
                    ws_impl.d_df_out.data(), ws, d_C_sub_ptr);

                for (std::size_t cb = 0; cb < aux_chunks.size(); ++cb) {
                    const auto& ch_b = aux_chunks[cb];
                    const double* d_B_b_ptr = nullptr;
                    if (cb == ca) {
                        d_B_b_ptr = ws_impl.d_df_out.data();
                    } else {
                        ws_impl.d_J.ensure(ch_b.nbf_chunk * ld_row, stream);
                        eval_df3c_half_transform_chunk_to_device(
                            aux_basis, obs_basis, ch_b.sh_begin, ch_b.sh_end,
                            sb, sb_scale, use_sb, eff_cutoff,
                            c_l1_ptr, rsh, prescale, sub_nmo,
                            ws_impl.d_J.data(), ws, d_C_sub_ptr);
                        d_B_b_ptr = ws_impl.d_J.data();
                    }

                    GpuScratchScope tile_scratch(ws_impl.scratch_arena, stream);
                    double* d_W_tile_ptr = tile_scratch.alloc<double>(
                        std::min(p_tile_cap, ch_a.nbf_chunk) * ld_row);

                    for (std::size_t p0 = 0; p0 < ch_a.nbf_chunk; p0 += p_tile_cap) {
                        const std::size_t p_cnt = std::min(p_tile_cap, ch_a.nbf_chunk - p0);
                        const std::size_t global_P0 = ch_a.bf_begin + p0;

                        const double* d_M_tile_ptr = nullptr;
                        std::size_t m_lda = ch_b.nbf_chunk;
                        if (io_is_device) {
                            d_M_tile_ptr = metric_or_d_m + global_P0 * naux + ch_b.bf_begin;
                            m_lda = naux;
                        } else if (single_aux_chunk && ch_b.nbf_chunk == naux) {
                            ws_impl.d_aux_vec.upload(
                                metric_or_d_m + global_P0 * naux, p_cnt * naux, stream);
                            d_M_tile_ptr = ws_impl.d_aux_vec.data();
                            m_lda = naux;
                        } else {
                            host_m_tile.resize(p_cnt * ch_b.nbf_chunk);
                            for (std::size_t pr = 0; pr < p_cnt; ++pr) {
                                std::copy_n(
                                    metric_or_d_m + (global_P0 + pr) * naux + ch_b.bf_begin,
                                    ch_b.nbf_chunk,
                                    host_m_tile.data() + pr * ch_b.nbf_chunk);
                            }
                            ws_impl.d_aux_vec.upload(
                                host_m_tile.data(), host_m_tile.size(), stream);
                            d_M_tile_ptr = ws_impl.d_aux_vec.data();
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

                        const double* d_B_a_slice = ws_impl.d_df_out.data() + p0 * ld_row;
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
            ws_impl.d_K.download(K_batch_or_d + set_beg * nbf2, sub_nsets * nbf2, stream);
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

}  // namespace libaoint::gpu
