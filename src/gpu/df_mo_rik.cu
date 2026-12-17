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

#include "df_mo_rik_kernels.cuh"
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

inline constexpr int kRiKGemmThreads = 256;
inline constexpr std::size_t kMaxRiKHalfTransformDoubles = 16u << 20;  // 16M doubles (128 MB)
inline constexpr std::size_t kRiKMetricTileRows = 128u;

std::size_t checked_mul_df3c_morik(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

std::size_t checked_add_df3c_morik(std::size_t a, std::size_t b, const char* caller)
{
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string(caller) + ": size overflow");
    }
    return a + b;
}

bool df3c_morik_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_df3c_morik_host_finite(
    const double* ptr,
    std::size_t len,
    const char* name,
    const char* caller)
{
    if (len == 0) return;
    if (ptr == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null " + name + " buffer");
    }
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(
                std::string(caller) + ": " + name + " contains non-finite values");
        }
    }
}

bool rsh_is_definite_sign_df3c_morik(const GpuRshParams& rsh) noexcept
{
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

std::unique_ptr<SchwarzBounds> build_auto_3c_schwarz_bounds_morik(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    const GpuRshParams& rsh,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& bound_scale_out)
{
    bound_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        bound_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::coulomb, /*deriv_order=*/0,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        bound_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erf_coulomb, /*deriv_order=*/0,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, /*deriv_order=*/0,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        obs_basis, aux_basis, Operator::coulomb, /*deriv_order=*/0,
        default_parameters{}, cart_norm, shg_order);
}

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

        // 3-axis Cartesian-to-target transformation (`cart0` <-> `cart1`)
        const auto mode_p = static_cast<GpuAxisMode>(sp.axis_mode);
        const auto mode_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const auto mode_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const bool xf_lo =
            !(l_lo == 0 || mode_lo == GpuAxisMode::xl_cartesian ||
              (l_lo == 1 && mode_lo == GpuAxisMode::uniform_cartesian));
        const bool xf_hi =
            !(l_hi == 0 || mode_hi == GpuAxisMode::xl_cartesian ||
              (l_hi == 1 && mode_hi == GpuAxisMode::uniform_cartesian));
        const bool xf_p =
            !(lp == 0 || mode_p == GpuAxisMode::xl_cartesian ||
              (lp == 1 && mode_p == GpuAxisMode::uniform_cartesian));

        double* cur = cart0;
        double* nxt = cart1;
        int cur_lo = n_lo;
        int cur_hi = n_hi;
        bool scaled = false;

        if (xf_lo) {
            transform_df3c_half_axis_block_device(
                l_lo, mode_lo, np * n_hi, 1, prescale, *tables.fused_xform, cur, nxt);
            __syncthreads();
            cur_lo = s_lo.dim_out;
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        if (xf_hi) {
            transform_df3c_half_axis_block_device(
                l_hi, mode_hi, np, cur_lo, scaled ? 1.0 : prescale,
                *tables.fused_xform, cur, nxt);
            __syncthreads();
            cur_hi = s_hi.dim_out;
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        if (xf_p) {
            transform_df3c_half_axis_block_device(
                lp, mode_p, 1, cur_hi * cur_lo, scaled ? 1.0 : prescale,
                *tables.fused_xform, cur, nxt);
            __syncthreads();
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        if (!scaled && prescale != 1.0) {
            const int tot = sp.dim_out * cur_hi * cur_lo;
            for (int idx = tid; idx < tot; idx += kDf3cBatchThreads) {
                cur[idx] *= prescale;
            }
            __syncthreads();
        }

        const double* blk = cur;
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

// ---------------------------------------------------------------------------
// 2. Register-blocked FP64 GPU GEMM kernels for bounded-VRAM direct RI-K:
//    - `ri_k_metric_mm_kernel`: `W[M, N] = M_tile[M, K] * B_b[K, N]`
//      Static shared memory = `(64*17 + 16*65) * 8` = 17,024 B (`16.63 KB < 48 KB`).
//    - `ri_k_exchange_accum_kernel`: `K_s[mu, nu] += sum_{p, m} B_a[p, mu, m] * W[p, nu, m]`
//      Static shared memory = `2 * (16*65) * 8` = 16,640 B (`16.25 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kRiKGemmThreads) void ri_k_metric_mm_kernel(
    const double* __restrict__ A,
    const double* __restrict__ B,
    std::size_t M,
    std::size_t K,
    std::size_t N,
    double* __restrict__ C)
{
    __shared__ double s_A[64][17];
    __shared__ double s_B[16][65];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const std::size_t row0 = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t col0 = static_cast<std::size_t>(blockIdx.x) * 64u;

    double acc[4][4]{};

    for (std::size_t k0 = 0; k0 < K; k0 += 16u) {
        for (int i = tid; i < 64 * 16; i += kRiKGemmThreads) {
            const int r = i >> 4;
            const int c = i & 15;
            const std::size_t gr = row0 + static_cast<std::size_t>(r);
            const std::size_t gc = k0 + static_cast<std::size_t>(c);
            s_A[r][c] = (gr < M && gc < K) ? A[gr * K + gc] : 0.0;
        }
        for (int i = tid; i < 16 * 64; i += kRiKGemmThreads) {
            const int r = i >> 6;
            const int c = i & 63;
            const std::size_t gr = k0 + static_cast<std::size_t>(r);
            const std::size_t gc = col0 + static_cast<std::size_t>(c);
            s_B[r][c] = (gr < K && gc < N) ? B[gr * N + gc] : 0.0;
        }
        __syncthreads();

        for (int kk = 0; kk < 16; ++kk) {
            double a_reg[4];
            double b_reg[4];
            for (int ir = 0; ir < 4; ++ir) a_reg[ir] = s_A[ty * 4 + ir][kk];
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
                C[gr * N + gc] = acc[ir][ic];
            }
        }
    }
}

__global__ __launch_bounds__(kRiKGemmThreads) void ri_k_exchange_accum_kernel(
    const double* __restrict__ B_a_slice,
    const double* __restrict__ W_tile,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t col_beg,
    std::size_t col_width,
    double* __restrict__ K_s_inout)
{
    __shared__ double s_L[16][65];
    __shared__ double s_R[16][65];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const std::size_t mu0 = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t nu0 = static_cast<std::size_t>(blockIdx.x) * 64u;

    const std::size_t R = p_cnt * col_width;
    const std::size_t ld_row = nbf * sub_nmo;
    double acc[4][4]{};

    for (std::size_t r0 = 0; r0 < R; r0 += 16u) {
        for (int i = tid; i < 64 * 16; i += kRiKGemmThreads) {
            const int u_loc = i >> 4;
            const int rk = i & 15;
            const std::size_t r_idx = r0 + static_cast<std::size_t>(rk);
            double l_val = 0.0;
            double r_val = 0.0;
            if (r_idx < R) {
                const std::size_t p = r_idx / col_width;
                const std::size_t m = col_beg + (r_idx % col_width);
                const std::size_t mu = mu0 + static_cast<std::size_t>(u_loc);
                const std::size_t nu = nu0 + static_cast<std::size_t>(u_loc);
                if (mu < nbf) {
                    l_val = B_a_slice[p * ld_row + mu * sub_nmo + m];
                }
                if (nu < nbf) {
                    r_val = W_tile[p * ld_row + nu * sub_nmo + m];
                }
            }
            s_L[rk][u_loc] = l_val;
            s_R[rk][u_loc] = r_val;
        }
        __syncthreads();

        for (int rk = 0; rk < 16; ++rk) {
            double l_reg[4];
            double r_reg[4];
            for (int ir = 0; ir < 4; ++ir) l_reg[ir] = s_L[rk][ty * 4 + ir];
            for (int ic = 0; ic < 4; ++ic) r_reg[ic] = s_R[rk][tx * 4 + ic];
            for (int ir = 0; ir < 4; ++ir) {
                for (int ic = 0; ic < 4; ++ic) {
                    acc[ir][ic] = std::fma(l_reg[ir], r_reg[ic], acc[ir][ic]);
                }
            }
        }
        __syncthreads();
    }

    for (int ir = 0; ir < 4; ++ir) {
        const std::size_t mu = mu0 + static_cast<std::size_t>(ty * 4 + ir);
        if (mu >= nbf) continue;
        for (int ic = 0; ic < 4; ++ic) {
            const std::size_t nu = nu0 + static_cast<std::size_t>(tx * 4 + ic);
            if (nu < nbf) {
                K_s_inout[mu * nbf + nu] += acc[ir][ic];
            }
        }
    }
}

void launch_ri_k_metric_mm(
    const double* d_M_tile,
    const double* d_B_b,
    std::size_t p_cnt,
    std::size_t naux_b,
    std::size_t ld_row,
    double* d_W_tile,
    cudaStream_t stream)
{
    if (p_cnt == 0 || ld_row == 0) return;
    if (naux_b == 0) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_W_tile, 0, p_cnt * ld_row * sizeof(double), stream));
        return;
    }
    const dim3 grid(
        static_cast<unsigned int>((ld_row + 63u) / 64u),
        static_cast<unsigned int>((p_cnt + 63u) / 64u),
        1u);
    ri_k_metric_mm_kernel<<<grid, kRiKGemmThreads, 0, stream>>>(
        d_M_tile, d_B_b, p_cnt, naux_b, ld_row, d_W_tile);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_ri_k_exchange_accum(
    const double* d_B_a_slice,
    const double* d_W_tile,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t col_beg,
    std::size_t col_width,
    double* d_K_s,
    cudaStream_t stream)
{
    if (p_cnt == 0 || nbf == 0 || col_width == 0) return;
    const dim3 grid(
        static_cast<unsigned int>((nbf + 63u) / 64u),
        static_cast<unsigned int>((nbf + 63u) / 64u),
        1u);
    ri_k_exchange_accum_kernel<<<grid, kRiKGemmThreads, 0, stream>>>(
        d_B_a_slice, d_W_tile, p_cnt, nbf, sub_nmo, col_beg, col_width, d_K_s);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

}  // namespace detail

// ===========================================================================
// Public Phase 13 Host Contraction Drivers
// ===========================================================================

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
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_mo_transform_aux_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(kCaller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();

    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_bra_elems = detail::checked_mul_df3c_morik(nbf, nmo_bra, kCaller);
    const std::size_t c_ket_elems = detail::checked_mul_df3c_morik(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair_elems = detail::checked_mul_df3c_morik(nmo_bra, nmo_ket, kCaller);
    const std::size_t b_elems = detail::checked_mul_df3c_morik(naux_sub, mo_pair_elems, kCaller);

    detail::validate_df3c_morik_host_finite(C_bra_mo, c_bra_elems, "C_bra_mo", kCaller);
    if (C_ket_mo != C_bra_mo || c_ket_elems != c_bra_elems) {
        detail::validate_df3c_morik_host_finite(C_ket_mo, c_ket_elems, "C_ket_mo", kCaller);
    }
    if (b_elems > 0) {
        if (B_mo_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null B_mo_out buffer");
        }
        if (detail::df3c_morik_buffers_overlap(C_bra_mo, c_bra_elems, B_mo_out, b_elems) ||
            detail::df3c_morik_buffers_overlap(C_ket_mo, c_ket_elems, B_mo_out, b_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": MO input and B_mo_out buffers must not overlap");
        }
        std::fill_n(B_mo_out, b_elems, 0.0);
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy != FallbackPolicy::cpu_fallback) {
            throw unsupported_operation(
                std::string(kCaller) +
                ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
                "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
        }
        if (zero_op || b_elems == 0 || nbf == 0) return;

        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        const std::size_t aux_bf_base0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        std::vector<double> t1_buf;
        std::vector<double> t2_buf;

        for (int i = 0; i < nsh_obs; ++i) {
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                t1_buf.resize(sz_i * nmo_ket);
                if (i != j) t2_buf.resize(sz_j * nmo_ket);
                for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t rel_bf_p =
                        aux_sh2bf[static_cast<std::size_t>(p)] - aux_bf_base0;
                    for (std::size_t a = 0; a < sz_p; ++a) {
                        const std::size_t P_rel = rel_bf_p + a;
                        std::fill(t1_buf.begin(), t1_buf.end(), 0.0);
                        if (i != j) std::fill(t2_buf.begin(), t2_buf.end(), 0.0);
                        for (std::size_t b = 0; b < sz_i; ++b) {
                            const double* ck_hi = C_ket_mo + (bf_i + b) * nmo_ket;
                            double* t1_b = t1_buf.data() + b * nmo_ket;
                            for (std::size_t c = 0; c < sz_j; ++c) {
                                const double val = is_xs_xx
                                    ? tile[(a * sz_i + b) * sz_j + c]
                                    : tile[(b * sz_j + c) * sz_p + a];
                                const double* ck_lo = C_ket_mo + (bf_j + c) * nmo_ket;
                                for (std::size_t q = 0; q < nmo_ket; ++q) {
                                    t1_b[q] = std::fma(val, ck_lo[q], t1_b[q]);
                                }
                                if (i != j) {
                                    double* t2_c = t2_buf.data() + c * nmo_ket;
                                    for (std::size_t q = 0; q < nmo_ket; ++q) {
                                        t2_c[q] = std::fma(val, ck_hi[q], t2_c[q]);
                                    }
                                }
                            }
                        }
                        double* dst_P = B_mo_out + P_rel * mo_pair_elems;
                        for (std::size_t b = 0; b < sz_i; ++b) {
                            const double* cb_hi = C_bra_mo + (bf_i + b) * nmo_bra;
                            const double* t1_b = t1_buf.data() + b * nmo_ket;
                            for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                                const double cb = cb_hi[pm];
                                if (cb == 0.0) continue;
                                double* dst_row = dst_P + pm * nmo_ket;
                                for (std::size_t q = 0; q < nmo_ket; ++q) {
                                    dst_row[q] = std::fma(cb, t1_b[q], dst_row[q]);
                                }
                            }
                        }
                        if (i != j) {
                            for (std::size_t c = 0; c < sz_j; ++c) {
                                const double* cb_lo = C_bra_mo + (bf_j + c) * nmo_bra;
                                const double* t2_c = t2_buf.data() + c * nmo_ket;
                                for (std::size_t pm = 0; pm < nmo_bra; ++pm) {
                                    const double cb = cb_lo[pm];
                                    if (cb == 0.0) continue;
                                    double* dst_row = dst_P + pm * nmo_ket;
                                    for (std::size_t q = 0; q < nmo_ket; ++q) {
                                        dst_row[q] = std::fma(cb, t2_c[q], dst_row[q]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if (b_elems == 0 || nbf == 0 || zero_op) return;
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_df3c_morik(rsh)) {
        auto_sb = detail::build_auto_3c_schwarz_bounds_morik(
            obs_basis, aux_basis, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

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

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();
    const auto& obs_shells = obs_basis.shells();
    const int nsh_obs = obs_basis.nshells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const std::size_t global_aux_bf0 = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    std::size_t max_aux_shell_dim = 1u;
    for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
        max_aux_shell_dim = std::max(max_aux_shell_dim, aux_basis.shell_size(p));
    }

    const std::size_t ket_cap = std::max<std::size_t>(
        1u, std::min(nmo_ket, detail::kMaxDf3cBatchDeviceDoubles / max_aux_shell_dim));
    const std::size_t bra_cap = std::max<std::size_t>(
        1u, std::min(nmo_bra,
                     detail::kMaxDf3cBatchDeviceDoubles /
                         std::max<std::size_t>(1u, max_aux_shell_dim * ket_cap)));

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    struct AuxCand {
        int p = 0;
        int l = 0;
        int np = 1;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    std::vector<double> bra_shell_l1(static_cast<std::size_t>(nsh_obs), 0.0);
    std::vector<double> ket_shell_l1(static_cast<std::size_t>(nsh_obs), 0.0);
    std::vector<double> host_c_bra_sub;
    std::vector<double> host_c_ket_sub;
    std::vector<double> host_b_sub;
    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    for (std::size_t p0 = 0; p0 < nmo_bra; p0 += bra_cap) {
        const std::size_t sub_nbra = std::min(bra_cap, nmo_bra - p0);
        const bool full_bra = (sub_nbra == nmo_bra);

        double max_bra_l1 = 0.0;
        for (int s = 0; s < nsh_obs; ++s) {
            const std::size_t sz_s = obs_basis.shell_size(s);
            const std::size_t bf_s = obs_sh2bf[static_cast<std::size_t>(s)];
            double s_max = 0.0;
            for (std::size_t m = 0; m < sub_nbra; ++m) {
                double col_l1 = 0.0;
                for (std::size_t a = 0; a < sz_s; ++a) {
                    col_l1 += std::abs(C_bra_mo[(bf_s + a) * nmo_bra + (p0 + m)]);
                }
                s_max = std::max(s_max, col_l1);
            }
            bra_shell_l1[static_cast<std::size_t>(s)] = s_max;
            max_bra_l1 = std::max(max_bra_l1, s_max);
        }
        if (!(max_bra_l1 > 0.0)) continue;

        if (full_bra) {
            ws_impl.d_D.upload(C_bra_mo, nbf * nmo_bra, stream);
        } else {
            host_c_bra_sub.resize(nbf * sub_nbra);
            for (std::size_t mu = 0; mu < nbf; ++mu) {
                std::copy_n(C_bra_mo + mu * nmo_bra + p0, sub_nbra,
                            host_c_bra_sub.data() + mu * sub_nbra);
            }
            ws_impl.d_D.upload(host_c_bra_sub.data(), host_c_bra_sub.size(), stream);
        }

        for (std::size_t q0 = 0; q0 < nmo_ket; q0 += ket_cap) {
            const std::size_t sub_nket = std::min(ket_cap, nmo_ket - q0);
            const bool full_ket = (sub_nket == nmo_ket);
            const bool same_mo_slice =
                (C_bra_mo == C_ket_mo && nmo_bra == nmo_ket && p0 == q0 && sub_nbra == sub_nket);

            double max_ket_l1 = 0.0;
            if (same_mo_slice) {
                ket_shell_l1 = bra_shell_l1;
                max_ket_l1 = max_bra_l1;
            } else {
                for (int s = 0; s < nsh_obs; ++s) {
                    const std::size_t sz_s = obs_basis.shell_size(s);
                    const std::size_t bf_s = obs_sh2bf[static_cast<std::size_t>(s)];
                    double s_max = 0.0;
                    for (std::size_t m = 0; m < sub_nket; ++m) {
                        double col_l1 = 0.0;
                        for (std::size_t a = 0; a < sz_s; ++a) {
                            col_l1 += std::abs(C_ket_mo[(bf_s + a) * nmo_ket + (q0 + m)]);
                        }
                        s_max = std::max(s_max, col_l1);
                    }
                    ket_shell_l1[static_cast<std::size_t>(s)] = s_max;
                    max_ket_l1 = std::max(max_ket_l1, s_max);
                }
            }
            if (!(max_ket_l1 > 0.0)) continue;

            const double* d_c_ket_ptr = nullptr;
            if (same_mo_slice) {
                d_c_ket_ptr = ws_impl.d_D.data();
            } else if (full_ket) {
                ws_impl.d_J.upload(C_ket_mo, nbf * nmo_ket, stream);
                d_c_ket_ptr = ws_impl.d_J.data();
            } else {
                host_c_ket_sub.resize(nbf * sub_nket);
                for (std::size_t nu = 0; nu < nbf; ++nu) {
                    std::copy_n(C_ket_mo + nu * nmo_ket + q0, sub_nket,
                                host_c_ket_sub.data() + nu * sub_nket);
                }
                ws_impl.d_J.upload(host_c_ket_sub.data(), host_c_ket_sub.size(), stream);
                d_c_ket_ptr = ws_impl.d_J.data();
            }

            const std::size_t sub_plane = sub_nbra * sub_nket;
            int cur_aux = aux_sh_begin;
            while (cur_aux < aux_sh_end) {
                int next_aux = cur_aux + 1;
                while (next_aux < aux_sh_end) {
                    const std::size_t cand_naux = aux_basis.shell_range_nbf(cur_aux, next_aux + 1);
                    if (cand_naux * sub_plane > detail::kMaxDf3cBatchDeviceDoubles) break;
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
                    aux_cands.push_back({p, sp.l, detail::gpu_ncart(sp.l), an});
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

                ws_impl.d_df_out.zero(chunk_elems, stream);
                int max_t2_ncart3 = 0;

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
                            (n_t1 + detail::kDf3cBatchThreads - 1u) / detail::kDf3cBatchThreads);
                        detail::df_3c_mo_transform_tier1_kernel<<<
                            grid, detail::kDf3cBatchThreads, 0, stream>>>(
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
                        double* cart_scr = nullptr;
                        double* xform_scr = nullptr;
                        if (max_t2_ncart3 > detail::kDf3cHalfSmallCartCap) {
                            stride = static_cast<std::size_t>(max_t2_ncart3);
                            ws_impl.d_block_cart_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride);
                            ws_impl.d_block_xform_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride);
                            cart_scr = ws_impl.d_block_cart_scratch.data();
                            xform_scr = ws_impl.d_block_xform_scratch.data();
                        }
                        detail::df_3c_mo_transform_tier2_kernel<<<
                            grid, detail::kDf3cBatchThreads, 0, stream>>>(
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
                            cart_scr, xform_scr, stride,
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
                    const int n_obs2 = detail::gpu_ncart(li) * detail::gpu_ncart(lj);

                    for (const auto& ac : aux_cands) {
                        if (use_sb && ac.norm * obs_fac < eff_cutoff) break;
                        const detail::Df3cContractTask t{ac.p, pair_idx};
                        if (ac.l + l_obs_sum <= 4) {
                            tier1_tasks.push_back(t);
                        } else {
                            tier2_tasks.push_back(t);
                            max_t2_ncart3 = std::max(max_t2_ncart3, ac.np * n_obs2);
                        }
                        if (tier1_tasks.size() + tier2_tasks.size() >=
                            detail::kMaxDf3cBatchTasksPerWave) {
                            flush_batch();
                        }
                    }
                }
                flush_batch();

                const std::size_t rel_p0 = chunk_bf_base - global_aux_bf0;
                if (full_bra && full_ket) {
                    ws_impl.d_df_out.download(
                        B_mo_out + rel_p0 * mo_pair_elems, chunk_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_b_sub.resize(chunk_elems);
                    ws_impl.d_df_out.download(host_b_sub.data(), chunk_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t pr = 0; pr < chunk_naux; ++pr) {
                        double* dst_P = B_mo_out + (rel_p0 + pr) * mo_pair_elems;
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
    contract_3c_ri_exchange_batch(
        ev, metric_inv_aux, 1u, c_sets, nmos, K_out, ws, cutoff);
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
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_ri_exchange_batch";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(kCaller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_df3c_morik(nbf, nbf, kCaller);
    const std::size_t k_batch_elems = detail::checked_mul_df3c_morik(nsets, nbf2, kCaller);
    const std::size_t naux2 = detail::checked_mul_df3c_morik(naux, naux, kCaller);

    if (nsets > 0) {
        if (C_mo_sets == nullptr || nmo_per_set == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null C_mo_sets or nmo_per_set");
        }
    }
    if (k_batch_elems > 0 && K_batch_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_batch_out buffer");
    }

    std::size_t nmo_total = 0u;
    for (std::size_t s = 0; s < nsets; ++s) {
        const std::size_t ns = nmo_per_set[s];
        nmo_total = detail::checked_add_df3c_morik(nmo_total, ns, kCaller);
        const std::size_t cs_elems = detail::checked_mul_df3c_morik(nbf, ns, kCaller);
        detail::validate_df3c_morik_host_finite(C_mo_sets[s], cs_elems, "C_mo_sets[s]", kCaller);
        if (k_batch_elems > 0 &&
            detail::df3c_morik_buffers_overlap(C_mo_sets[s], cs_elems, K_batch_out, k_batch_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": C_mo_sets[s] and K_batch_out must not overlap");
        }
    }
    if (nmo_total > 0 && nbf > 0 && naux > 0) {
        detail::validate_df3c_morik_host_finite(
            metric_inv_aux, naux2, "metric_inv_aux", kCaller);
        if (detail::df3c_morik_buffers_overlap(
                metric_inv_aux, naux2, K_batch_out, k_batch_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": metric_inv_aux and K_batch_out must not overlap");
        }
    } else if (metric_inv_aux != nullptr && naux2 > 0) {
        detail::validate_df3c_morik_host_finite(
            metric_inv_aux, naux2, "metric_inv_aux", kCaller);
    }

    if (k_batch_elems > 0) {
        std::fill_n(K_batch_out, k_batch_elems, 0.0);
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy != FallbackPolicy::cpu_fallback) {
            throw unsupported_operation(
                std::string(kCaller) +
                ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
                "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
        }
        if (zero_op || k_batch_elems == 0 || naux == 0 || nmo_total == 0) return;

        // CPU fallback: build half-transformed `B_concat [naux, nbf, nmo_total]` via CPU fallback
        // and contract `K_s = sum_{P,Q,m in s} B[P,mu,m] * M[P,Q] * B[Q,nu,m]`.
        std::vector<std::size_t> set_offs(nsets, 0u);
        std::size_t cur_off = 0u;
        for (std::size_t s = 0; s < nsets; ++s) {
            set_offs[s] = cur_off;
            cur_off += nmo_per_set[s];
        }
        std::vector<double> C_concat(nbf * nmo_total, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t s = 0; s < nsets; ++s) {
                const std::size_t ns = nmo_per_set[s];
                if (ns == 0) continue;
                std::copy_n(C_mo_sets[s] + mu * ns, ns,
                            C_concat.data() + mu * nmo_total + set_offs[s]);
            }
        }
        std::vector<double> B_all(naux * nbf * nmo_total, 0.0);
        contract_3c_half_transform(ev, C_concat.data(), nmo_total, B_all.data(), ws, cutoff);

        std::vector<double> W_tile(nbf * nmo_total, 0.0);
        for (std::size_t p = 0; p < naux; ++p) {
            detail::ri_k_metric_mm_serial_device(
                metric_inv_aux + p * naux, B_all.data(), 1u, naux, nbf * nmo_total, W_tile.data());
            const double* bp = B_all.data() + p * nbf * nmo_total;
            for (std::size_t s = 0; s < nsets; ++s) {
                const std::size_t ns = nmo_per_set[s];
                if (ns == 0) continue;
                detail::ri_k_exchange_accum_serial_device(
                    bp, W_tile.data(), 1u, nbf, nmo_total, set_offs[s], ns,
                    K_batch_out + s * nbf2);
            }
        }
        return;
    }

    if (k_batch_elems == 0 || naux == 0 || nmo_total == 0 || zero_op) return;
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_df3c_morik(rsh)) {
        auto_sb = detail::build_auto_3c_schwarz_bounds_morik(
            obs_basis, aux_basis, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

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

    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
    const int nsh_aux = aux_basis.nshells();
    const int nsh_obs = obs_basis.nshells();
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();

    std::size_t max_aux_shell_dim = 1u;
    for (int p = 0; p < nsh_aux; ++p) {
        max_aux_shell_dim = std::max(max_aux_shell_dim, aux_basis.shell_size(p));
    }

    // Outer-batch `nsets` if `nsets * nbf^2` exceeds 256 MB so `ws_impl.d_K` stays bounded.
    const std::size_t set_batch_cap = std::max<std::size_t>(
        1u, std::min(nsets, detail::kMaxDf3cBatchDeviceDoubles / std::max<std::size_t>(1u, nbf2)));

    std::vector<std::size_t> grp_offs;
    std::vector<double> c_shell_l1(static_cast<std::size_t>(nsh_obs), 0.0);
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

        ws_impl.d_K.zero(sub_nsets * nbf2, stream);

        const std::size_t full_aux_plane = naux * nbf;
        std::size_t mo_chunk_cap = grp_nmo;
        if (full_aux_plane > 0 && full_aux_plane <= detail::kMaxRiKHalfTransformDoubles) {
            mo_chunk_cap = std::max<std::size_t>(
                1u, std::min(grp_nmo, detail::kMaxRiKHalfTransformDoubles / full_aux_plane));
        } else {
            const std::size_t min_plane = std::max<std::size_t>(1u, max_aux_shell_dim * nbf);
            mo_chunk_cap = std::max<std::size_t>(
                1u, std::min(grp_nmo, detail::kMaxRiKHalfTransformDoubles / min_plane));
        }

        for (std::size_t m0 = 0; m0 < grp_nmo; m0 += mo_chunk_cap) {
            const std::size_t sub_nmo = std::min(mo_chunk_cap, grp_nmo - m0);
            const std::size_t m1 = m0 + sub_nmo;

            // Pack horizontal concatenation of overlapping MO sets into `host_c_sub [nbf, sub_nmo]`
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
                const double* C_s = C_mo_sets[set_beg + s];
                for (std::size_t mu = 0; mu < nbf; ++mu) {
                    std::copy_n(C_s + mu * ns + src_col0, w,
                                host_c_sub.data() + mu * sub_nmo + dst_col0);
                }
            }

            double max_c_l1 = 0.0;
            for (int s = 0; s < nsh_obs; ++s) {
                const std::size_t sz_s = obs_basis.shell_size(s);
                const std::size_t bf_s = obs_sh2bf[static_cast<std::size_t>(s)];
                double s_max = 0.0;
                for (std::size_t m = 0; m < sub_nmo; ++m) {
                    double col_l1 = 0.0;
                    for (std::size_t a = 0; a < sz_s; ++a) {
                        col_l1 += std::abs(host_c_sub[(bf_s + a) * sub_nmo + m]);
                    }
                    s_max = std::max(s_max, col_l1);
                }
                c_shell_l1[static_cast<std::size_t>(s)] = s_max;
                max_c_l1 = std::max(max_c_l1, s_max);
            }
            if (!(max_c_l1 > 0.0)) continue;

            ws_impl.d_D.upload(host_c_sub.data(), host_c_sub.size(), stream);

            // Partition auxiliary shells into bounded chunks (`chunk_naux * nbf * sub_nmo <= 128 MB`)
            const std::size_t ld_row = nbf * sub_nmo;
            aux_chunks.clear();
            int cur_sh = 0;
            while (cur_sh < nsh_aux) {
                int next_sh = cur_sh + 1;
                while (next_sh < nsh_aux) {
                    const std::size_t cand_naux = aux_basis.shell_range_nbf(cur_sh, next_sh + 1);
                    if (cand_naux * ld_row > detail::kMaxRiKHalfTransformDoubles) break;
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
                std::min(detail::kRiKMetricTileRows,
                         detail::kMaxRiKHalfTransformDoubles / std::max<std::size_t>(1u, ld_row)));

            for (std::size_t ca = 0; ca < aux_chunks.size(); ++ca) {
                const auto& ch_a = aux_chunks[ca];
                ws_impl.d_df_out.ensure(ch_a.nbf_chunk * ld_row);
                detail::eval_df3c_half_transform_chunk_to_device(
                    aux_basis, obs_basis, ch_a.sh_begin, ch_a.sh_end,
                    sb, sb_scale, use_sb, eff_cutoff,
                    c_shell_l1.data(), rsh, prescale, sub_nmo,
                    ws_impl.d_df_out.data(), ws);

                for (std::size_t cb = 0; cb < aux_chunks.size(); ++cb) {
                    const auto& ch_b = aux_chunks[cb];
                    const double* d_B_b_ptr = nullptr;
                    if (cb == ca) {
                        d_B_b_ptr = ws_impl.d_df_out.data();
                    } else {
                        ws_impl.d_J.ensure(ch_b.nbf_chunk * ld_row);
                        detail::eval_df3c_half_transform_chunk_to_device(
                            aux_basis, obs_basis, ch_b.sh_begin, ch_b.sh_end,
                            sb, sb_scale, use_sb, eff_cutoff,
                            c_shell_l1.data(), rsh, prescale, sub_nmo,
                            ws_impl.d_J.data(), ws);
                        d_B_b_ptr = ws_impl.d_J.data();
                    }

                    // Note: Tier-2 evaluation is complete on `stream`, so when `!single_aux_chunk`
                    // and `cb != ca`, `d_block_cart_scratch` is free for `d_W_tile`; when `cb == ca`
                    // (including the 99.9% `single_aux_chunk` fast path), `d_J` holds `d_W_tile`.
                    for (std::size_t p0 = 0; p0 < ch_a.nbf_chunk; p0 += p_tile_cap) {
                        const std::size_t p_cnt = std::min(p_tile_cap, ch_a.nbf_chunk - p0);
                        const std::size_t global_P0 = ch_a.bf_begin + p0;

                        if (single_aux_chunk && ch_b.nbf_chunk == naux) {
                            ws_impl.d_aux_vec.upload(
                                metric_inv_aux + global_P0 * naux, p_cnt * naux, stream);
                        } else {
                            host_m_tile.resize(p_cnt * ch_b.nbf_chunk);
                            for (std::size_t pr = 0; pr < p_cnt; ++pr) {
                                std::copy_n(
                                    metric_inv_aux + (global_P0 + pr) * naux + ch_b.bf_begin,
                                    ch_b.nbf_chunk,
                                    host_m_tile.data() + pr * ch_b.nbf_chunk);
                            }
                            ws_impl.d_aux_vec.upload(
                                host_m_tile.data(), host_m_tile.size(), stream);
                        }

                        double* d_W_tile_ptr = nullptr;
                        if (cb == ca) {
                            ws_impl.d_J.ensure(p_cnt * ld_row);
                            d_W_tile_ptr = ws_impl.d_J.data();
                        } else {
                            ws_impl.d_block_cart_scratch.ensure(p_cnt * ld_row);
                            d_W_tile_ptr = ws_impl.d_block_cart_scratch.data();
                        }

                        detail::launch_ri_k_metric_mm(
                            ws_impl.d_aux_vec.data(),
                            d_B_b_ptr,
                            p_cnt,
                            ch_b.nbf_chunk,
                            ld_row,
                            d_W_tile_ptr,
                            stream);

                        const double* d_B_a_slice = ws_impl.d_df_out.data() + p0 * ld_row;
                        for (std::size_t s = 0; s < sub_nsets; ++s) {
                            const std::size_t s_g0 = grp_offs[s];
                            const std::size_t s_g1 = grp_offs[s + 1u];
                            const std::size_t ov0 = std::max(m0, s_g0);
                            const std::size_t ov1 = std::min(m1, s_g1);
                            if (ov0 >= ov1) continue;
                            detail::launch_ri_k_exchange_accum(
                                d_B_a_slice,
                                d_W_tile_ptr,
                                p_cnt,
                                nbf,
                                sub_nmo,
                                ov0 - m0,
                                ov1 - ov0,
                                ws_impl.d_K.data() + s * nbf2,
                                stream);
                        }
                    }
                }
            }
        }

        ws_impl.d_K.download(K_batch_out + set_beg * nbf2, sub_nsets * nbf2, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
