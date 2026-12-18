// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for Phase 17 bounded-VRAM RI-K response
// exchange (`d0`), 3-centre DF 1st nuclear derivative MO half-transformation
// (`d1`), and direct bounded-VRAM RI-K 1st nuclear derivative skeleton exchange
// AO matrices (`d1`):
//   - `gpu::contract_3c_ri_exchange_asymmetric`
//   - `gpu::contract_3c_ri_exchange_asymmetric_batch`
//   - `gpu::contract_3c_half_transform_deriv1`
//   - `gpu::contract_3c_half_transform_deriv1_coord_range`
//   - `gpu::contract_3c_ri_exchange_deriv1`
//   - `gpu::contract_3c_ri_exchange_deriv1_coord_range`

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "ao_transform.cuh"
#include "df_rik_deriv1_kernels.cuh"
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

inline constexpr std::size_t kMaxRikDerivTasksPerWave = 1u << 20;     // 1M tasks
inline constexpr std::size_t kMaxRikAsymBtildeDoubles = 8u << 20;     // 8M doubles (64 MB)
inline constexpr std::size_t kMaxRikAsymRightDoubles = 16u << 20;     // 16M doubles (128 MB)
inline constexpr std::size_t kMaxRikOutDoubles = 32u << 20;           // 32M doubles (256 MB)
inline constexpr std::size_t kMaxRikD1WindowDoubles = 16u << 20;      // 16M doubles (128 MB)
inline constexpr std::size_t kMaxRik2cBlockDoubles = 8u << 20;        // 8M doubles (64 MB)
inline constexpr std::size_t kMaxRikScratchBytes = 128u << 20;        // 128 MB cap
inline constexpr std::size_t kRikMetricTileRows = 128u;

// ---------------------------------------------------------------------------
// 1. 3c `d1` MO Half-Transformation Tier-1 (0 B) & Tier-2 (29.72 KB < 48 KB)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfRikDeriv1Threads) void df_3c_half_transform_deriv1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_B_half_deriv_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `lp + l_hi + l_lo <= 2` -> `ncart3 <= 9`, `VrrCap = 64`
    double cart6[6 * 9];
    double work0[27];
    double work1[27];
    contract_3c_half_transform_deriv1_serial_device<64>(
        tasks[tid], sub_c0, sub_c1,
        aux_bf_base, sub_naux,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_C_mo, nbf, sub_nmo,
        rsh, prescale, tables,
        cart6, work0, work1,
        d_B_half_deriv_out);
}

__global__ __launch_bounds__(kDfRikDeriv1Threads) void df_3c_half_transform_deriv1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_cart6_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_B_half_deriv_out)
{
    // Static shared memory:
    // `(3*392 + 6*324 + 2*324 + 36) * 8 + 4` = 30,436 B (`29.72 KB < 48 KB` Pascal sm_61).
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_cart6[6 * kDf3cHalfD1SmallCartCap];
    __shared__ double s_work0[kDf3cHalfD1SmallCartCap];
    __shared__ double s_work1[kDf3cHalfD1SmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t aux_plane_elems = nbf * sub_nmo;
    const std::size_t coord_plane_elems = sub_naux * aux_plane_elems;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

        int uniq_atoms[3]{-1, -1, -1};
        const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
        if (n_uniq <= 0) continue;

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const bool use_small = (ncart3 <= kDf3cHalfD1SmallCartCap);
        double* cart6 = use_small
            ? s_cart6
            : (d_cart6_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* work0 = use_small
            ? s_work0
            : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * 2u * cart_stride);
        double* work1 = use_small
            ? s_work1
            : (work0 + cart_stride);

        for (int idx = tid; idx < 6 * ncart3; idx += kDfRikDeriv1Threads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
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
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext,
                            (ax == 1) ? s_pw[r] : 1.0,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, s_vrr + ax * 392);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < ncart3; idx += kDfRikDeriv1Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, rem / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, rem % n_lo);
                        double d6[6];
                        eval_df3c_d1_6_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d6);
                        for (int s = 0; s < 6; ++s) {
                            cart6[s * ncart3 + idx] += d6[s];
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const auto mode_p = static_cast<GpuAxisMode>(sp.axis_mode);
        const auto mode_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const auto mode_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        double* s_cm_lo = s_vrr;
        double* s_cm_hi = s_vrr + 21 * kDf3cHalfD1Tier2TileQ;

        for (int ua = 0; ua < n_uniq; ++ua) {
            const int A = uniq_atoms[ua];
            const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            if (sig0 == 0 && sig1 == 0) continue;

            for (int ax = 0; ax < 3; ++ax) {
                const auto x = static_cast<std::size_t>(3 * A + ax);
                if (x < sub_c0 || x >= sub_c1) continue;

                const double* src0 = cart6 + (0 + ax) * ncart3;
                const double* src1 = cart6 + (3 + ax) * ncart3;
                for (int idx = tid; idx < ncart3; idx += kDfRikDeriv1Threads) {
                    work0[idx] =
                        static_cast<double>(sig0) * src0[idx] +
                        static_cast<double>(sig1) * src1[idx];
                }
                __syncthreads();

                const double* blk = block_transform_3axis_scaled_device(
                    lp, l_hi, l_lo, mode_p, mode_hi, mode_lo,
                    prescale, *tables.fused_xform, work0, work1);
                double* coord_dst = d_B_half_deriv_out + (x - sub_c0) * coord_plane_elems;

                for (std::size_t q0 = 0;
                     q0 < sub_nmo;
                     q0 += static_cast<std::size_t>(kDf3cHalfD1Tier2TileQ)) {
                    const std::size_t rem_q = sub_nmo - q0;
                    const int q_cnt = static_cast<int>(
                        rem_q < static_cast<std::size_t>(kDf3cHalfD1Tier2TileQ)
                            ? rem_q
                            : static_cast<std::size_t>(kDf3cHalfD1Tier2TileQ));

                    const int n_lo_q = dim_lo * q_cnt;
                    for (int idx = tid; idx < n_lo_q; idx += kDfRikDeriv1Threads) {
                        const int c = idx / q_cnt;
                        const int qt = idx % q_cnt;
                        s_cm_lo[idx] =
                            d_C_mo[(bf_lo + static_cast<std::size_t>(c)) * sub_nmo +
                                   (q0 + static_cast<std::size_t>(qt))];
                    }
                    if (!same_obs) {
                        const int n_hi_q = dim_hi * q_cnt;
                        for (int idx = tid; idx < n_hi_q; idx += kDfRikDeriv1Threads) {
                            const int b = idx / q_cnt;
                            const int qt = idx % q_cnt;
                            s_cm_hi[idx] =
                                d_C_mo[(bf_hi + static_cast<std::size_t>(b)) * sub_nmo +
                                       (q0 + static_cast<std::size_t>(qt))];
                        }
                    }
                    __syncthreads();

                    const int hi_q = dim_hi * q_cnt;
                    const int tot_hi = dim_p * hi_q;
                    for (int idx = tid; idx < tot_hi; idx += kDfRikDeriv1Threads) {
                        const int a = idx / hi_q;
                        const int rem = idx % hi_q;
                        const int b = rem / q_cnt;
                        const int qt = rem % q_cnt;
                        const double* row_ab = blk + (a * dim_hi + b) * dim_lo;
                        double sum = 0.0;
                        for (int c = 0; c < dim_lo; ++c) {
                            sum = std::fma(row_ab[c], s_cm_lo[c * q_cnt + qt], sum);
                        }
                        const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                        const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
                        gpu_atomic_add_f64(
                            coord_dst + P_rel * aux_plane_elems + mu * sub_nmo +
                                (q0 + static_cast<std::size_t>(qt)),
                            sum);
                    }

                    if (!same_obs) {
                        const int lo_q = dim_lo * q_cnt;
                        const int tot_lo = dim_p * lo_q;
                        for (int idx = tid; idx < tot_lo; idx += kDfRikDeriv1Threads) {
                            const int a = idx / lo_q;
                            const int rem = idx % lo_q;
                            const int c = rem / q_cnt;
                            const int qt = rem % q_cnt;
                            const double* blk_a = blk + a * dim_hi * dim_lo;
                            double sum = 0.0;
                            for (int b = 0; b < dim_hi; ++b) {
                                sum = std::fma(
                                    blk_a[b * dim_lo + c], s_cm_hi[b * q_cnt + qt], sum);
                            }
                            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                            const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                            gpu_atomic_add_f64(
                                coord_dst + P_rel * aux_plane_elems + nu * sub_nmo +
                                    (q0 + static_cast<std::size_t>(qt)),
                                sum);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// Evaluates `[sub_c0, sub_c1) x [aux_sh_begin, aux_sh_end)` of 3c `d1` MO
// half-transform `B^(x) [sub_nc, sub_naux, nbf, sub_nmo]` directly into
// `d_B_d1_out` on the GPU using `C_sub [nbf, sub_nmo]` pre-uploaded to
// `ws_impl.d_D`. Does not touch `d_block_vrr_scratch`, `d_grid_pool`, `d_K`,
// or `d_J`.
void eval_df3c_half_transform_deriv1_chunk_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb_d1,
    double sb_scale,
    bool use_sb_d1,
    double eff_cutoff,
    const double* c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t sub_nmo,
    double* d_B_d1_out,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;

    const std::size_t sub_nc = sub_c1 - sub_c0;
    const std::size_t sub_naux = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t total_elems = sub_nc * sub_naux * nbf * sub_nmo;
    if (total_elems == 0) return;

    LIBAOINT_CUDA_CHECK(
        cudaMemsetAsync(d_B_d1_out, 0, total_elems * sizeof(double), stream));
    if (obs_cache.host_shell_pairs.empty() || aux_sh_begin >= aux_sh_end) return;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_host_shells = obs_basis.shells();
    const std::size_t aux_bf_base = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const double abs_ps = std::abs(prescale);
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<Df3cContractTask> tier1_tasks;
    std::vector<Df3cContractTask> tier2_tasks;
    std::vector<Df3cContractTask> upload_buf;
    int max_t2_ncart3 = 0;

    auto flush_batch = [&]() {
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
                (n_t1 + static_cast<std::size_t>(kDfRikDeriv1Threads) - 1u) /
                static_cast<std::size_t>(kDfRikDeriv1Threads));
            df_3c_half_transform_deriv1_tier1_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data(),
                static_cast<int>(n_t1),
                sub_c0, sub_c1, aux_bf_base, sub_naux,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(), nbf, sub_nmo,
                rsh, prescale, tables_view,
                d_B_d1_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            unsigned int grid = std::min(static_cast<unsigned int>(n_t2), max_sm_blocks);
            double* cart6_scr = nullptr;
            double* xform_scr = nullptr;
            std::size_t stride = 0u;
            if (max_t2_ncart3 > kDf3cHalfD1SmallCartCap) {
                stride = static_cast<std::size_t>(max_t2_ncart3);
                const std::size_t bytes_per_blk = 8u * stride * sizeof(double);
                const std::size_t cap_blks =
                    std::max<std::size_t>(1u, kMaxRikScratchBytes / bytes_per_blk);
                grid = static_cast<unsigned int>(
                    std::min<std::size_t>(grid, cap_blks));
                ws_impl.d_block_cart_scratch.ensure(
                    static_cast<std::size_t>(grid) * 6u * stride);
                ws_impl.d_block_xform_scratch.ensure(
                    static_cast<std::size_t>(grid) * 2u * stride);
                cart6_scr = ws_impl.d_block_cart_scratch.data();
                xform_scr = ws_impl.d_block_xform_scratch.data();
            }
            df_3c_half_transform_deriv1_tier2_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                sub_c0, sub_c1, aux_bf_base, sub_naux,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(), nbf, sub_nmo,
                rsh, prescale, tables_view,
                cart6_scr, xform_scr, stride,
                d_B_d1_out);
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
        const double c_pair_fac = std::max(c_shell_l1[ui], c_shell_l1[uj]);
        if (!(c_pair_fac > 0.0)) continue;

        const int atom_hi = obs_basis.shell_atom(kp.i);
        const int atom_lo = obs_basis.shell_atom(kp.j);
        const int li = obs_host_shells[ui].contr[0].l;
        const int lj = obs_host_shells[uj].contr[0].l;
        const int l_obs_sum = li + lj;
        const int n_obs2 = gpu_ncart(li) * gpu_ncart(lj);

        for (int p = aux_sh_begin; p < aux_sh_end; ++p) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.nprim_pairs <= 0) continue;
            if (sp.atom == atom_hi && atom_hi == atom_lo) continue;

            const int atoms_c[3] = {sp.atom, atom_hi, atom_lo};
            int uniq[3]{-1, -1, -1};
            if (collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq) <= 0) {
                continue;
            }
            if (use_sb_d1) {
                const double bnd = sb_d1->max_triplet_bound_d1(p, kp.i, kp.j);
                if (bnd * sb_scale * abs_ps * c_pair_fac < eff_cutoff) continue;
            }

            const Df3cContractTask t{p, pair_idx};
            if (sp.l + l_obs_sum <= 2) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
                max_t2_ncart3 = std::max(max_t2_ncart3, gpu_ncart(sp.l) * n_obs2);
            }
            if (tier1_tasks.size() + tier2_tasks.size() >= kMaxRikDerivTasksPerWave) {
                flush_batch();
            }
        }
    }
    flush_batch();
}

// ---------------------------------------------------------------------------
// 5. 2c `d1` Slot-0 Block Kernels (`l_aux <= 6`):
//    - Tier-1 (`lp + lq <= 3`): 0 B static shared memory.
//    - Tier-2 (`lp + lq > 3`): 33,156 B (`32.38 KB < 48 KB`), 0 B global scratch!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfRikDeriv1Threads) void df_2c_deriv1_slot0_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    std::size_t n_rows,
    std::size_t n_cols,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_G3_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `lp + lq <= 3` -> `np * nq <= 10`
    double cart3[3 * 18];
    double w0[18];
    double w1[18];
    eval_df2c_deriv1_slot0_pair_serial_device(
        tasks[tid], aux_shells, aux_prim_pairs,
        n_rows, n_cols, rsh, prescale, tables,
        cart3, w0, w1, d_G3_out);
}

__global__ __launch_bounds__(kDfRikDeriv1Threads) void df_2c_deriv1_slot0_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    std::size_t n_rows,
    std::size_t n_cols,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_G3_out)
{
    // Static shared memory: `(3*64 + 3*784 + 2*784 + 32) * 8 + 4` = 33,156 B (`32.38 KB < 48 KB`).
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_cart3[3 * kDf2cSlot0MaxCartPair];
    __shared__ double s_w0[kDf2cSlot0MaxCartPair];
    __shared__ double s_w1[kDf2cSlot0MaxCartPair];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t plane = n_rows * n_cols;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.p];
        const GpuAuxShellEntry sq = aux_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int npq = np * nq;

        for (int idx = tid; idx < 3 * npq; idx += kDfRikDeriv1Threads) {
            s_cart3[idx] = 0.0;
        }
        __syncthreads();

        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 1 : 0);
        const int lq_ext = lq + (X == 1 ? 1 : 0);
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        const double sign_p = (X == 0) ? 1.0 : -1.0;
        const int nroots = (lp + lq + 1) / 2 + 1;

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = aux_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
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
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lq_ext, 0,
                            (ax == 1) ? s_pw[r] : 1.0,
                            cx[ax] * tr, cx[ax] * tr,
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, s_vrr + ax * 64);
                    }
                    __syncthreads();

                    for (int idx = tid; idx < npq; idx += kDfRikDeriv1Threads) {
                        const GpuCcaComp cp = gpu_cca_component(lp, idx / nq);
                        const GpuCcaComp cq = gpu_cca_component(lq, idx % nq);
                        double d1[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
                        s_cart3[0 * npq + idx] += sign_p * d1[0];
                        s_cart3[1 * npq + idx] += sign_p * d1[1];
                        s_cart3[2 * npq + idx] += sign_p * d1[2];
                    }
                    __syncthreads();
                }
            }
        }

        const auto mode_p = static_cast<GpuAxisMode>(sp.axis_mode);
        const auto mode_q = static_cast<GpuAxisMode>(sq.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_q = sq.dim_out;
        const int tot_ao = dim_p * dim_q;
        const auto row0 = static_cast<std::size_t>(task.row_off);
        const auto col0 = static_cast<std::size_t>(task.col_off);
        const bool has_mirror = (task.mirror_row_off >= 0 && task.mirror_col_off >= 0);
        const auto m_row0 = has_mirror ? static_cast<std::size_t>(task.mirror_row_off) : 0u;
        const auto m_col0 = has_mirror ? static_cast<std::size_t>(task.mirror_col_off) : 0u;

        for (int ax = 0; ax < 3; ++ax) {
            for (int idx = tid; idx < npq; idx += kDfRikDeriv1Threads) {
                s_w0[idx] = s_cart3[ax * npq + idx];
            }
            __syncthreads();

            const double* cur = block_transform_2axis_scaled_device(
                lp, lq, mode_p, mode_q, prescale, *tables.fused_xform, s_w0, s_w1);

            double* dst_ax = d_G3_out + static_cast<std::size_t>(ax) * plane;
            for (int idx = tid; idx < tot_ao; idx += kDfRikDeriv1Threads) {
                const int a = idx / dim_q;
                const int b = idx % dim_q;
                const double val = cur[idx];
                dst_ax[(row0 + static_cast<std::size_t>(a)) * n_cols +
                       (col0 + static_cast<std::size_t>(b))] = val;
                if (has_mirror) {
                    dst_ax[(m_row0 + static_cast<std::size_t>(b)) * n_cols +
                           (m_col0 + static_cast<std::size_t>(a))] = -val;
                }
            }
            __syncthreads();
        }
    }
}

struct AuxChunkSpan {
    int sh_begin = 0;
    int sh_end = 0;
    std::size_t bf_begin = 0;
    std::size_t nbf_chunk = 0;
};

std::vector<AuxChunkSpan> partition_aux_chunks_rikd1(
    const BasisContext& aux_basis,
    std::size_t ld_row,
    std::size_t max_doubles)
{
    std::vector<AuxChunkSpan> chunks;
    const int nsh = aux_basis.nshells();
    const auto& sh2bf = aux_basis.shell2bf();
    int cur = 0;
    while (cur < nsh) {
        int nxt = cur + 1;
        while (nxt < nsh) {
            const std::size_t cand = aux_basis.shell_range_nbf(cur, nxt + 1);
            if (cand * ld_row > max_doubles) break;
            ++nxt;
        }
        const std::size_t cn = aux_basis.shell_range_nbf(cur, nxt);
        if (cn > 0) {
            chunks.push_back({cur, nxt, sh2bf[static_cast<std::size_t>(cur)], cn});
        }
        cur = nxt;
    }
    return chunks;
}

}  // namespace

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
    const bool use_sb = !io_is_device && (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());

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

    const int nsh_aux = aux_basis.nshells();
    std::size_t max_aux_sh_dim = 1u;
    for (int p = 0; p < nsh_aux; ++p) {
        max_aux_sh_dim = std::max(max_aux_sh_dim, aux_basis.shell_size(p));
    }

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
        const std::size_t sub_nvecs = std::min(vec_batch_cap, nvecs - vec_beg);
        double* d_K_dst = nullptr;
        if (io_is_device) {
            d_K_dst = K_batch_or_d + vec_beg * nbf2;
        } else {
            ws_impl.d_K.zero(sub_nvecs * nbf2, stream);
            d_K_dst = ws_impl.d_K.data();
        }

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_chunk_cap) {
            const std::size_t sub_nmo = std::min(mo_chunk_cap, nmo - m0);
            const std::size_t ld_left = nbf * sub_nmo;

            std::vector<double> left_sh_l1;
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
            }

            const auto aux_chunks = partition_aux_chunks_rikd1(
                aux_basis, ld_left, kMaxRikAsymBtildeDoubles);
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
                const auto& ch_q = aux_chunks[cq];

                ws_impl.d_block_vrr_scratch.ensure(ch_q.nbf_chunk * ld_left, stream);
                const double* d_c_left_sub = nullptr;
                if (io_is_device) {
                    if (m0 == 0u && sub_nmo == nmo) {
                        d_c_left_sub = C_left_or_d;
                    } else {
                        slice_matrix_cols_to_device(
                            C_left_or_d, /*src_is_device=*/true,
                            nbf, nmo, m0, sub_nmo, ws_impl.d_D, stream);
                        d_c_left_sub = ws_impl.d_D.data();
                    }
                } else {
                    ws_impl.d_D.upload(host_c_pack.data(), host_c_pack.size(), stream);
                    d_c_left_sub = ws_impl.d_D.data();
                }

                for (std::size_t cp = 0; cp < aux_chunks.size(); ++cp) {
                    const auto& ch_p = aux_chunks[cp];
                    ws_impl.d_J.ensure(ch_p.nbf_chunk * ld_left, stream);
                    eval_df3c_half_transform_chunk_to_device(
                        aux_basis, obs_basis, ch_p.sh_begin, ch_p.sh_end,
                        sb, sb_scale, use_sb, eff_cutoff,
                        left_l1_ptr, rsh, prescale, sub_nmo,
                        ws_impl.d_J.data(), ws, d_c_left_sub);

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
                            ws_impl.d_J.data(),
                            /*ldb=*/ld_left,
                            /*beta=*/(cp > 0u) ? 1.0 : 0.0,
                            ws_impl.d_block_vrr_scratch.data(),
                            /*ldc=*/ld_left,
                            stream);
                    } else {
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
                            ws_impl.d_aux_vec.upload(
                                host_mt_tile.data(), host_mt_tile.size(), stream);
                            launch_gpu_dgemm(
                                /*trans_a=*/false,
                                /*trans_b=*/false,
                                /*M=*/q_cnt,
                                /*N=*/ld_left,
                                /*K=*/ch_p.nbf_chunk,
                                /*alpha=*/1.0,
                                ws_impl.d_aux_vec.data(),
                                /*lda=*/ch_p.nbf_chunk,
                                ws_impl.d_J.data(),
                                /*ldb=*/ld_left,
                                /*beta=*/(cp > 0u) ? 1.0 : 0.0,
                                ws_impl.d_block_vrr_scratch.data() + q0 * ld_left,
                                /*ldc=*/ld_left,
                                stream);
                        }
                    }
                }

                for (std::size_t v0 = 0; v0 < sub_nvecs; v0 += v_step) {
                    const std::size_t cur_nv = std::min(v_step, sub_nvecs - v0);
                    const std::size_t tot_r_nmo = cur_nv * sub_nmo;

                    const double* d_c_right_sub = nullptr;
                    std::vector<double> right_sh_l1;
                    if (io_is_device) {
                        if (cur_nv == 1u && m0 == 0u && sub_nmo == nmo) {
                            d_c_right_sub = C_right_batch_or_d + (vec_beg + v0) * c_left_elems;
                        } else {
                            ws_impl.d_D.ensure(nbf * tot_r_nmo, stream);
                            for (std::size_t v = 0; v < cur_nv; ++v) {
                                const double* d_Cr =
                                    C_right_batch_or_d + (vec_beg + v0 + v) * c_left_elems;
                                copy_strided_cols_device(
                                    nbf, d_Cr, nmo, m0,
                                    ws_impl.d_D.data(), tot_r_nmo, v * sub_nmo,
                                    sub_nmo, stream);
                            }
                            d_c_right_sub = ws_impl.d_D.data();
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
                        if (!(max_right_l1 > 0.0)) {
                            host_c_pack.resize(nbf * sub_nmo);
                            for (std::size_t mu = 0; mu < nbf; ++mu) {
                                std::copy_n(C_left_or_d + mu * nmo + m0, sub_nmo,
                                            host_c_pack.data() + mu * sub_nmo);
                            }
                            continue;
                        }
                        ws_impl.d_D.upload(host_c_pack.data(), host_c_pack.size(), stream);
                        d_c_right_sub = ws_impl.d_D.data();
                    }

                    ws_impl.d_df_out.ensure(ch_q.nbf_chunk * nbf * tot_r_nmo, stream);
                    eval_df3c_half_transform_chunk_to_device(
                        aux_basis, obs_basis, ch_q.sh_begin, ch_q.sh_end,
                        sb, sb_scale, use_sb, eff_cutoff,
                        io_is_device ? nullptr : right_sh_l1.data(),
                        rsh, prescale, tot_r_nmo,
                        ws_impl.d_df_out.data(), ws, d_c_right_sub);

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
                            ws_impl.d_block_vrr_scratch.data(),
                            ws_impl.d_df_out.data(),
                            d_K_dst + (v0 + v) * nbf2,
                            stream);
                    }
                }

                if (!io_is_device && cq + 1u < aux_chunks.size()) {
                    host_c_pack.resize(nbf * sub_nmo);
                    for (std::size_t mu = 0; mu < nbf; ++mu) {
                        std::copy_n(C_left_or_d + mu * nmo + m0, sub_nmo,
                                    host_c_pack.data() + mu * sub_nmo);
                    }
                }
            }
        }

        if (!io_is_device) {
            ws_impl.d_K.download(K_batch_or_d + vec_beg * nbf2, sub_nvecs * nbf2, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace detail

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

// ===========================================================================
// 2. 1st Nuclear Derivative 3-Centre MO Half-Transformation (`d1`)
// ===========================================================================

void contract_3c_half_transform_deriv1(
    const Evaluator& ev,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_half_transform_deriv1: "
            "requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const bool is_xs = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux = is_xs ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs = is_xs ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs.natoms(), aux.natoms()));
    contract_3c_half_transform_deriv1_coord_range(
        ev, 0u, static_cast<std::size_t>(3 * natoms),
        C_mo, nmo, B_half_deriv_out, ws, cutoff);
}

void contract_3c_half_transform_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_half_transform_deriv1_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    detail::decompose_3c_bases(ev, kCaller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": requires Evaluator deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const auto ncoords_tot = static_cast<std::size_t>(3 * natoms);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t c_elems = detail::checked_mul_size(nbf, nmo, kCaller);
    const std::size_t aux_plane = detail::checked_mul_size(nbf, nmo, kCaller);
    const std::size_t coord_plane = detail::checked_mul_size(naux, aux_plane, kCaller);
    const std::size_t out_elems = detail::checked_mul_size(ncoords_sub, coord_plane, kCaller);

    detail::validate_host_finite(C_mo, c_elems, "C_mo", kCaller);
    if (out_elems > 0) {
        if (B_half_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null B_half_deriv_out buffer");
        }
        if (detail::buffers_overlap(C_mo, c_elems, B_half_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": C_mo and B_half_deriv_out must not overlap");
        }
        std::fill_n(B_half_deriv_out, out_elems, 0.0);
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_3c_half_transform_deriv1_coord_range_gpu(
            ev, coord_begin, coord_end, C_mo, nmo, B_half_deriv_out, ws, cutoff);
        return;
    }

    if (out_elems == 0 || zero_op) return;
    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    if (rsh.is_zero() || !(std::abs(prescale) > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign(rsh)) {
        auto_sb = detail::build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*max_deriv_order=*/1,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         sb->has_deriv1() && sb->has_aux_deriv1());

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

    const int nsh_aux = aux_basis.nshells();
    const auto& aux_sh2bf = aux_basis.shell2bf();
    std::size_t max_aux_sh_dim = 1u;
    for (int p = 0; p < nsh_aux; ++p) {
        max_aux_sh_dim = std::max(max_aux_sh_dim, aux_basis.shell_size(p));
    }

    const std::size_t mo_cap = std::max<std::size_t>(
        1u,
        std::min(nmo,
                 detail::kMaxRikOutDoubles / std::max<std::size_t>(1u, max_aux_sh_dim * nbf)));

    std::vector<double> host_sub_out;

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_cap) {
        const std::size_t sub_nmo = std::min(mo_cap, nmo - m0);
        const bool full_mo = (sub_nmo == nmo);
        const auto c_sh_l1 = detail::compute_shell_mo_col_l1_max(
            obs_basis, C_mo, nmo, m0, m0 + sub_nmo);
        double max_c = 0.0;
        for (const double v : c_sh_l1) max_c = std::max(max_c, v);
        if (!(max_c > 0.0)) continue;

        detail::slice_matrix_cols_to_device(
            C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, ws_impl.d_D, stream);

        const std::size_t sub_aux_plane = nbf * sub_nmo;
        int p_sh0 = 0;
        while (p_sh0 < nsh_aux) {
            int p_sh1 = p_sh0 + 1;
            while (p_sh1 < nsh_aux) {
                const std::size_t cand_naux = aux_basis.shell_range_nbf(p_sh0, p_sh1 + 1);
                if (cand_naux * sub_aux_plane > detail::kMaxRikOutDoubles) break;
                ++p_sh1;
            }
            const std::size_t sub_naux = aux_basis.shell_range_nbf(p_sh0, p_sh1);
            const std::size_t sub_aux_bf0 = aux_sh2bf[static_cast<std::size_t>(p_sh0)];
            const bool full_aux = (sub_naux == naux);
            const std::size_t sub_coord_plane = sub_naux * sub_aux_plane;
            const std::size_t c_step = std::max<std::size_t>(
                1u,
                std::min(ncoords_sub,
                         detail::kMaxRikOutDoubles / std::max<std::size_t>(1u, sub_coord_plane)));

            for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += c_step) {
                const std::size_t sub_c1 = std::min(coord_end, sub_c0 + c_step);
                const std::size_t sub_nc = sub_c1 - sub_c0;
                const std::size_t win_elems = sub_nc * sub_coord_plane;

                ws_impl.d_df_out.ensure(win_elems, stream);
                detail::eval_df3c_half_transform_deriv1_chunk_to_device(
                    aux_basis, obs_basis,
                    sub_c0, sub_c1, p_sh0, p_sh1,
                    sb, sb_scale, use_sb, eff_cutoff,
                    c_sh_l1.data(), rsh, prescale, sub_nmo,
                    ws_impl.d_df_out.data(), ws);

                if (full_mo && full_aux) {
                    ws_impl.d_df_out.download(
                        B_half_deriv_out + (sub_c0 - coord_begin) * coord_plane,
                        win_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_sub_out.resize(win_elems);
                    ws_impl.d_df_out.download(host_sub_out.data(), win_elems, stream);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t rx = 0; rx < sub_nc; ++rx) {
                        double* dst_x =
                            B_half_deriv_out + ((sub_c0 - coord_begin) + rx) * coord_plane;
                        const double* src_x = host_sub_out.data() + rx * sub_coord_plane;
                        for (std::size_t pr = 0; pr < sub_naux; ++pr) {
                            double* dst_p = dst_x + (sub_aux_bf0 + pr) * aux_plane;
                            const double* src_p = src_x + pr * sub_aux_plane;
                            for (std::size_t mu = 0; mu < nbf; ++mu) {
                                std::copy_n(src_p + mu * sub_nmo, sub_nmo,
                                            dst_p + mu * nmo + m0);
                            }
                        }
                    }
                }
            }
            p_sh0 = p_sh1;
        }
    }
}

// ===========================================================================
// 3. Direct Bounded-VRAM RI-K 1st Nuclear Derivative Skeleton AO Matrices (`d1`)
// ===========================================================================

void contract_3c_ri_exchange_deriv1(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff)
{
    (void)ev_3c_d0.nshellsets();
    (void)ev_3c_d1.nshellsets();
    if (ev_3c_d0.braket() != BraKet::xs_xx && ev_3c_d0.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::contract_3c_ri_exchange_deriv1: "
            "ev_3c_d0 requires BraKet::xs_xx or BraKet::xx_xs");
    }
    const bool is_xs = (ev_3c_d0.braket() == BraKet::xs_xx);
    const BasisContext& aux = is_xs ? ev_3c_d0.bra_basis() : ev_3c_d0.ket_basis();
    const BasisContext& obs = is_xs ? ev_3c_d0.ket_basis() : ev_3c_d0.bra_basis();
    const int natoms = std::max(0, std::max(obs.natoms(), aux.natoms()));
    contract_3c_ri_exchange_deriv1_coord_range(
        ev_3c_d0, ev_3c_d1, ev_2c_d1,
        0u, static_cast<std::size_t>(3 * natoms),
        metric_inv_aux, C_mo, nmo, K_deriv_out, ws, cutoff);
}

void contract_3c_ri_exchange_deriv1_coord_range(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_ri_exchange_deriv1_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);

    (void)ev_3c_d0.nshellsets();
    (void)ev_3c_d1.nshellsets();
    if (ev_2c_d1 != nullptr) (void)ev_2c_d1->nshellsets();

    if (ev_3c_d0.braket() != BraKet::xs_xx && ev_3c_d0.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": ev_3c_d0 requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev_3c_d0.deriv_order() != 0) {
        throw std::logic_error(
            std::string(kCaller) + ": ev_3c_d0 requires deriv_order == 0");
    }
    if (ev_3c_d1.braket() != BraKet::xs_xx && ev_3c_d1.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": ev_3c_d1 requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev_3c_d1.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": ev_3c_d1 requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_0 = (ev_3c_d0.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_0 ? ev_3c_d0.bra_basis() : ev_3c_d0.ket_basis();
    const BasisContext& obs_basis = is_xs_0 ? ev_3c_d0.ket_basis() : ev_3c_d0.bra_basis();

    const bool is_xs_1 = (ev_3c_d1.braket() == BraKet::xs_xx);
    const BasisContext& aux_1 = is_xs_1 ? ev_3c_d1.bra_basis() : ev_3c_d1.ket_basis();
    const BasisContext& obs_1 = is_xs_1 ? ev_3c_d1.ket_basis() : ev_3c_d1.bra_basis();

    if (!aux_basis.same_shells(aux_1) || aux_basis.shell2atom() != aux_1.shell2atom() ||
        !obs_basis.same_shells(obs_1) || obs_basis.shell2atom() != obs_1.shell2atom()) {
        throw std::invalid_argument(
            std::string(kCaller) +
            ": ev_3c_d0 and ev_3c_d1 must share identical (aux_basis, obs_basis) and shell2atom");
    }

    if (ev_2c_d1 != nullptr) {
        if (ev_2c_d1->braket() != BraKet::xs_xs || ev_2c_d1->deriv_order() != 1) {
            throw std::logic_error(
                std::string(kCaller) +
                ": ev_2c_d1 requires BraKet::xs_xs and deriv_order == 1");
        }
        const BasisContext& aux2_b = ev_2c_d1->bra_basis();
        const BasisContext& aux2_k = ev_2c_d1->ket_basis();
        if (!aux2_b.same_shells(aux2_k) || aux2_b.shell2atom() != aux2_k.shell2atom() ||
            !aux2_b.same_shells(aux_basis) || aux2_b.shell2atom() != aux_basis.shell2atom()) {
            throw std::invalid_argument(
                std::string(kCaller) +
                ": ev_2c_d1 bra/ket basis must match aux_basis and shell2atom");
        }
    }

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const auto ncoords_tot = static_cast<std::size_t>(3 * natoms);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t out_elems = detail::checked_mul_size(ncoords_sub, nbf2, kCaller);
    const std::size_t naux2 = detail::checked_mul_size(naux, naux, kCaller);
    const std::size_t c_elems = detail::checked_mul_size(nbf, nmo, kCaller);

    detail::validate_host_finite(C_mo, c_elems, "C_mo", kCaller);
    if (nmo > 0 && nbf > 0 && naux > 0) {
        detail::validate_host_finite(metric_inv_aux, naux2, "metric_inv_aux", kCaller);
    } else if (metric_inv_aux != nullptr && naux2 > 0) {
        detail::validate_host_finite(metric_inv_aux, naux2, "metric_inv_aux", kCaller);
    }

    if (out_elems > 0) {
        if (K_deriv_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null K_deriv_out buffer");
        }
        if (detail::buffers_overlap(C_mo, c_elems, K_deriv_out, out_elems) ||
            (metric_inv_aux != nullptr &&
             detail::buffers_overlap(metric_inv_aux, naux2, K_deriv_out, out_elems))) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and K_deriv_out buffers must not overlap");
        }
        std::fill_n(K_deriv_out, out_elems, 0.0);
    }

    const bool zero_3c_0 = ev_3c_d0.is_zero_operator();
    const bool zero_3c_1 = ev_3c_d1.is_zero_operator();
    const bool zero_2c_1 = (ev_2c_d1 == nullptr) || ev_2c_d1->is_zero_operator();

    double rf0 = 0.0, re0 = 0.0, rw0 = 0.0;
    double rf1 = 0.0, re1 = 0.0, rw1 = 0.0;
    double rf2 = 0.0, re2 = 0.0, rw2 = 0.0;
    const bool nat_0 = ev_3c_d0.try_get_rsh_params(rf0, re0, rw0);
    const bool nat_1 = ev_3c_d1.try_get_rsh_params(rf1, re1, rw1);
    const bool nat_2 = (ev_2c_d1 == nullptr) || ev_2c_d1->try_get_rsh_params(rf2, re2, rw2);

    if (!nat_0 || !nat_1 || !nat_2) {
        detail::general_contract_3c_ri_exchange_deriv1_coord_range_gpu(
            ev_3c_d0, ev_3c_d1, ev_2c_d1,
            coord_begin, coord_end, metric_inv_aux, C_mo, nmo, K_deriv_out, ws, cutoff);
        return;
    }

    if (out_elems == 0 || naux == 0 || nmo == 0 || zero_3c_0) return;

    const detail::GpuRshParams rsh_0 = detail::GpuRshParams::from_scales(rf0, re0, rw0);
    const detail::GpuRshParams rsh_1 = detail::GpuRshParams::from_scales(rf1, re1, rw1);
    const detail::GpuRshParams rsh_2 =
        (ev_2c_d1 != nullptr) ? detail::GpuRshParams::from_scales(rf2, re2, rw2)
                              : detail::GpuRshParams{};

    const double prescale_0 = ev_3c_d0.prescaled_by();
    const double prescale_1 = ev_3c_d1.prescaled_by();
    const double prescale_2 = (ev_2c_d1 != nullptr) ? ev_2c_d1->prescaled_by() : 0.0;

    if (rsh_0.is_zero() || !(std::abs(prescale_0) > 0.0)) return;
    const bool need_3c_1 = !zero_3c_1 && !rsh_1.is_zero() && (std::abs(prescale_1) > 0.0);
    const bool need_2c_1 =
        (ev_2c_d1 != nullptr) && !zero_2c_1 && !rsh_2.is_zero() && (std::abs(prescale_2) > 0.0);
    if (!need_3c_1 && !need_2c_1) return;

    const bool sym_metric = detail::is_exact_symmetric_host_matrix(metric_inv_aux, naux);

    const double cut_0 = (cutoff >= 0.0) ? cutoff : ev_3c_d0.precision();
    const double cut_1 = (cutoff >= 0.0) ? cutoff : ev_3c_d1.precision();
    const double cut_2 =
        (ev_2c_d1 != nullptr) ? ((cutoff >= 0.0) ? cutoff : ev_2c_d1->precision()) : 0.0;

    const SchwarzBounds* sb0 = ev_3c_d0.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb0;
    double sb0_scale = 1.0;
    if (sb0 == nullptr && cut_0 > 0.0 &&
        ev_3c_d0.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign(rsh_0)) {
        auto_sb0 = detail::build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh_0, /*max_deriv_order=*/0,
            ev_3c_d0.cartesian_shell_normalization(),
            ev_3c_d0.solid_harmonics_ordering(),
            sb0_scale);
        sb0 = auto_sb0.get();
    }
    const bool use_sb0 = (cut_0 > 0.0 && sb0 != nullptr && sb0->has_aux());

    const SchwarzBounds* sb1 = ev_3c_d1.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb1;
    double sb1_scale = 1.0;
    if (need_3c_1 && sb1 == nullptr && cut_1 > 0.0 &&
        ev_3c_d1.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign(rsh_1)) {
        auto_sb1 = detail::build_auto_3c_rsh_schwarz_bounds(
            obs_basis, aux_basis, rsh_1, /*max_deriv_order=*/1,
            ev_3c_d1.cartesian_shell_normalization(),
            ev_3c_d1.solid_harmonics_ordering(),
            sb1_scale);
        sb1 = auto_sb1.get();
    }
    const bool use_sb1 =
        (need_3c_1 && cut_1 > 0.0 && sb1 != nullptr && sb1->has_aux() &&
         sb1->has_deriv1() && sb1->has_aux_deriv1());

    const SchwarzBounds* sb2 = (ev_2c_d1 != nullptr) ? ev_2c_d1->schwarz_bounds() : nullptr;
    std::unique_ptr<SchwarzBounds> auto_sb2;
    double sb2_scale = 1.0;
    if (need_2c_1 && sb2 == nullptr && cut_2 > 0.0 &&
        ev_2c_d1->screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign(rsh_2)) {
        auto_sb2 = detail::build_auto_2c_rsh_schwarz_bounds(
            aux_basis, rsh_2, /*max_deriv_order=*/1,
            ev_2c_d1->cartesian_shell_normalization(),
            ev_2c_d1->solid_harmonics_ordering(),
            sb2_scale);
        sb2 = auto_sb2.get();
    }
    const bool use_sb2 =
        (need_2c_1 && cut_2 > 0.0 && sb2 != nullptr &&
         sb2->has_aux() && sb2->has_aux_deriv1());

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto prepare_3c_caches = [&](const Evaluator& ev_ref, double rf, double re, double rw) {
        ws_impl.aux_cache_a.prepare(
            aux_basis, ev_ref.precision(),
            ev_ref.cartesian_shell_normalization(),
            ev_ref.solid_harmonics_ordering(),
            stream);
        ws_impl.basis_cache.prepare(
            obs_basis, ev_ref.precision(),
            ev_ref.cartesian_shell_normalization(),
            ev_ref.solid_harmonics_ordering(),
            ev_ref.schwarz_bounds(), /*want_auto_schwarz=*/false,
            rf, re, rw, stream, /*required_schwarz_deriv_order=*/0);
    };

    prepare_3c_caches(ev_3c_d0, rf0, re0, rw0);
    if (ws_impl.basis_cache.host_shell_pairs.empty()) return;

    if (need_2c_1) {
        ws_impl.aux_cache_b.prepare(
            aux_basis, ev_2c_d1->precision(),
            ev_2c_d1->cartesian_shell_normalization(),
            ev_2c_d1->solid_harmonics_ordering(),
            stream);
    }

    const bool same_3c_cache_cfg =
        (ev_3c_d0.precision() == ev_3c_d1.precision() &&
         ev_3c_d0.cartesian_shell_normalization() == ev_3c_d1.cartesian_shell_normalization() &&
         ev_3c_d0.solid_harmonics_ordering() == ev_3c_d1.solid_harmonics_ordering());

    const int nsh_aux = aux_basis.nshells();
    const auto& aux_sh2bf = aux_basis.shell2bf();
    std::size_t max_aux_sh_dim = 1u;
    for (int p = 0; p < nsh_aux; ++p) {
        max_aux_sh_dim = std::max(max_aux_sh_dim, aux_basis.shell_size(p));
    }

    const std::size_t coord_win_cap = std::max<std::size_t>(
        1u, std::min(ncoords_sub, detail::kMaxRikD1WindowDoubles / std::max<std::size_t>(1u, nbf2)));

    const std::size_t full_aux_plane = naux * nbf;
    std::size_t mo_chunk_cap = nmo;
    if (full_aux_plane > 0 && full_aux_plane <= detail::kMaxRikAsymBtildeDoubles) {
        mo_chunk_cap = std::max<std::size_t>(
            1u, std::min(nmo, detail::kMaxRikAsymBtildeDoubles / full_aux_plane));
    } else {
        const std::size_t min_plane = std::max<std::size_t>(1u, max_aux_sh_dim * nbf);
        mo_chunk_cap = std::max<std::size_t>(
            1u, std::min(nmo, detail::kMaxRikAsymBtildeDoubles / min_plane));
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<double> host_m_tile;
    std::vector<detail::Df2cTask> t1_2c;
    std::vector<detail::Df2cTask> t2_2c;
    std::vector<detail::Df2cTask> up_2c;

    auto build_b_tilde_chunk = [&](const detail::AuxChunkSpan& ch_target,
                                   const std::vector<detail::AuxChunkSpan>& all_chunks,
                                   const std::vector<double>& c_sh_l1,
                                   std::size_t sub_nmo,
                                   double* d_out_R,
                                   double* d_out_L) {
        if (!same_3c_cache_cfg) {
            prepare_3c_caches(ev_3c_d0, rf0, re0, rw0);
        }
        const std::size_t ld_row = nbf * sub_nmo;
        const std::size_t p_tile_cap = std::max<std::size_t>(
            1u,
            std::min(detail::kRikMetricTileRows,
                     detail::kMaxRikAsymBtildeDoubles / std::max<std::size_t>(1u, ld_row)));

        for (std::size_t cq = 0; cq < all_chunks.size(); ++cq) {
            const auto& ch_q = all_chunks[cq];
            ws_impl.d_grid_cart.ensure(ch_q.nbf_chunk * ld_row, stream);
            detail::eval_df3c_half_transform_chunk_to_device(
                aux_basis, obs_basis, ch_q.sh_begin, ch_q.sh_end,
                sb0, sb0_scale, use_sb0, cut_0,
                c_sh_l1.data(), rsh_0, prescale_0, sub_nmo,
                ws_impl.d_grid_cart.data(), ws);

            const double beta = (cq > 0u) ? 1.0 : 0.0;
            for (std::size_t p0 = 0; p0 < ch_target.nbf_chunk; p0 += p_tile_cap) {
                const std::size_t p_cnt = std::min(p_tile_cap, ch_target.nbf_chunk - p0);
                host_m_tile.resize(p_cnt * ch_q.nbf_chunk);
                for (std::size_t pr = 0; pr < p_cnt; ++pr) {
                    std::copy_n(
                        metric_inv_aux + (ch_target.bf_begin + p0 + pr) * naux + ch_q.bf_begin,
                        ch_q.nbf_chunk,
                        host_m_tile.data() + pr * ch_q.nbf_chunk);
                }
                ws_impl.d_aux_vec.upload(host_m_tile.data(), host_m_tile.size(), stream);
                detail::launch_gpu_dgemm(
                    /*trans_a=*/false,
                    /*trans_b=*/false,
                    p_cnt, ld_row, ch_q.nbf_chunk,
                    1.0,
                    ws_impl.d_aux_vec.data(), ch_q.nbf_chunk,
                    ws_impl.d_grid_cart.data(), ld_row,
                    beta,
                    d_out_R + p0 * ld_row, ld_row,
                    stream);

                if (!sym_metric && d_out_L != nullptr) {
                    for (std::size_t pr = 0; pr < p_cnt; ++pr) {
                        const std::size_t gr = ch_target.bf_begin + p0 + pr;
                        double* dst_row = host_m_tile.data() + pr * ch_q.nbf_chunk;
                        for (std::size_t qr = 0; qr < ch_q.nbf_chunk; ++qr) {
                            dst_row[qr] = metric_inv_aux[(ch_q.bf_begin + qr) * naux + gr];
                        }
                    }
                    ws_impl.d_aux_vec.upload(host_m_tile.data(), host_m_tile.size(), stream);
                    detail::launch_gpu_dgemm(
                        /*trans_a=*/false,
                        /*trans_b=*/false,
                        p_cnt, ld_row, ch_q.nbf_chunk,
                        1.0,
                        ws_impl.d_aux_vec.data(), ch_q.nbf_chunk,
                        ws_impl.d_grid_cart.data(), ld_row,
                        beta,
                        d_out_L + p0 * ld_row, ld_row,
                        stream);
                }
            }
        }
    };

    for (std::size_t c_beg = coord_begin; c_beg < coord_end; c_beg += coord_win_cap) {
        const std::size_t c_end = std::min(coord_end, c_beg + coord_win_cap);
        const std::size_t win_nc = c_end - c_beg;
        ws_impl.d_K.zero(win_nc * nbf2, stream);

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_chunk_cap) {
            const std::size_t sub_nmo = std::min(mo_chunk_cap, nmo - m0);
            const std::size_t ld_row = nbf * sub_nmo;

            const auto c_sh_l1 = detail::compute_shell_mo_col_l1_max(
                obs_basis, C_mo, nmo, m0, m0 + sub_nmo);
            double max_c = 0.0;
            for (const double v : c_sh_l1) max_c = std::max(max_c, v);
            if (!(max_c > 0.0)) continue;

            detail::slice_matrix_cols_to_device(
                C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, ws_impl.d_D, stream);

            const auto aux_chunks = detail::partition_aux_chunks_rikd1(
                aux_basis, ld_row, detail::kMaxRikAsymBtildeDoubles);
            if (aux_chunks.empty()) continue;

            const bool single_full_chunk = (aux_chunks.size() == 1u);
            bool full_btilde_cached = false;

            if (need_3c_1) {
                for (std::size_t cp = 0; cp < aux_chunks.size(); ++cp) {
                    const auto& ch_p = aux_chunks[cp];
                    ws_impl.d_block_vrr_scratch.ensure(ch_p.nbf_chunk * ld_row, stream);
                    if (!sym_metric) {
                        ws_impl.d_grid_pool.ensure(ch_p.nbf_chunk * ld_row, stream);
                    }
                    double* d_bt_R = ws_impl.d_block_vrr_scratch.data();
                    double* d_bt_L = sym_metric ? d_bt_R : ws_impl.d_grid_pool.data();

                    build_b_tilde_chunk(ch_p, aux_chunks, c_sh_l1, sub_nmo, d_bt_R, d_bt_L);
                    if (single_full_chunk) full_btilde_cached = true;

                    if (!same_3c_cache_cfg) {
                        prepare_3c_caches(ev_3c_d1, rf1, re1, rw1);
                    }

                    int p_sh0 = ch_p.sh_begin;
                    while (p_sh0 < ch_p.sh_end) {
                        int p_sh1 = p_sh0 + 1;
                        while (p_sh1 < ch_p.sh_end) {
                            const std::size_t cand_naux =
                                aux_basis.shell_range_nbf(p_sh0, p_sh1 + 1);
                            if (cand_naux * ld_row > detail::kMaxRikD1WindowDoubles) break;
                            ++p_sh1;
                        }
                        const std::size_t sub_naux = aux_basis.shell_range_nbf(p_sh0, p_sh1);
                        const std::size_t p_rel_off =
                            aux_sh2bf[static_cast<std::size_t>(p_sh0)] - ch_p.bf_begin;
                        const std::size_t step_nc = std::max<std::size_t>(
                            1u,
                            std::min(win_nc,
                                     detail::kMaxRikD1WindowDoubles /
                                         std::max<std::size_t>(1u, sub_naux * ld_row)));

                        for (std::size_t sub_c0 = c_beg; sub_c0 < c_end; sub_c0 += step_nc) {
                            const std::size_t sub_c1 = std::min(c_end, sub_c0 + step_nc);
                            const std::size_t nc_w = sub_c1 - sub_c0;
                            ws_impl.d_df_out.ensure(nc_w * sub_naux * ld_row, stream);
                            detail::eval_df3c_half_transform_deriv1_chunk_to_device(
                                aux_basis, obs_basis,
                                sub_c0, sub_c1, p_sh0, p_sh1,
                                sb1, sb1_scale, use_sb1, cut_1,
                                c_sh_l1.data(), rsh_1, prescale_1, sub_nmo,
                                ws_impl.d_df_out.data(), ws);

                            double* d_K_win = ws_impl.d_K.data() + (sub_c0 - c_beg) * nbf2;
                            detail::launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                +1.0,
                                /*broadcast_a=*/false, /*broadcast_b=*/true,
                                ws_impl.d_df_out.data(),
                                d_bt_R + p_rel_off * ld_row,
                                d_K_win, stream);
                            detail::launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                +1.0,
                                /*broadcast_a=*/true, /*broadcast_b=*/false,
                                d_bt_L + p_rel_off * ld_row,
                                ws_impl.d_df_out.data(),
                                d_K_win, stream);
                        }
                        p_sh0 = p_sh1;
                    }
                }
            }

            if (need_2c_1) {
                const auto& aux2_cache = ws_impl.aux_cache_b;
                const double abs_ps2 = std::abs(prescale_2);

                for (std::size_t cr = 0; cr < aux_chunks.size(); ++cr) {
                    const auto& ch_r = aux_chunks[cr];

                    bool any_active_atom = false;
                    for (int p = ch_r.sh_begin; p < ch_r.sh_end; ++p) {
                        const int ap = aux_basis.shell_atom(p);
                        if (ap < 0) continue;
                        const auto c_lo = static_cast<std::size_t>(3 * ap);
                        if (c_lo + 3u > c_beg && c_lo < c_end) {
                            any_active_atom = true;
                            break;
                        }
                    }
                    if (!any_active_atom) continue;

                    ws_impl.d_block_vrr_scratch.ensure(ch_r.nbf_chunk * ld_row, stream);
                    if (!sym_metric) {
                        ws_impl.d_grid_pool.ensure(ch_r.nbf_chunk * ld_row, stream);
                    }
                    double* d_bt_R_r = ws_impl.d_block_vrr_scratch.data();
                    double* d_bt_L_r = sym_metric ? d_bt_R_r : ws_impl.d_grid_pool.data();
                    if (!(single_full_chunk && full_btilde_cached)) {
                        build_b_tilde_chunk(ch_r, aux_chunks, c_sh_l1, sub_nmo, d_bt_R_r, d_bt_L_r);
                        if (single_full_chunk) full_btilde_cached = true;
                    }

                    const std::size_t u_plane = ch_r.nbf_chunk * ld_row;
                    ws_impl.d_df_out.zero(3u * u_plane, stream);
                    if (!sym_metric) {
                        ws_impl.d_grid_out.zero(3u * u_plane, stream);
                    }

                    const std::size_t max_naux_s_sub = std::max<std::size_t>(
                        max_aux_sh_dim,
                        detail::kMaxRik2cBlockDoubles /
                            std::max<std::size_t>(1u, 3u * ch_r.nbf_chunk));

                    for (std::size_t cs = 0; cs < aux_chunks.size(); ++cs) {
                        const auto& ch_s = aux_chunks[cs];
                        double* d_bt_R_s = nullptr;
                        double* d_bt_L_s = nullptr;
                        if (cs == cr) {
                            d_bt_R_s = d_bt_R_r;
                            d_bt_L_s = d_bt_L_r;
                        } else {
                            ws_impl.d_J.ensure(ch_s.nbf_chunk * ld_row, stream);
                            d_bt_R_s = ws_impl.d_J.data();
                            if (!sym_metric) {
                                ws_impl.d_block_xform_scratch.ensure(
                                    ch_s.nbf_chunk * ld_row, stream);
                                d_bt_L_s = ws_impl.d_block_xform_scratch.data();
                            } else {
                                d_bt_L_s = d_bt_R_s;
                            }
                            build_b_tilde_chunk(
                                ch_s, aux_chunks, c_sh_l1, sub_nmo, d_bt_R_s, d_bt_L_s);
                        }

                        int s_sh0 = ch_s.sh_begin;
                        while (s_sh0 < ch_s.sh_end) {
                            int s_sh1 = s_sh0 + 1;
                            while (s_sh1 < ch_s.sh_end) {
                                const std::size_t cand_s =
                                    aux_basis.shell_range_nbf(s_sh0, s_sh1 + 1);
                                if (cand_s > max_naux_s_sub) break;
                                ++s_sh1;
                            }
                            const std::size_t naux_s_sub =
                                aux_basis.shell_range_nbf(s_sh0, s_sh1);
                            const std::size_t s_bf0 =
                                aux_sh2bf[static_cast<std::size_t>(s_sh0)];
                            const std::size_t s_rel_in_chunk = s_bf0 - ch_s.bf_begin;
                            const bool diag_sub =
                                (ch_r.sh_begin == s_sh0 && ch_r.sh_end == s_sh1);

                            ws_impl.d_block_cart_scratch.zero(
                                3u * ch_r.nbf_chunk * naux_s_sub, stream);

                            t1_2c.clear();
                            t2_2c.clear();
                            for (int p = ch_r.sh_begin; p < ch_r.sh_end; ++p) {
                                const int ap = aux_basis.shell_atom(p);
                                bool p_active = false;
                                if (ap >= 0) {
                                    const auto c_lo = static_cast<std::size_t>(3 * ap);
                                    p_active = (c_lo + 3u > c_beg && c_lo < c_end);
                                }
                                if (!diag_sub && !p_active) continue;
                                const auto& sp =
                                    aux2_cache.host_shells[static_cast<std::size_t>(p)];
                                if (sp.nprim_pairs <= 0) continue;
                                const int row_off = static_cast<int>(
                                    aux_sh2bf[static_cast<std::size_t>(p)] - ch_r.bf_begin);

                                const int q_end = diag_sub ? p : s_sh1;
                                for (int q = s_sh0; q < q_end; ++q) {
                                    const int aq = aux_basis.shell_atom(q);
                                    if (ap == aq) continue;
                                    bool q_active = false;
                                    if (diag_sub && aq >= 0) {
                                        const auto cq_lo = static_cast<std::size_t>(3 * aq);
                                        q_active = (cq_lo + 3u > c_beg && cq_lo < c_end);
                                    }
                                    if (!p_active && !q_active) continue;
                                    const auto& sq =
                                        aux2_cache.host_shells[static_cast<std::size_t>(q)];
                                    if (sq.nprim_pairs <= 0) continue;
                                    if (use_sb2) {
                                        const double bnd = sb2->max_aux_pair_bound_d1(p, q);
                                        if (bnd * sb2_scale * abs_ps2 < cut_2) continue;
                                    }
                                    const int col_off = static_cast<int>(
                                        aux_sh2bf[static_cast<std::size_t>(q)] - s_bf0);
                                    detail::Df2cTask tk{};
                                    tk.p = p;
                                    tk.q = q;
                                    tk.row_off = row_off;
                                    tk.col_off = col_off;
                                    tk.mirror_row_off = diag_sub ? col_off : -1;
                                    tk.mirror_col_off = diag_sub ? row_off : -1;
                                    if (sp.l + sq.l <= 3) {
                                        t1_2c.push_back(tk);
                                    } else {
                                        t2_2c.push_back(tk);
                                    }
                                }
                            }

                            if (!t1_2c.empty() || !t2_2c.empty()) {
                                up_2c.clear();
                                up_2c.reserve(t1_2c.size() + t2_2c.size());
                                up_2c.insert(up_2c.end(), t1_2c.begin(), t1_2c.end());
                                up_2c.insert(up_2c.end(), t2_2c.begin(), t2_2c.end());
                                ws_impl.d_df_2c_tasks.upload(
                                    up_2c.data(), up_2c.size(), stream);

                                if (!t1_2c.empty()) {
                                    const unsigned int grid = static_cast<unsigned int>(
                                        (t1_2c.size() +
                                         static_cast<std::size_t>(detail::kDfRikDeriv1Threads) - 1u) /
                                        static_cast<std::size_t>(detail::kDfRikDeriv1Threads));
                                    detail::df_2c_deriv1_slot0_tier1_kernel<<<
                                        grid, detail::kDfRikDeriv1Threads, 0, stream>>>(
                                        ws_impl.d_df_2c_tasks.data(),
                                        static_cast<int>(t1_2c.size()),
                                        aux2_cache.d_shells.data(),
                                        aux2_cache.d_prim_pairs.data(),
                                        ch_r.nbf_chunk, naux_s_sub,
                                        rsh_2, prescale_2, tables_view,
                                        ws_impl.d_block_cart_scratch.data());
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }
                                if (!t2_2c.empty()) {
                                    const unsigned int grid = std::min(
                                        static_cast<unsigned int>(t2_2c.size()),
                                        max_sm_blocks);
                                    detail::df_2c_deriv1_slot0_tier2_kernel<<<
                                        grid, detail::kDfRikDeriv1Threads, 0, stream>>>(
                                        ws_impl.d_df_2c_tasks.data() + t1_2c.size(),
                                        static_cast<int>(t2_2c.size()),
                                        aux2_cache.d_shells.data(),
                                        aux2_cache.d_prim_pairs.data(),
                                        ch_r.nbf_chunk, naux_s_sub,
                                        rsh_2, prescale_2, tables_view,
                                        ws_impl.d_block_cart_scratch.data());
                                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                                }

                                const std::size_t g_plane = ch_r.nbf_chunk * naux_s_sub;
                                for (std::size_t ax = 0; ax < 3u; ++ax) {
                                    const double* d_G_ax =
                                        ws_impl.d_block_cart_scratch.data() + ax * g_plane;
                                    detail::launch_gpu_dgemm(
                                        /*trans_a=*/false,
                                        /*trans_b=*/false,
                                        ch_r.nbf_chunk, ld_row, naux_s_sub,
                                        1.0,
                                        d_G_ax, naux_s_sub,
                                        d_bt_R_s + s_rel_in_chunk * ld_row, ld_row,
                                        1.0,
                                        ws_impl.d_df_out.data() + ax * u_plane, ld_row,
                                        stream);
                                    if (!sym_metric) {
                                        detail::launch_gpu_dgemm(
                                            /*trans_a=*/false,
                                            /*trans_b=*/false,
                                            ch_r.nbf_chunk, ld_row, naux_s_sub,
                                            1.0,
                                            d_G_ax, naux_s_sub,
                                            d_bt_L_s + s_rel_in_chunk * ld_row, ld_row,
                                            1.0,
                                            ws_impl.d_grid_out.data() + ax * u_plane, ld_row,
                                            stream);
                                    }
                                }
                            }
                            s_sh0 = s_sh1;
                        }
                    }

                    const double* d_U_R = ws_impl.d_df_out.data();
                    const double* d_U_L = sym_metric ? d_U_R : ws_impl.d_grid_out.data();

                    int run_sh0 = ch_r.sh_begin;
                    while (run_sh0 < ch_r.sh_end) {
                        const int ap = aux_basis.shell_atom(run_sh0);
                        int run_sh1 = run_sh0 + 1;
                        while (run_sh1 < ch_r.sh_end &&
                               aux_basis.shell_atom(run_sh1) == ap) {
                            ++run_sh1;
                        }
                        if (ap >= 0) {
                            const std::size_t p_rel0 =
                                aux_sh2bf[static_cast<std::size_t>(run_sh0)] - ch_r.bf_begin;
                            const std::size_t p_cnt =
                                aux_basis.shell_range_nbf(run_sh0, run_sh1);
                            for (std::size_t ax = 0; ax < 3u; ++ax) {
                                const auto x =
                                    static_cast<std::size_t>(3 * ap) + ax;
                                if (x < c_beg || x >= c_end) continue;
                                double* d_Kx = ws_impl.d_K.data() + (x - c_beg) * nbf2;
                                const double* d_ur_slice =
                                    d_U_R + ax * u_plane + p_rel0 * ld_row;
                                const double* d_ul_slice =
                                    d_U_L + ax * u_plane + p_rel0 * ld_row;
                                detail::launch_gpu_rik_outer_accum(
                                    1u, p_cnt, nbf,
                                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                    -1.0,
                                    /*broadcast_a=*/false, /*broadcast_b=*/false,
                                    d_bt_L_r + p_rel0 * ld_row,
                                    d_ur_slice,
                                    d_Kx, stream);
                                detail::launch_gpu_rik_outer_accum(
                                    1u, p_cnt, nbf,
                                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                    -1.0,
                                    /*broadcast_a=*/false, /*broadcast_b=*/false,
                                    d_ul_slice,
                                    d_bt_R_r + p_rel0 * ld_row,
                                    d_Kx, stream);
                            }
                        }
                        run_sh0 = run_sh1;
                    }
                }
            }
        }

        ws_impl.d_K.download(
            K_deriv_out + (c_beg - coord_begin) * nbf2, win_nc * nbf2, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
