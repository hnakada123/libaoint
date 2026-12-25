// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for 3-centre DF 1st nuclear derivative
// MO half-transformation (`d1`) and direct bounded-VRAM RI-K 1st nuclear
// derivative skeleton exchange AO matrices (`d1`):
//   - `gpu::contract_3c_half_transform_deriv1[_coord_range]`
//   - `gpu::contract_3c_ri_exchange_deriv1[_coord_range]`

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "df/df_driver_common.hpp"
#include "df/df_rik_deriv1_kernels.cuh"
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

inline constexpr std::size_t kMaxRikDerivTasksPerWave = 1u << 20;     // 1M tasks
inline constexpr std::size_t kMaxRikAsymBtildeDoubles = 8u << 20;     // 8M doubles (64 MB)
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

struct Df3cHalfD1Cart6BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    double* cart6;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfRikDeriv1Threads) {
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d6);
            for (int s = 0; s < 6; ++s) {
                cart6[s * ncart3 + idx] += d6[s];
            }
        }
    }
};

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

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cHalfD1Cart6BlockPolicy policy{meta, n_lo, nh_nl, ncart3, cart6};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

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
            const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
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
                        if (sum != 0.0) {
                            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                            const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
                            gpu_atomic_add_f64(
                                coord_dst + P_rel * aux_plane_elems + mu * sub_nmo +
                                    (q0 + static_cast<std::size_t>(qt)),
                                sum);
                        }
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
                            if (sum != 0.0) {
                                const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                                gpu_atomic_add_f64(
                                    coord_dst + P_rel * aux_plane_elems + nu * sub_nmo +
                                        (q0 + static_cast<std::size_t>(qt)),
                                    sum);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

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
    const double* d_C_sub,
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
    const double half_eff_cutoff = 0.5 * eff_cutoff;
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    DfTaskWaveLauncher<Df3cContractTask> waves;
    auto flush_batch = [&]() {
        waves.flush(
            ws_impl.scratch_arena, stream,
            [&](const Df3cContractTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + static_cast<std::size_t>(kDfRikDeriv1Threads) - 1u) /
                    static_cast<std::size_t>(kDfRikDeriv1Threads));
                df_3c_half_transform_deriv1_tier1_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                    d_t1, static_cast<int>(n_t1),
                    sub_c0, sub_c1, aux_bf_base, sub_naux,
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_C_sub, nbf, sub_nmo, rsh, prescale, tables_view, d_B_d1_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            },
            [&](const Df3cContractTask* d_t2, std::size_t n_t2, int max_nc3,
                GpuScratchScope& wave_scope) {
                unsigned int grid = std::min(static_cast<unsigned int>(n_t2), max_sm_blocks);
                double* cart6_scr = nullptr;
                double* xform_scr = nullptr;
                std::size_t stride = 0u;
                if (max_nc3 > kDf3cHalfD1SmallCartCap) {
                    stride = static_cast<std::size_t>(max_nc3);
                    const std::size_t bytes_per_blk = 8u * stride * sizeof(double);
                    const std::size_t cap_blks =
                        std::max<std::size_t>(1u, kMaxRikScratchBytes / bytes_per_blk);
                    grid = static_cast<unsigned int>(
                        std::min<std::size_t>(grid, cap_blks));
                    cart6_scr = wave_scope.alloc<double>(
                        static_cast<std::size_t>(grid) * 6u * stride);
                    xform_scr = wave_scope.alloc<double>(
                        static_cast<std::size_t>(grid) * 2u * stride);
                }
                df_3c_half_transform_deriv1_tier2_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                    d_t2, static_cast<int>(n_t2),
                    sub_c0, sub_c1, aux_bf_base, sub_naux,
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_C_sub, nbf, sub_nmo, rsh, prescale, tables_view,
                    cart6_scr, xform_scr, stride, d_B_d1_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            });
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
                if (bnd * sb_scale * abs_ps * c_pair_fac < half_eff_cutoff) continue;
            }

            const Df3cContractTask t{p, pair_idx};
            if (sp.l + l_obs_sum <= 2) {
                waves.push_tier1(t);
            } else {
                waves.push_tier2(t, gpu_ncart(sp.l) * n_obs2);
            }
            if (waves.size() >= kMaxRikDerivTasksPerWave) {
                flush_batch();
            }
        }
    }
    flush_batch();
}

// ---------------------------------------------------------------------------
// 2. 2c `d1` Slot-0 Block Kernels (`l_aux <= 6`):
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

    double cart3[3 * 18];
    double w0[18];
    double w1[18];
    eval_df2c_deriv1_slot0_pair_serial_device(
        tasks[tid], aux_shells, aux_prim_pairs,
        n_rows, n_cols, rsh, prescale, tables,
        cart3, w0, w1, d_G3_out);
}

struct Df2cSlot0BlockPolicy {
    Df2cRysMeta meta;
    int nq;
    int npq;
    double* s_cart3;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        double two_aX) const noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x); idx < npq; idx += kDfRikDeriv1Threads) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, idx / nq);
            const GpuCcaComp cq = gpu_cca_component(meta.lq, idx % nq);
            double d1[3];
            eval_2c_d1_elem_from_vrr_device(
                cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
            s_cart3[0 * npq + idx] += meta.sign_p * d1[0];
            s_cart3[1 * npq + idx] += meta.sign_p * d1[1];
            s_cart3[2 * npq + idx] += meta.sign_p * d1[2];
        }
    }
};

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

        const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
        DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df2cSlot0BlockPolicy policy{meta, nq, npq, s_cart3};
        for_each_df2c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, sq, aux_prim_pairs, meta, rsh, tables, ctx, policy);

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

}  // namespace

}  // namespace detail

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
    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/1, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);
    if (ws_impl.basis_cache.host_shell_pairs.empty()) return;

    const std::size_t max_aux_sh_dim =
        detail::max_aux_shell_size(aux_basis, 0, aux_basis.nshells());
    const std::size_t mo_cap = std::max<std::size_t>(
        1u,
        std::min(nmo,
                 detail::kMaxRikOutDoubles / std::max<std::size_t>(1u, max_aux_sh_dim * nbf)));

    std::vector<double> host_sub_out;

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_cap) {
        detail::GpuScratchScope mo_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_nmo = std::min(mo_cap, nmo - m0);
        const bool full_mo = (sub_nmo == nmo);
        const auto c_sh_l1 = detail::compute_shell_mo_col_l1_max(
            obs_basis, C_mo, nmo, m0, m0 + sub_nmo);
        double max_c = 0.0;
        for (const double v : c_sh_l1) max_c = std::max(max_c, v);
        if (!(max_c > 0.0)) continue;

        double* d_C_sub = mo_scope.alloc<double>(nbf * sub_nmo);
        detail::slice_matrix_cols_to_device_ptr(
            C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, d_C_sub, stream);

        const std::size_t sub_aux_plane = nbf * sub_nmo;
        const auto aux_chunks =
            detail::partition_aux_chunks(aux_basis, sub_aux_plane, detail::kMaxRikOutDoubles);

        for (const auto& ch : aux_chunks) {
            const bool full_aux = (ch.nbf_chunk == naux);
            const std::size_t sub_coord_plane = ch.nbf_chunk * sub_aux_plane;
            const std::size_t c_step = std::max<std::size_t>(
                1u,
                std::min(ncoords_sub,
                         detail::kMaxRikOutDoubles / std::max<std::size_t>(1u, sub_coord_plane)));

            for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += c_step) {
                detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
                const std::size_t sub_c1 = std::min(coord_end, sub_c0 + c_step);
                const std::size_t sub_nc = sub_c1 - sub_c0;
                const std::size_t win_elems = sub_nc * sub_coord_plane;

                double* d_win = win_scope.alloc<double>(win_elems);
                detail::eval_df3c_half_transform_deriv1_chunk_to_device(
                    aux_basis, obs_basis,
                    sub_c0, sub_c1, ch.sh_begin, ch.sh_end,
                    ctx.sb, ctx.sb_scale, ctx.use_sb, ctx.eff_cutoff,
                    c_sh_l1.data(), ctx.rsh, ctx.prescale, d_C_sub, sub_nmo,
                    d_win, ws);

                if (full_mo && full_aux) {
                    win_scope.copy_d2h(
                        B_half_deriv_out + (sub_c0 - coord_begin) * coord_plane,
                        d_win, win_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    host_sub_out.resize(win_elems);
                    win_scope.copy_d2h(host_sub_out.data(), d_win, win_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t rx = 0; rx < sub_nc; ++rx) {
                        double* dst_x =
                            B_half_deriv_out + ((sub_c0 - coord_begin) + rx) * coord_plane;
                        const double* src_x = host_sub_out.data() + rx * sub_coord_plane;
                        for (std::size_t pr = 0; pr < ch.nbf_chunk; ++pr) {
                            double* dst_p = dst_x + (ch.bf_begin + pr) * aux_plane;
                            const double* src_p = src_x + pr * sub_aux_plane;
                            for (std::size_t mu = 0; mu < nbf; ++mu) {
                                std::copy_n(src_p + mu * sub_nmo, sub_nmo,
                                            dst_p + mu * nmo + m0);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ===========================================================================
// 3. Direct Bounded-VRAM RI-K 1st Nuclear Derivative Skeleton AO Matrices (`d1`)
//
//    Notation as for `contract_3c_ri_exchange_deriv1` in `libaoint/gpu/df.h`. The driver at
//    the end loops over coordinate windows and MO blocks and calls for each of them
//      - `load_rik_mo_block`: uploads the MO columns, partitions the aux basis,
//      - `add_rik_deriv1_3c_term`: `B^{(x)} B_tilde_R^T + B_tilde_L B^{(x)T}`,
//      - `add_rik_deriv1_2c_term`: `-B_tilde_L V^{(x)} B_tilde_R^T`.
// ===========================================================================

namespace detail {

namespace {

struct RikDeriv1Meta {
    const BasisContext* aux_basis = nullptr;
    const BasisContext* obs_basis = nullptr;
    std::size_t naux = 0;
    std::size_t nbf = 0;
    std::size_t nbf2 = 0;
    std::size_t out_elems = 0;
};

RikDeriv1Meta validate_rik_deriv1_args(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    const double* K_deriv_out,
    double cutoff)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_ri_exchange_deriv1_coord_range";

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

    RikDeriv1Meta meta;
    meta.aux_basis = &aux_basis;
    meta.obs_basis = &obs_basis;
    meta.naux = aux_basis.nbf();
    meta.nbf = obs_basis.nbf();
    meta.nbf2 = checked_mul_size(meta.nbf, meta.nbf, kCaller);
    meta.out_elems = checked_mul_size(coord_end - coord_begin, meta.nbf2, kCaller);
    const std::size_t naux2 = checked_mul_size(meta.naux, meta.naux, kCaller);
    const std::size_t c_elems = checked_mul_size(meta.nbf, nmo, kCaller);

    validate_host_finite(C_mo, c_elems, "C_mo", kCaller);
    if (metric_inv_aux != nullptr || (nmo > 0 && meta.nbf > 0)) {
        validate_host_finite(metric_inv_aux, naux2, "metric_inv_aux", kCaller);
    }

    if (meta.out_elems > 0) {
        if (K_deriv_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null K_deriv_out buffer");
        }
        if (buffers_overlap(C_mo, c_elems, K_deriv_out, meta.out_elems) ||
            buffers_overlap(metric_inv_aux, naux2, K_deriv_out, meta.out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": input and K_deriv_out buffers must not overlap");
        }
    }
    return meta;
}

// Whether the Coulomb-family evaluator `ev` with the given scales has nonzero integrals.
bool is_nonzero_rsh_evaluator(
    const Evaluator& ev,
    double rsh_full,
    double rsh_erf,
    double rsh_omega)
{
    return !ev.is_zero_operator() &&
           !GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega).is_zero() &&
           std::abs(ev.prescaled_by()) > 0.0;
}

// Evaluators and screening data of one call, plus host buffers reused between launches.
struct RikDeriv1Context {
    Workspace& ws;
    const Evaluator& ev_3c_d0;
    const Evaluator& ev_3c_d1;
    const BasisContext& aux_basis;
    const BasisContext& obs_basis;
    const double* metric_inv_aux;  // host `M[naux, naux]`

    bool sym_metric = true;
    bool same_3c_caches = true;  // `ev_3c_d0` and `ev_3c_d1` need the same aux/obs caches
    Df3cRshContext scr_3c_d0{};
    Df3cRshContext scr_3c_d1{};
    Df2cRshContext scr_2c_d1{};

    std::vector<double> host_m_tile{};
    DfTaskWaveLauncher<Df2cTask> waves_2c{};
};

// Coordinates `[begin, end)` and their `K^{(x)}` accumulators `[end - begin, nbf, nbf]`.
struct RikCoordWindow {
    std::size_t begin = 0;
    std::size_t end = 0;
    double* d_K = nullptr;

    std::size_t size() const noexcept { return end - begin; }

    bool overlaps_atom(int atom) const noexcept
    {
        if (atom < 0) return false;
        const auto x0 = static_cast<std::size_t>(3 * atom);
        return x0 + 3u > begin && x0 < end;
    }
};

// Device buffers of a quantity formed with `M` (`d_R`) and with `M^T` (`d_L`); both are the
// same buffer if `M` is symmetric.
struct RikSidePair {
    double* d_R = nullptr;
    double* d_L = nullptr;
};

// Block of `nmo` MO columns; `B_tilde` of an aux chunk has the shape `[nbf_chunk, nbf, nmo]`.
struct RikMoBlock {
    std::size_t nmo = 0;
    std::size_t ld_row = 0;  // nbf * nmo
    const double* d_C = nullptr;
    std::vector<double> c_shell_l1;
    std::vector<AuxChunkSpan> aux_chunks;

    // If one chunk covers the whole aux basis, its `B_tilde` is built once for both terms.
    RikSidePair kept_bt;
    bool kept_bt_ready = false;
};

// Loads `aux_cache_a` and `basis_cache` for `ev_3c_d0` or `ev_3c_d1`.
void prepare_rik_deriv1_3c_caches(const RikDeriv1Context& ctx, const Evaluator& ev)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    (void)ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const int req_sb_deriv =
        (ev.deriv_order() >= 1 && ext_sb != nullptr && ext_sb->has_deriv1()) ? 1 : 0;
    ws_impl.aux_cache_a.prepare(
        ctx.aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ws_impl.stream);
    ws_impl.basis_cache.prepare(
        ctx.obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*auto_schwarz=*/nullptr,
        rsh_full, rsh_erf, rsh_omega, ws_impl.stream, req_sb_deriv);
}

RikSidePair alloc_rik_side_pair(bool sym_metric, std::size_t elems, GpuScratchScope& scope)
{
    RikSidePair buf;
    buf.d_R = scope.alloc<double>(elems);
    buf.d_L = sym_metric ? buf.d_R : scope.alloc<double>(elems);
    return buf;
}

// Uploads the MO columns `[m0, m0 + sub_nmo)` and partitions the aux basis into chunks.
// Returns false if these columns are all zero.
bool load_rik_mo_block(
    const RikDeriv1Context& ctx,
    const double* C_mo,
    std::size_t nmo,
    std::size_t m0,
    std::size_t sub_nmo,
    GpuScratchScope& mo_scope,
    RikMoBlock& mo)
{
    const std::size_t nbf = ctx.obs_basis.nbf();
    mo.nmo = sub_nmo;
    mo.ld_row = nbf * sub_nmo;
    mo.c_shell_l1 = compute_shell_mo_col_l1_max(ctx.obs_basis, C_mo, nmo, m0, m0 + sub_nmo);
    double max_c = 0.0;
    for (const double v : mo.c_shell_l1) max_c = std::max(max_c, v);
    if (!(max_c > 0.0)) return false;

    double* d_C_sub = mo_scope.alloc<double>(mo.ld_row);
    slice_matrix_cols_to_device_ptr(
        C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, d_C_sub, mo_scope.stream());
    mo.d_C = d_C_sub;

    mo.aux_chunks = partition_aux_chunks(ctx.aux_basis, mo.ld_row, kMaxRikAsymBtildeDoubles);
    if (mo.aux_chunks.size() == 1u) {
        mo.kept_bt = alloc_rik_side_pair(
            ctx.sym_metric, mo.aux_chunks[0].nbf_chunk * mo.ld_row, mo_scope);
    }
    return true;
}

// Copies `M[P, Q]`, or `M[Q, P]` if `transposed`, for `P` in `[p_begin, p_begin + p_cnt)` and
// `Q` in `ch_q` to the row-major `tile[P, Q]`.
void copy_metric_tile(
    const double* M,
    std::size_t naux,
    bool transposed,
    std::size_t p_begin,
    std::size_t p_cnt,
    const AuxChunkSpan& ch_q,
    std::vector<double>& tile)
{
    tile.resize(p_cnt * ch_q.nbf_chunk);
    for (std::size_t pr = 0; pr < p_cnt; ++pr) {
        const std::size_t p = p_begin + pr;
        double* dst_row = tile.data() + pr * ch_q.nbf_chunk;
        if (!transposed) {
            std::copy_n(M + p * naux + ch_q.bf_begin, ch_q.nbf_chunk, dst_row);
            continue;
        }
        for (std::size_t qr = 0; qr < ch_q.nbf_chunk; ++qr) {
            dst_row[qr] = M[(ch_q.bf_begin + qr) * naux + p];
        }
    }
}

// Forms `B_tilde_R[P] = sum_Q M[P, Q] B[Q]` and, unless `M` is symmetric,
// `B_tilde_L[P] = sum_Q M[Q, P] B[Q]` for the rows `P` of `ch_p`.
void build_rik_b_tilde(
    RikDeriv1Context& ctx,
    const RikMoBlock& mo,
    const AuxChunkSpan& ch_p,
    const RikSidePair& bt)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    cudaStream_t stream = ws_impl.stream;
    const std::size_t ld_row = mo.ld_row;
    const Df3cRshContext& scr = ctx.scr_3c_d0;

    if (!ctx.same_3c_caches) prepare_rik_deriv1_3c_caches(ctx, ctx.ev_3c_d0);

    const std::size_t p_tile_cap = std::max<std::size_t>(
        1u, std::min(kRikMetricTileRows,
                     kMaxRikAsymBtildeDoubles / std::max<std::size_t>(1u, ld_row)));

    for (std::size_t cq = 0; cq < mo.aux_chunks.size(); ++cq) {
        GpuScratchScope cq_scope(ws_impl.scratch_arena, stream);
        const AuxChunkSpan& ch_q = mo.aux_chunks[cq];
        double* d_B_q = cq_scope.alloc<double>(ch_q.nbf_chunk * ld_row);
        eval_df3c_half_transform_chunk_to_device(
            ctx.aux_basis, ctx.obs_basis, ch_q.sh_begin, ch_q.sh_end,
            scr.sb, scr.sb_scale, scr.use_sb, scr.eff_cutoff,
            mo.c_shell_l1.data(), scr.rsh, scr.prescale, mo.nmo,
            d_B_q, ctx.ws, mo.d_C);

        const double beta = (cq > 0u) ? 1.0 : 0.0;
        double* d_m_tile = cq_scope.alloc<double>(p_tile_cap * ch_q.nbf_chunk);
        for (std::size_t p0 = 0; p0 < ch_p.nbf_chunk; p0 += p_tile_cap) {
            const std::size_t p_cnt = std::min(p_tile_cap, ch_p.nbf_chunk - p0);
            auto accumulate_tile = [&](bool transposed, double* d_bt) {
                copy_metric_tile(
                    ctx.metric_inv_aux, ctx.aux_basis.nbf(), transposed,
                    ch_p.bf_begin + p0, p_cnt, ch_q, ctx.host_m_tile);
                cq_scope.copy_h2d(d_m_tile, ctx.host_m_tile.data(), ctx.host_m_tile.size());
                launch_gpu_dgemm(
                    /*trans_a=*/false,
                    /*trans_b=*/false,
                    p_cnt, ld_row, ch_q.nbf_chunk,
                    1.0,
                    d_m_tile, ch_q.nbf_chunk,
                    d_B_q, ld_row,
                    beta,
                    d_bt + p0 * ld_row, ld_row,
                    stream);
            };
            accumulate_tile(/*transposed=*/false, bt.d_R);
            if (!ctx.sym_metric) accumulate_tile(/*transposed=*/true, bt.d_L);
        }
    }
}

// Returns `B_tilde` of the aux chunk `ch`: the kept one, or a new one that lives in `scope`.
RikSidePair get_rik_b_tilde(
    RikDeriv1Context& ctx,
    RikMoBlock& mo,
    const AuxChunkSpan& ch,
    GpuScratchScope& scope)
{
    const bool keep = (mo.aux_chunks.size() == 1u);
    if (keep && mo.kept_bt_ready) return mo.kept_bt;
    const RikSidePair bt = keep
        ? mo.kept_bt
        : alloc_rik_side_pair(ctx.sym_metric, ch.nbf_chunk * mo.ld_row, scope);
    build_rik_b_tilde(ctx, mo, ch, bt);
    mo.kept_bt_ready = keep;
    return bt;
}

// `K^{(x)}[mu, nu] += sum_{P, m} (B^{(x)}[P, mu, m] * B_tilde_R[P, nu, m]
//                              + B_tilde_L[P, mu, m] * B^{(x)}[P, nu, m])`
void add_rik_deriv1_3c_term(
    RikDeriv1Context& ctx,
    const RikCoordWindow& win,
    RikMoBlock& mo)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    cudaStream_t stream = ws_impl.stream;
    const std::size_t nbf = ctx.obs_basis.nbf();
    const std::size_t ld_row = mo.ld_row;
    const Df3cRshContext& scr = ctx.scr_3c_d1;

    for (const AuxChunkSpan& ch_p : mo.aux_chunks) {
        GpuScratchScope cp_scope(ws_impl.scratch_arena, stream);
        const RikSidePair bt = get_rik_b_tilde(ctx, mo, ch_p, cp_scope);
        if (!ctx.same_3c_caches) prepare_rik_deriv1_3c_caches(ctx, ctx.ev_3c_d1);

        const auto sub_chunks = partition_aux_chunks(
            ctx.aux_basis, ch_p.sh_begin, ch_p.sh_end, ld_row, kMaxRikD1WindowDoubles);
        for (const AuxChunkSpan& sub : sub_chunks) {
            const std::size_t bt_off = (sub.bf_begin - ch_p.bf_begin) * ld_row;
            const std::size_t step_nc = std::max<std::size_t>(
                1u, std::min(win.size(),
                             kMaxRikD1WindowDoubles /
                                 std::max<std::size_t>(1u, sub.nbf_chunk * ld_row)));

            for (std::size_t c0 = win.begin; c0 < win.end; c0 += step_nc) {
                GpuScratchScope d1_scope(ws_impl.scratch_arena, stream);
                const std::size_t c1 = std::min(win.end, c0 + step_nc);
                const std::size_t nc = c1 - c0;
                double* d_B_d1 = d1_scope.alloc<double>(nc * sub.nbf_chunk * ld_row);
                eval_df3c_half_transform_deriv1_chunk_to_device(
                    ctx.aux_basis, ctx.obs_basis,
                    c0, c1, sub.sh_begin, sub.sh_end,
                    scr.sb, scr.sb_scale, scr.use_sb, scr.eff_cutoff,
                    mo.c_shell_l1.data(), scr.rsh, scr.prescale, mo.d_C, mo.nmo,
                    d_B_d1, ctx.ws);

                double* d_K = win.d_K + (c0 - win.begin) * nbf * nbf;
                launch_gpu_rik_outer_accum(
                    nc, sub.nbf_chunk, nbf,
                    mo.nmo, 0u, mo.nmo, 0u, mo.nmo,
                    +1.0,
                    /*broadcast_a=*/false, /*broadcast_b=*/true,
                    d_B_d1,
                    bt.d_R + bt_off,
                    d_K, stream);
                launch_gpu_rik_outer_accum(
                    nc, sub.nbf_chunk, nbf,
                    mo.nmo, 0u, mo.nmo, 0u, mo.nmo,
                    +1.0,
                    /*broadcast_a=*/true, /*broadcast_b=*/false,
                    bt.d_L + bt_off,
                    d_B_d1,
                    d_K, stream);
            }
        }
    }
}

// Evaluates `d_G[ax, R, S] = d(R|S) / dR_ax` for `R` in `ch_r` and `S` in `ch_s`, skipping
// shell pairs on one atom and pairs that do not contribute to `win`. If both ranges are the
// same, each pair is evaluated once and mirrored with the opposite sign.
// Returns false, leaving `d_G` untouched, if no pair remains.
bool eval_rik_deriv1_2c_block(
    RikDeriv1Context& ctx,
    const RikCoordWindow& win,
    const AuxChunkSpan& ch_r,
    const AuxChunkSpan& ch_s,
    double* d_G)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    cudaStream_t stream = ws_impl.stream;
    const BasisContext& aux_basis = ctx.aux_basis;
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& aux_cache = ws_impl.aux_cache_b;
    const Df2cRshContext& scr = ctx.scr_2c_d1;
    const bool diag = (ch_r.sh_begin == ch_s.sh_begin && ch_r.sh_end == ch_s.sh_end);

    DfTaskWaveLauncher<Df2cTask>& waves = ctx.waves_2c;
    waves.clear();
    for (int p = ch_r.sh_begin; p < ch_r.sh_end; ++p) {
        const int atom_p = aux_basis.shell_atom(p);
        const bool p_active = win.overlaps_atom(atom_p);
        if (!diag && !p_active) continue;
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        const int row_off =
            static_cast<int>(aux_sh2bf[static_cast<std::size_t>(p)] - ch_r.bf_begin);

        const int q_end = diag ? p : ch_s.sh_end;
        for (int q = ch_s.sh_begin; q < q_end; ++q) {
            const int atom_q = aux_basis.shell_atom(q);
            if (atom_p == atom_q) continue;
            if (!p_active && !win.overlaps_atom(atom_q)) continue;
            const auto& sq = aux_cache.host_shells[static_cast<std::size_t>(q)];
            if (sq.nprim_pairs <= 0) continue;
            if (scr.use_sb) {
                const double bnd = scr.sb->max_aux_pair_bound_d1(p, q);
                if (bnd * scr.sb_scale * scr.abs_ps < scr.eff_cutoff) continue;
            }
            const int col_off =
                static_cast<int>(aux_sh2bf[static_cast<std::size_t>(q)] - ch_s.bf_begin);
            Df2cTask tk{};
            tk.p = p;
            tk.q = q;
            tk.row_off = row_off;
            tk.col_off = col_off;
            tk.mirror_row_off = diag ? col_off : -1;
            tk.mirror_col_off = diag ? row_off : -1;
            if (sp.l + sq.l <= 3) {
                waves.push_tier1(tk);
            } else {
                waves.push_tier2(tk);
            }
        }
    }
    if (waves.size() == 0) return false;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    waves.flush(
        ws_impl.scratch_arena, stream,
        [&](const Df2cTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
            const unsigned int grid = static_cast<unsigned int>(
                (n_t1 + static_cast<std::size_t>(kDfRikDeriv1Threads) - 1u) /
                static_cast<std::size_t>(kDfRikDeriv1Threads));
            df_2c_deriv1_slot0_tier1_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                d_t1, static_cast<int>(n_t1),
                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                ch_r.nbf_chunk, ch_s.nbf_chunk,
                scr.rsh, scr.prescale, tables_view, d_G);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        },
        [&](const Df2cTask* d_t2, std::size_t n_t2, int, GpuScratchScope&) {
            const unsigned int max_sm_blocks =
                static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
            const unsigned int grid = std::min(static_cast<unsigned int>(n_t2), max_sm_blocks);
            df_2c_deriv1_slot0_tier2_kernel<<<grid, kDfRikDeriv1Threads, 0, stream>>>(
                d_t2, static_cast<int>(n_t2),
                aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                ch_r.nbf_chunk, ch_s.nbf_chunk,
                scr.rsh, scr.prescale, tables_view, d_G);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        });
    return true;
}

// `K^{(x)}[mu, nu] -= sum_{R, m} (B_tilde_L[R, mu, m] * U_R[ax, R, nu, m]
//                              + U_L[ax, R, mu, m] * B_tilde_R[R, nu, m])`
// over the rows `R` of `ch_r` that belong to the atom of `x`.
void scatter_rik_deriv1_2c_term(
    const RikDeriv1Context& ctx,
    const RikCoordWindow& win,
    const RikMoBlock& mo,
    const AuxChunkSpan& ch_r,
    const RikSidePair& bt,
    const RikSidePair& u)
{
    cudaStream_t stream = GpuInternalAccess::impl(ctx.ws).stream;
    const BasisContext& aux_basis = ctx.aux_basis;
    const std::size_t nbf = ctx.obs_basis.nbf();
    const std::size_t u_plane = ch_r.nbf_chunk * mo.ld_row;

    int sh0 = ch_r.sh_begin;
    while (sh0 < ch_r.sh_end) {
        const int atom = aux_basis.shell_atom(sh0);
        int sh1 = sh0 + 1;
        while (sh1 < ch_r.sh_end && aux_basis.shell_atom(sh1) == atom) ++sh1;
        if (atom >= 0) {
            const std::size_t bt_off =
                (aux_basis.shell2bf()[static_cast<std::size_t>(sh0)] - ch_r.bf_begin) * mo.ld_row;
            const std::size_t r_cnt = aux_basis.shell_range_nbf(sh0, sh1);
            for (std::size_t ax = 0; ax < 3u; ++ax) {
                const auto x = static_cast<std::size_t>(3 * atom) + ax;
                if (x < win.begin || x >= win.end) continue;
                const std::size_t u_off = ax * u_plane + bt_off;
                double* d_Kx = win.d_K + (x - win.begin) * nbf * nbf;
                launch_gpu_rik_outer_accum(
                    1u, r_cnt, nbf,
                    mo.nmo, 0u, mo.nmo, 0u, mo.nmo,
                    -1.0,
                    /*broadcast_a=*/false, /*broadcast_b=*/false,
                    bt.d_L + bt_off,
                    u.d_R + u_off,
                    d_Kx, stream);
                launch_gpu_rik_outer_accum(
                    1u, r_cnt, nbf,
                    mo.nmo, 0u, mo.nmo, 0u, mo.nmo,
                    -1.0,
                    /*broadcast_a=*/false, /*broadcast_b=*/false,
                    u.d_L + u_off,
                    bt.d_R + bt_off,
                    d_Kx, stream);
            }
        }
        sh0 = sh1;
    }
}

// `K^{(x)} -= B_tilde_L V^{(x)} B_tilde_R^T` by way of
// `U[ax, R] = sum_S d(R|S)/dR_ax * B_tilde[S]`.
void add_rik_deriv1_2c_term(
    RikDeriv1Context& ctx,
    const RikCoordWindow& win,
    RikMoBlock& mo)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    cudaStream_t stream = ws_impl.stream;
    const BasisContext& aux_basis = ctx.aux_basis;
    const std::size_t max_aux_sh_dim = max_aux_shell_size(aux_basis, 0, aux_basis.nshells());
    const std::size_t ld_row = mo.ld_row;

    for (std::size_t cr = 0; cr < mo.aux_chunks.size(); ++cr) {
        const AuxChunkSpan& ch_r = mo.aux_chunks[cr];
        bool any_active_atom = false;
        for (int p = ch_r.sh_begin; p < ch_r.sh_end && !any_active_atom; ++p) {
            any_active_atom = win.overlaps_atom(aux_basis.shell_atom(p));
        }
        if (!any_active_atom) continue;

        GpuScratchScope cr_scope(ws_impl.scratch_arena, stream);
        const RikSidePair bt_r = get_rik_b_tilde(ctx, mo, ch_r, cr_scope);
        const std::size_t u_plane = ch_r.nbf_chunk * ld_row;
        RikSidePair u;
        u.d_R = cr_scope.zero<double>(3u * u_plane);
        u.d_L = ctx.sym_metric ? u.d_R : cr_scope.zero<double>(3u * u_plane);

        const std::size_t s_naux_cap = std::max<std::size_t>(
            max_aux_sh_dim,
            kMaxRik2cBlockDoubles / std::max<std::size_t>(1u, 3u * ch_r.nbf_chunk));
        for (std::size_t cs = 0; cs < mo.aux_chunks.size(); ++cs) {
            GpuScratchScope cs_scope(ws_impl.scratch_arena, stream);
            const AuxChunkSpan& ch_s = mo.aux_chunks[cs];
            const RikSidePair bt_s =
                (cs == cr) ? bt_r : get_rik_b_tilde(ctx, mo, ch_s, cs_scope);

            const auto sub_chunks = partition_aux_chunks(
                aux_basis, ch_s.sh_begin, ch_s.sh_end, 1u, s_naux_cap);
            for (const AuxChunkSpan& sub : sub_chunks) {
                GpuScratchScope s_scope(ws_impl.scratch_arena, stream);
                const std::size_t g_plane = ch_r.nbf_chunk * sub.nbf_chunk;
                double* d_G = s_scope.zero<double>(3u * g_plane);
                if (!eval_rik_deriv1_2c_block(ctx, win, ch_r, sub, d_G)) continue;

                const std::size_t bt_off = (sub.bf_begin - ch_s.bf_begin) * ld_row;
                auto accumulate_u = [&](std::size_t ax, const double* d_bt, double* d_u) {
                    launch_gpu_dgemm(
                        /*trans_a=*/false,
                        /*trans_b=*/false,
                        ch_r.nbf_chunk, ld_row, sub.nbf_chunk,
                        1.0,
                        d_G + ax * g_plane, sub.nbf_chunk,
                        d_bt + bt_off, ld_row,
                        1.0,
                        d_u + ax * u_plane, ld_row,
                        stream);
                };
                for (std::size_t ax = 0; ax < 3u; ++ax) {
                    accumulate_u(ax, bt_s.d_R, u.d_R);
                    if (!ctx.sym_metric) accumulate_u(ax, bt_s.d_L, u.d_L);
                }
            }
        }

        scatter_rik_deriv1_2c_term(ctx, win, mo, ch_r, bt_r, u);
    }
}

}  // namespace

}  // namespace detail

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
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const detail::RikDeriv1Meta meta = detail::validate_rik_deriv1_args(
        ev_3c_d0, ev_3c_d1, ev_2c_d1, coord_begin, coord_end,
        metric_inv_aux, C_mo, nmo, K_deriv_out, cutoff);
    const BasisContext& aux_basis = *meta.aux_basis;
    const BasisContext& obs_basis = *meta.obs_basis;
    const std::size_t nbf2 = meta.nbf2;
    if (meta.out_elems > 0) std::fill_n(K_deriv_out, meta.out_elems, 0.0);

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

    if (meta.out_elems == 0 || meta.naux == 0 || nmo == 0) return;
    const bool need_3c_d1 = detail::is_nonzero_rsh_evaluator(ev_3c_d1, rf1, re1, rw1);
    const bool need_2c_d1 =
        (ev_2c_d1 != nullptr) && detail::is_nonzero_rsh_evaluator(*ev_2c_d1, rf2, re2, rw2);
    if (!detail::is_nonzero_rsh_evaluator(ev_3c_d0, rf0, re0, rw0)) return;
    if (!need_3c_d1 && !need_2c_d1) return;

    detail::RikDeriv1Context ctx{ws, ev_3c_d0, ev_3c_d1, aux_basis, obs_basis, metric_inv_aux};
    ctx.sym_metric = detail::is_exact_symmetric_host_matrix(metric_inv_aux, meta.naux);
    ctx.same_3c_caches =
        (ev_3c_d0.precision() == ev_3c_d1.precision() &&
         ev_3c_d0.cartesian_shell_normalization() == ev_3c_d1.cartesian_shell_normalization() &&
         ev_3c_d0.solid_harmonics_ordering() == ev_3c_d1.solid_harmonics_ordering() &&
         ev_3c_d0.schwarz_bounds() == ev_3c_d1.schwarz_bounds() &&
         rf0 == rf1 && re0 == re1 && rw0 == rw1);
    ctx.scr_3c_d0.prepare_screening(
        ev_3c_d0, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rf0, re0, rw0, /*allow_auto_sb=*/true);
    if (need_3c_d1) {
        ctx.scr_3c_d1.prepare_screening(
            ev_3c_d1, aux_basis, obs_basis, /*deriv_order=*/1, cutoff,
            rf1, re1, rw1, /*allow_auto_sb=*/true);
    }
    if (need_2c_d1) {
        ctx.scr_2c_d1.prepare_screening(
            *ev_2c_d1, aux_basis, /*deriv_order=*/1, cutoff,
            rf2, re2, rw2, /*allow_auto_sb=*/true);
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    detail::prepare_rik_deriv1_3c_caches(ctx, ev_3c_d0);
    if (ws_impl.basis_cache.host_shell_pairs.empty()) return;
    if (need_2c_d1) {
        ws_impl.aux_cache_b.prepare(
            aux_basis, ev_2c_d1->precision(),
            ev_2c_d1->cartesian_shell_normalization(),
            ev_2c_d1->solid_harmonics_ordering(),
            stream);
    }

    const std::size_t coord_step = std::max<std::size_t>(
        1u, std::min(coord_end - coord_begin, detail::kMaxRikD1WindowDoubles / nbf2));
    // MO columns per block: `B_tilde` of the whole aux basis, or else of its largest shell,
    // has to fit into `kMaxRikAsymBtildeDoubles`.
    const std::size_t full_plane = meta.naux * meta.nbf;
    const std::size_t bt_plane = (full_plane <= detail::kMaxRikAsymBtildeDoubles)
        ? full_plane
        : detail::max_aux_shell_size(aux_basis, 0, aux_basis.nshells()) * meta.nbf;
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, detail::kMaxRikAsymBtildeDoubles / bt_plane));

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += coord_step) {
        detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
        detail::RikCoordWindow win;
        win.begin = c0;
        win.end = std::min(coord_end, c0 + coord_step);
        win.d_K = win_scope.zero<double>(win.size() * nbf2);

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
            detail::GpuScratchScope mo_scope(ws_impl.scratch_arena, stream);
            detail::RikMoBlock mo;
            if (!detail::load_rik_mo_block(
                    ctx, C_mo, nmo, m0, std::min(mo_step, nmo - m0), mo_scope, mo)) {
                continue;
            }
            if (need_3c_d1) detail::add_rik_deriv1_3c_term(ctx, win, mo);
            if (need_2c_d1) detail::add_rik_deriv1_2c_term(ctx, win, mo);
        }

        win_scope.copy_d2h(
            K_deriv_out + (c0 - coord_begin) * nbf2, win.d_K, win.size() * nbf2);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
