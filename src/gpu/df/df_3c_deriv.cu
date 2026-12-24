// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`BraKet::xs_xx` / `BraKet::xx_xs`) first- and
// second-derivative (`deriv_order` in `{1, 2}`) block evaluation GPU kernels
// and chunk launcher.

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/ao_transform.cuh"
#include "df/df_kernels.cuh"
#include "core/driver_common.hpp"
#include "df/df_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kDfTier2Threads = 128;
inline constexpr std::size_t kMaxDfDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

struct Df3cD1BlockAccumPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    double* cart6;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        const double (&two_a)[3]) noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < ncart3;
             idx += kDfTier2Threads) {
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                meta.c0, meta.step_c[meta.c0], two_a[meta.c0],
                meta.c1, meta.step_c[meta.c1], two_a[meta.c1],
                vx, vy, vz, d6);
            for (int s = 0; s < 6; ++s) {
                cart6[s * ncart3 + idx] += d6[s];
            }
        }
    }
};

struct Df3cD2BlockAccumPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    double* cart21;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        const double (&two_a)[3]) noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < ncart3;
             idx += kDfTier2Threads) {
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            accumulate_df3c_d2_elem_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                meta.c0, meta.step_c[meta.c0], two_a[meta.c0],
                meta.c1, meta.step_c[meta.c1], two_a[meta.c1],
                vx, vy, vz, ncart3, idx, cart21);
        }
    }
};

__device__ void transform_3c_slot_inplace_block_device(
    int lp,
    int l_hi,
    int l_lo,
    GpuAxisMode mp,
    GpuAxisMode m_hi,
    GpuAxisMode m_lo,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ slot_buf,
    double* __restrict__ s_xform)
{
    const double* cur = block_transform_3axis_scaled_device(
        lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, ftab, slot_buf, s_xform);
    if (cur != slot_buf) {
        const int total_out =
            gpu_axis_output_dim(lp, mp) *
            gpu_axis_output_dim(l_hi, m_hi) *
            gpu_axis_output_dim(l_lo, m_lo);
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            slot_buf[idx] = cur[idx];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-1 kernel (`lP + l_hi + l_lo <= 2`, 1 thread = 1 triplet)
// Max `ncart3` for `L_total <= 2` is `max(6*1*1, 3*3*1) = 9`, so `cart6[54]`,
// and max extended VRR size is `3 * 2 * 2 = 12 <= 16`.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_3c_d1_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 9];
    double xform_tmp[9];
    evaluate_3c_d1_serial_device<16>(
        tasks[tid], aux_on_bra, aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables, n2, n3, set_vol, cart6, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-2 kernel (`lP + l_hi + l_lo > 2`, `l_aux <= 6, l_obs <= 5`,
// 1 block = 1 triplet, `nsets = 9`).
// Static shared memory: `(3*392 + 6*512 + 512 + 36)*8 + 4` = 37.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d1_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart6_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 512;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart6[6 * kSmallCartCap];
    __shared__ double s_small_tmp[kSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart6 =
            (ncart3 <= kSmallCartCap)
                ? s_small_cart6
                : (d_cart6_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCap)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 6 * ncart3; idx += kDfTier2Threads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        Df3cD1BlockAccumPolicy policy{meta, n_lo, n_hi * n_lo, ncart3, cart6};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode m_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const GpuAxisMode m_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 6; ++s) {
            transform_3c_slot_inplace_block_device(
                lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, *tables.fused_xform,
                cart6 + s * ncart3, xform_tmp);
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[meta.c0];
        const int slot_k1 = out_slot_of_canon[meta.c1];
        const int slot_dr = out_slot_of_canon[meta.drop_c];

        for (int ax = 0; ax < 3; ++ax) {
            const double* v0 = cart6 + (0 + ax) * ncart3;
            const double* v1 = cart6 + (3 + ax) * ncart3;
            double* dst_k0 = d_out + static_cast<std::size_t>(3 * slot_k0 + ax) * set_vol;
            double* dst_k1 = d_out + static_cast<std::size_t>(3 * slot_k1 + ax) * set_vol;
            double* dst_dr = d_out + static_cast<std::size_t>(3 * slot_dr + ax) * set_vol;

            for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
                const double g0 = v0[idx];
                const double g1 = v1[idx];
                const double gd = -(g0 + g1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g0, dst_k0);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g1, dst_k1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gd, dst_dr);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-1 kernel (`lp + l_hi + l_lo <= 1`, `ncart3 <= 3`, 1 thread/triplet)
// Max extended VRR size is `3 * 2 * 3 = 18 <= 24`. Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_3c_d2_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart21[21 * 3];
    double xform_tmp[3];
    evaluate_3c_d2_serial_device<24>(
        tasks[tid], aux_on_bra,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables,
        n2, n3, set_vol,
        cart21, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-2 kernel (`l_aux <= 5, l_obs <= 4`, `nsets = 45`)
// Static shared memory: `(1176 + 3024 + 144 + 32) * 8 + 4` = 35,012 B (`34.19 KB < 48 KB`).
// ---------------------------------------------------------------------------
inline constexpr int kSmallCartCapD2 = 144;

__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d2_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart21_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart21[21 * kSmallCartCapD2];
    __shared__ double s_small_tmp[kSmallCartCapD2];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const Df3cRysMeta meta = make_df3c_rys_meta<2>(lp, l_hi, l_lo);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart21 =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_cart21
                : (d_cart21_scratch + static_cast<std::size_t>(blockIdx.x) * 21u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 21 * ncart3; idx += kDfTier2Threads) {
            cart21[idx] = 0.0;
        }
        __syncthreads();

        Df3cD2BlockAccumPolicy policy{meta, n_lo, n_hi * n_lo, ncart3, cart21};
        for_each_df3c_rys_vrr_root_device<2>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode m_hi = static_cast<GpuAxisMode>(s_hi.axis_mode);
        const GpuAxisMode m_lo = static_cast<GpuAxisMode>(s_lo.axis_mode);
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 21; ++s) {
            transform_3c_slot_inplace_block_device(
                lp, l_hi, l_lo, mp, m_hi, m_lo, prescale, *tables.fused_xform,
                cart21 + s * ncart3, xform_tmp);
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[meta.c0];
        const int slot_k1 = out_slot_of_canon[meta.c1];
        const int slot_dr = out_slot_of_canon[meta.drop_c];

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_df3c_d2_hess45_elem_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, n2, n3, set_vol,
                cart21, ncart3, idx, slot_k0, slot_k1, slot_dr, d_out);
        }
        __syncthreads();
    }
}

}  // namespace

void launch_df3c_block_deriv_chunk_gpu(
    int deriv,
    bool is_xs_xx,
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_beg,
    int aux_end,
    int aux_full_beg,
    int obs1_beg,
    int obs1_end,
    int obs2_beg,
    int obs2_end,
    std::size_t bf_aux_base,
    std::size_t bf_obs1_base,
    std::size_t bf_obs2_base,
    const SchwarzBounds* sb,
    ScreeningMethod scr_method,
    bool use_ln_scr,
    double eff_cutoff,
    double ln_cut,
    const double* aux_ln_est,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t n2,
    std::size_t n3,
    std::size_t chunk_vol,
    double* d_dst,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const double abs_ps = std::abs(prescale);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    const auto& obs_sh2bf = obs_basis.shell2bf();
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_host_shells = obs_basis.shells();

    std::vector<Df3cTask> tier1_tasks;
    std::vector<Df3cTask> tier2_tasks;
    int max_tier2_ncart3 = 0;

    for (int o1 = obs1_beg; o1 < obs1_end; ++o1) {
        const auto io1 = static_cast<std::size_t>(o1);
        const int r_o1 = static_cast<int>(obs_sh2bf[io1] - bf_obs1_base);

        for (int o2 = obs2_beg; o2 < obs2_end; ++o2) {
            const int p_hi = std::max(o1, o2);
            const int p_lo = std::min(o1, o2);
            const std::size_t tri =
                static_cast<std::size_t>(p_hi) *
                    (static_cast<std::size_t>(p_hi) + 1u) / 2u +
                static_cast<std::size_t>(p_lo);
            const int pair_idx = obs_cache.host_tri_to_pair_idx[tri];
            if (pair_idx < 0) continue;

            double obs_est = 0.0;
            if (use_ln_scr) {
                obs_est = estimate_pair_ln_scr(
                    obs_host_shells[io1],
                    obs_host_shells[static_cast<std::size_t>(o2)],
                    scr_method);
                if (obs_est < ln_cut) continue;
            }

            const auto io2 = static_cast<std::size_t>(o2);
            const int r_o2 = static_cast<int>(obs_sh2bf[io2] - bf_obs2_base);
            const std::uint8_t swapped = (o1 < o2) ? 1u : 0u;

            const int l_hi = obs_host_shells[static_cast<std::size_t>(p_hi)].contr[0].l;
            const int l_lo = obs_host_shells[static_cast<std::size_t>(p_lo)].contr[0].l;
            const int nc_obs = gpu_ncart(l_hi) * gpu_ncart(l_lo);

            for (int sa = aux_beg; sa < aux_end; ++sa) {
                const auto ia = static_cast<std::size_t>(sa);
                const auto& sp = aux_cache.host_shells[ia];
                if (sp.nprim_pairs <= 0) continue;

                if (eff_cutoff > 0.0) {
                    if (sb != nullptr) {
                        if (deriv == 1) {
                            if (sb->has_aux() && sb->has_deriv1() &&
                                sb->has_aux_deriv1() &&
                                sb->max_triplet_bound_d1(sa, o1, o2) * abs_ps <
                                    eff_cutoff) {
                                continue;
                            }
                        } else if (deriv == 2) {
                            if (sb->has_aux() && sb->has_deriv2() &&
                                sb->has_aux_deriv2() &&
                                sb->max_triplet_bound_d2(sa, o1, o2) * abs_ps <
                                    eff_cutoff) {
                                continue;
                            }
                        }
                    } else if (use_ln_scr) {
                        const double ae =
                            aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)];
                        if (!pass_ln_pair(ae, obs_est, ln_cut)) continue;
                    }
                }

                const int r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
                Df3cTask t{};
                t.aux_sh = sa;
                t.obs_pair_idx = pair_idx;
                t.r1 = is_xs_xx ? r_aux : r_o1;
                t.r2 = is_xs_xx ? r_o1 : r_o2;
                t.r3 = is_xs_xx ? r_o2 : r_aux;
                t.mirror_r_o1 = -1;
                t.mirror_r_o2 = -1;
                t.swapped_obs = swapped;

                const int l_tot = sp.l + l_hi + l_lo;
                const int tier1_limit = (deriv == 1) ? 2 : 1;
                if (l_tot <= tier1_limit) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                    max_tier2_ncart3 =
                        std::max(max_tier2_ncart3, gpu_ncart(sp.l) * nc_obs);
                }
            }
        }
    }

    const std::size_t n_t1 = tier1_tasks.size();
    const std::size_t n_t2 = tier2_tasks.size();
    if (n_t1 + n_t2 == 0) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    std::vector<Df3cTask> all_tasks;
    all_tasks.reserve(n_t1 + n_t2);
    all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
    all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
    Df3cTask* d_tasks = scratch.upload(all_tasks.data(), all_tasks.size());

    constexpr std::size_t kMax3cDerivLaunch = 16u * 1024u * 1024u;
    if (deriv == 1) {
        for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax3cDerivLaunch) {
            const std::size_t sub = std::min(kMax3cDerivLaunch, n_t1 - t0);
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
            df_3c_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks + t0,
                static_cast<int>(sub),
                is_xs_xx,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                rsh, prescale, tables_view,
                n2, n3, chunk_vol, d_dst);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const std::size_t max_d1_blocks = static_cast<std::size_t>(
                std::max(1, 16 * ws_impl.multi_processor_count));
            std::size_t cap_blocks = std::min<std::size_t>(n_t2, max_d1_blocks);
            std::size_t stride = 0;
            double* d_cart = nullptr;
            double* d_xform = nullptr;
            if (max_tier2_ncart3 > 512) {
                stride = static_cast<std::size_t>(max_tier2_ncart3);
                const std::size_t mem_cap = std::max<std::size_t>(
                    1u, kMaxDfDeviceDoubles / (7u * stride));
                cap_blocks = std::min(cap_blocks, mem_cap);
            }
            const unsigned int grid = static_cast<unsigned int>(cap_blocks);
            if (stride > 0) {
                d_cart = scratch.alloc<double>(static_cast<std::size_t>(grid) * 6u * stride);
                d_xform = scratch.alloc<double>(static_cast<std::size_t>(grid) * stride);
            }
            for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax3cDerivLaunch) {
                const std::size_t sub = std::min(kMax3cDerivLaunch, n_t2 - t0);
                const unsigned int sub_grid = static_cast<unsigned int>(
                    std::min<std::size_t>(sub, static_cast<std::size_t>(grid)));
                df_3c_d1_tier2_kernel<<<sub_grid, kDfTier2Threads, 0, stream>>>(
                    d_tasks + n_t1 + t0,
                    static_cast<int>(sub),
                    is_xs_xx,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    n2, n3, chunk_vol,
                    d_cart, d_xform, stride,
                    d_dst);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
    } else {
        for (std::size_t t0 = 0; t0 < n_t1; t0 += kMax3cDerivLaunch) {
            const std::size_t sub = std::min(kMax3cDerivLaunch, n_t1 - t0);
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
            df_3c_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks + t0,
                static_cast<int>(sub),
                is_xs_xx,
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                rsh, prescale, tables_view,
                n2, n3, chunk_vol, d_dst);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            std::size_t cap_blocks = std::min<std::size_t>(
                n_t2, static_cast<std::size_t>(max_tier2_blocks));
            std::size_t stride = 0;
            double* d_cart = nullptr;
            double* d_xform = nullptr;
            if (max_tier2_ncart3 > kSmallCartCapD2) {
                stride = static_cast<std::size_t>(max_tier2_ncart3);
                const std::size_t mem_cap = std::max<std::size_t>(
                    1u, kMaxDfDeviceDoubles / (22u * stride));
                cap_blocks = std::min(cap_blocks, mem_cap);
            }
            const unsigned int grid = static_cast<unsigned int>(cap_blocks);
            if (stride > 0) {
                d_cart = scratch.alloc<double>(static_cast<std::size_t>(grid) * 21u * stride);
                d_xform = scratch.alloc<double>(static_cast<std::size_t>(grid) * stride);
            }
            for (std::size_t t0 = 0; t0 < n_t2; t0 += kMax3cDerivLaunch) {
                const std::size_t sub = std::min(kMax3cDerivLaunch, n_t2 - t0);
                const unsigned int sub_grid = static_cast<unsigned int>(
                    std::min<std::size_t>(sub, static_cast<std::size_t>(grid)));
                df_3c_d2_tier2_kernel<<<sub_grid, kDfTier2Threads, 0, stream>>>(
                    d_tasks + n_t1 + t0,
                    static_cast<int>(sub),
                    is_xs_xx,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    n2, n3, chunk_vol,
                    d_cart, d_xform, stride,
                    d_dst);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
