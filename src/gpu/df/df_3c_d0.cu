// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting (`BraKet::xs_xx` / `BraKet::xx_xs`, `deriv_order == 0`)
// Rys fallback & post-symmetrization kernels, multi-regime bucket dispatcher,
// `eval_df3c_block_d0_strip_to_device`, and public `compute3c_block`.

#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/ao_transform.cuh"
#include "df/df_3c_d0_common.cuh"
#include "df/df_batch_half_kernels.cuh"
#include "df/df_kernels.cuh"
#include "core/driver_common.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "core/md_block_kernels.cuh"
#include "df/df_drivers.hpp"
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

struct Df3cD0BlockAccumPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    double* buf0;

    __device__ inline void operator()(
        const double* __restrict__ vx,
        const double* __restrict__ vy,
        const double* __restrict__ vz,
        const double (&/*two_a*/)[3]) noexcept
    {
        for (int idx = static_cast<int>(threadIdx.x);
             idx < ncart3;
             idx += kDfTier2Threads) {
            const int ia = idx / nh_nl;
            const int rem = idx % nh_nl;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, rem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, rem % n_lo);
            const double x = vx[cl.lx * meta.s_l + ch.lx * meta.s_k + cp.lx];
            const double y = vy[cl.ly * meta.s_l + ch.ly * meta.s_k + cp.ly];
            const double z = vz[cl.lz * meta.s_l + ch.lz * meta.s_k + cp.lz];
            buf0[idx] = std::fma(x * y, z, buf0[idx]);
        }
    }
};

// Scales device orbital-pair screening values by `max(d_c_shell_l1[i], d_c_shell_l1[j])`
// asynchronously on stream (used by zero-copy `*_device` RI-K / half-transform drivers).
__global__ void df_3c_scale_obs_cands_by_mo_l1_kernel(
    Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const double* __restrict__ d_c_shell_l1)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= num_obs) return;
    const GpuShellPairEntry kp = obs_pairs[obs_cands[idx].obs_pair_idx];
    const double ci = d_c_shell_l1[kp.i];
    const double cj = d_c_shell_l1[kp.j];
    obs_cands[idx].scr_val *= (ci > cj ? ci : cj);
}

// Coalesced shared-memory `32x32` tiled transpose-symmetrize kernel for large
// symmetric `BraKet::xs_xx` (`[n_aux, n_obs, n_obs]`) DF tensors: copies strictly
// lower triangle (`r > c`) into strictly upper triangle (`c < r`) so all 3c
// kernels only emit 100% coalesced lower-triangle writes.
__global__ __launch_bounds__(256)
void df_3c_symmetrize_lower_to_upper_kernel(
    double* __restrict__ d_out,
    int n_obs,
    int n_aux,
    int n_tiles)
{
    __shared__ double s_tile[32][33];
    const int tri = static_cast<int>(blockIdx.x);
    int tile_row =
        static_cast<int>((std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
    while ((tile_row + 1) * (tile_row + 2) / 2 <= tri) ++tile_row;
    while (tile_row * (tile_row + 1) / 2 > tri) --tile_row;
    const int tile_col = tri - tile_row * (tile_row + 1) / 2;
    if (tile_row >= n_tiles || tile_col > tile_row) return;

    const int row0 = tile_row * 32;
    const int col0 = tile_col * 32;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const std::size_t n_obs_sz = static_cast<std::size_t>(n_obs);
    const std::size_t plane_stride = n_obs_sz * n_obs_sz;

    for (int p = static_cast<int>(blockIdx.y);
         p < n_aux;
         p += static_cast<int>(gridDim.y)) {
        double* plane = d_out + static_cast<std::size_t>(p) * plane_stride;
        const int c = col0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int r = row0 + ty + j;
            if (r < n_obs && c < n_obs) {
                s_tile[ty + j][tx] =
                    plane[static_cast<std::size_t>(r) * n_obs_sz +
                          static_cast<std::size_t>(c)];
            }
        }
        __syncthreads();

        const int out_c = row0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int out_r = col0 + ty + j;
            if (out_r < n_obs && out_c < n_obs && out_r < out_c) {
                plane[static_cast<std::size_t>(out_r) * n_obs_sz +
                      static_cast<std::size_t>(out_c)] = s_tile[tx][ty + j];
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` device-screened 2D low-L kernel (`1 <= L <= 4`):
// `ncart3 <= 54` (`(p|pp)`/`(s|dd)`/`(p|dp)`), `prod_l1 <= 12` (`VrrCap = 12`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void df_3c_d0_low_l_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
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
    double* __restrict__ d_out)
{
    const int obs_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (obs_idx >= num_obs) return;

    const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
    const int step_y = static_cast<int>(gridDim.y * blockDim.y);

    for (int aux_idx = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
         aux_idx < num_aux;
         aux_idx += step_y) {
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }
        Df3cTask t{};
        t.aux_sh = ac.aux_sh;
        t.obs_pair_idx = oc.obs_pair_idx;
        t.r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        t.r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        t.r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;
        t.mirror_r_o1 = oc.mirror_r_o1;
        t.mirror_r_o2 = oc.mirror_r_o2;
        t.swapped_obs = oc.swapped_obs;

        double buf0[54];
        double buf1[54];
        evaluate_3c_d0_serial_device<12>(
            t, aux_on_bra, aux_shells, aux_prim_pairs,
            obs_shells, obs_pairs, obs_prim_pairs,
            rsh, prescale, tables, n2, n3, buf0, buf1, d_out);
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` device-screened 2D high-L Rys fallback kernel
// (`l_P > 4` or `l_hi > 4` or `L > 10` or `nherm_cd * dim_cd > 4116`, e.g. `h..k` shells
//  or Cartesian `(f,f)`), operating directly on `(aux_cands, obs_cands)` without
// host `Df3cTask` expansion and without a tight `2*SM` block cap!
// Static shared memory: 33.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d0_high_l_2d_kernel(
    const Df3cAuxCandD0* __restrict__ aux_cands,
    int num_aux,
    const Df3cObsPairCandD0* __restrict__ obs_cands,
    int num_obs,
    bool aux_on_bra,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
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
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 1536;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kSmallCartCap];
    __shared__ double s_small1[kSmallCartCap];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;

    DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
    const std::size_t total_pairs =
        static_cast<std::size_t>(num_obs) * static_cast<std::size_t>(num_aux);

    for (std::size_t flat_idx = static_cast<std::size_t>(blockIdx.x);
         flat_idx < total_pairs;
         flat_idx += static_cast<std::size_t>(gridDim.x)) {
        const int obs_idx = static_cast<int>(flat_idx / static_cast<std::size_t>(num_aux));
        const int aux_idx = static_cast<int>(flat_idx % static_cast<std::size_t>(num_aux));
        const Df3cObsPairCandD0 oc = obs_cands[obs_idx];
        const Df3cAuxCandD0 ac = aux_cands[aux_idx];
        if (!pass_d0_pair_screen_device(scr_mode, ac.scr_val, oc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }

        const GpuAuxShellEntry sp = aux_shells[ac.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[oc.obs_pair_idx];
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

        double* buf0 = (ncart3 <= kSmallCartCap)
                           ? s_small0
                           : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = (ncart3 <= kSmallCartCap)
                           ? s_small1
                           : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfTier2Threads) {
            buf0[idx] = 0.0;
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
        Df3cD0BlockAccumPolicy policy{meta, n_lo, n_hi * n_lo, ncart3, buf0};
        for_each_df3c_rys_vrr_root_device<0>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const double* cur = block_transform_3axis_scaled_device(
            lp, l_hi, l_lo,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform, buf0, buf1);

        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;
        const bool swapped = (oc.swapped_obs != 0u);
        const int r1 = aux_on_bra ? ac.r_aux : oc.r_o1;
        const int r2 = aux_on_bra ? oc.r_o1 : oc.r_o2;
        const int r3 = aux_on_bra ? oc.r_o2 : ac.r_aux;

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                r1, r2, r3, oc.mirror_r_o1, oc.mirror_r_o2,
                n2, n3, idx, cur[idx], d_out);
        }
        __syncthreads();
    }
}

// Shared bucketed 3c `d0` dispatcher used by BOTH `rys_or_general_compute3c_block_gpu`
// (`deriv == 0`) and `eval_df3c_block_d0_strip_to_device`.
void launch_df3c_d0_bucket_pairs(
    GpuWorkspaceImpl& ws_impl,
    GpuScratchScope& scratch,
    const std::vector<Df3cAuxBucketD0>& active_aux_bkts,
    const std::vector<Df3cObsBucketD0>& active_obs_bkts,
    const Df3cAuxCandD0* d_aux_cands,
    const Df3cObsPairCandD0* d_obs_cands,
    bool aux_on_bra,
    bool skip_host_bucket_screen,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuRshParams& rsh,
    double prescale,
    std::size_t n2,
    std::size_t n3,
    double* d_dst)
{
    cudaStream_t stream = ws_impl.stream;
    const auto& aux_cache = ws_impl.aux_cache_a;
    auto& obs_cache = ws_impl.basis_cache;
    const GpuMathTablesView tables_view = *ws_impl.tables;

    bool need_obs_e_cache = false;
    for (const auto& ab : active_aux_bkts) {
        for (const auto& ob : active_obs_bkts) {
            if (!skip_host_bucket_screen &&
                !pass_d0_pair_screen_device(
                    scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                continue;
            }
            const int l_cd = ob.l_hi + ob.l_lo;
            const int L = ab.lp + l_cd;
            if (L >= 1 && l_cd >= 1 && ab.lp <= 4 &&
                ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10) {
                need_obs_e_cache = true;
                break;
            }
        }
        if (need_obs_e_cache) break;
    }
    const bool have_obs_e_cache =
        need_obs_e_cache && obs_cache.ensure_e_tilde_cache(tables_view, stream);
    const std::int64_t* obs_e_offsets =
        have_obs_e_cache ? obs_cache.d_pair_e_offsets.data() : nullptr;
    const double* obs_e_tilde =
        have_obs_e_cache ? obs_cache.d_e_tilde.data() : nullptr;

    const unsigned int max_high_l_blocks = static_cast<unsigned int>(
        std::max(1, 32 * ws_impl.multi_processor_count));
    double* d_high_cart = nullptr;
    double* d_high_xform = nullptr;
    std::size_t alloc_high_elems = 0;

    for (const auto& ab : active_aux_bkts) {
        for (const auto& ob : active_obs_bkts) {
            if (!skip_host_bucket_screen &&
                !pass_d0_pair_screen_device(
                    scr_mode, ab.max_scr, ob.max_scr, abs_ps, scr_thresh)) {
                continue;
            }

            const Df3cAuxCandD0* d_ab = d_aux_cands + ab.offset;
            const Df3cObsPairCandD0* d_ob = d_obs_cands + ob.offset;
            const int l_cd = ob.l_hi + ob.l_lo;
            const int L = ab.lp + l_cd;
            const int e_cd_sz = gpu_num_hermite(l_cd) * ob.dim_cd;

            if (L == 0) {
                launch_df_3c_d0_sss(
                    stream, d_ab, ab.count, d_ob, ob.count, aux_on_bra,
                    scr_mode, abs_ps, scr_thresh, aux_cache, obs_cache,
                    rsh, prescale, tables_view, n2, n3, d_dst);
            } else if (try_launch_df_3c_d0_fast_md(
                           ws_impl.scratch_arena, stream,
                           d_ab, ab.count, ab.lp, ab.mode_p, ab.dim_p,
                           d_ob, ob.count, ob.max_nprim,
                           ob.l_hi, ob.mode_hi, ob.l_lo, ob.mode_lo, ob.dim_cd,
                           aux_on_bra, scr_mode, abs_ps, scr_thresh,
                           aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
                           rsh, prescale, tables_view, n2, n3, d_dst)) {
            } else if (L <= 4) {
                const dim3 block(16u, 8u);
                const unsigned int gx = static_cast<unsigned int>((ob.count + 15) / 16);
                const unsigned int gy = std::min<unsigned int>(
                    65535u, static_cast<unsigned int>((ab.count + 7) / 8));
                df_3c_d0_low_l_2d_kernel<<<dim3(gx, gy), block, 0, stream>>>(
                    d_ab, ab.count, d_ob, ob.count, aux_on_bra,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view, n2, n3, d_dst);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (ab.lp <= 4 && ob.l_hi <= 4 && ob.l_lo <= 4 && L <= 10 &&
                       ob.dim_cd <= 64 && e_cd_sz <= kDfHermiteMaxECdDoubles) {
                launch_df_3c_d0_hermite_tiled(
                    stream, ab, ob, d_ab, d_ob, aux_on_bra,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache, obs_cache, obs_e_offsets, obs_e_tilde,
                    rsh, prescale, tables_view, n2, n3, d_dst);
            } else {
                const std::size_t n_pairs =
                    static_cast<std::size_t>(ob.count) * static_cast<std::size_t>(ab.count);
                const int ncart3 = gpu_ncart(ab.lp) * ob.ncart_cd;
                unsigned int grid = static_cast<unsigned int>(
                    std::min<std::size_t>(n_pairs, max_high_l_blocks));
                std::size_t stride = 0;
                if (ncart3 > 1536) {
                    stride = static_cast<std::size_t>(ncart3);
                    const unsigned int mem_cap = static_cast<unsigned int>(
                        std::max<std::size_t>(1u, kMaxDfDeviceDoubles / (2u * stride)));
                    grid = std::min(grid, mem_cap);
                    const std::size_t need = static_cast<std::size_t>(grid) * stride;
                    if (need > alloc_high_elems) {
                        d_high_cart = scratch.alloc<double>(need);
                        d_high_xform = scratch.alloc<double>(need);
                        alloc_high_elems = need;
                    }
                }
                df_3c_d0_high_l_2d_kernel<<<grid, kDfTier2Threads, 0, stream>>>(
                    d_ab, ab.count, d_ob, ob.count, aux_on_bra,
                    scr_mode, abs_ps, scr_thresh,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    n2, n3,
                    d_high_cart, d_high_xform, stride,
                    d_dst);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
}

}  // namespace

void rys_or_general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller = out_is_device
        ? "libaoint::gpu::compute3c_block_device"
        : "libaoint::gpu::compute3c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const std::size_t nsets = ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const bool zero_op = ev.is_zero_operator();

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& ctx1 = ev.bra_basis();
    const BasisContext& ctx2 = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const BasisContext& ctx3 = ev.ket_basis();

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);

    const std::size_t n23 = checked_mul_size(n2, n3, caller);
    const std::size_t vol = checked_mul_size(n1, n23, caller);
    const std::size_t total_elems = checked_mul_size(nsets, vol, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_compute3c_block_gpu(
            ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
            out_or_d_out, out_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const SchwarzBounds* sb = ev.schwarz_bounds();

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
        sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/(
            (deriv == 2 && sb != nullptr && sb->has_deriv2()) ? 2
          : ((deriv == 1 && sb != nullptr && sb->has_deriv1()) ? 1 : 0)));

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    const int aux_full_beg = is_xs_xx ? s1_begin : s3_begin;
    const int aux_full_end = is_xs_xx ? s1_end : s3_end;
    std::vector<double> aux_ln_est;
    if (use_ln_scr) {
        const auto& a_shells = aux_basis.shells();
        aux_ln_est.resize(static_cast<std::size_t>(aux_full_end - aux_full_beg));
        for (int sa = aux_full_beg; sa < aux_full_end; ++sa) {
            aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)] =
                estimate_unit_ln_scr(a_shells[static_cast<std::size_t>(sa)], scr_method);
        }
    }

    const auto& sh2bf1 = ctx1.shell2bf();
    const auto& sh2bf2 = ctx2.shell2bf();
    const auto& sh2bf3 = ctx3.shell2bf();
    const std::size_t bf1_base = sh2bf1[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = sh2bf2[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = sh2bf3[static_cast<std::size_t>(s3_begin)];

    const bool single_pass = out_is_device || (total_elems <= kMaxDfDeviceDoubles);

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = s1_end;
        if (!single_pass) {
            next_s1 = cur_s1 + 1;
            while (next_s1 < s1_end) {
                const std::size_t rows1 = ctx1.shell_range_nbf(cur_s1, next_s1 + 1);
                if (nsets * rows1 * n23 > kMaxDfDeviceDoubles) break;
                ++next_s1;
            }
        }

        const std::size_t chunk_n1 = ctx1.shell_range_nbf(cur_s1, next_s1);
        const std::size_t chunk_vol = chunk_n1 * n23;
        const std::size_t chunk_total = nsets * chunk_vol;
        const std::size_t bf1_chunk_base = sh2bf1[static_cast<std::size_t>(cur_s1)];

        const int obs1_beg = is_xs_xx ? s2_begin : cur_s1;
        const int obs1_end = is_xs_xx ? s2_end : next_s1;
        const int obs2_beg = is_xs_xx ? s3_begin : s2_begin;
        const int obs2_end = is_xs_xx ? s3_end : s2_end;
        const int aux_beg = is_xs_xx ? cur_s1 : s3_begin;
        const int aux_end = is_xs_xx ? next_s1 : s3_end;

        const std::size_t bf_obs1_base = is_xs_xx ? bf2_base : bf1_chunk_base;
        const std::size_t bf_obs2_base = is_xs_xx ? bf3_base : bf2_base;
        const std::size_t bf_aux_base = is_xs_xx ? bf1_chunk_base : bf3_base;
        const auto& obs_sh2bf = obs_basis.shell2bf();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_host_shells = obs_basis.shells();

        const bool use_pair_sym = (deriv == 0) && single_pass;
        const int ov_begin = std::max(obs1_beg, obs2_beg);
        const int ov_end = std::min(obs1_end, obs2_end);

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_dst = nullptr;
        if (out_is_device) {
            d_dst = out_or_d_out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_dst, 0, chunk_total * sizeof(double), stream));
        } else {
            d_dst = chunk_scope.zero<double>(chunk_total);
        }

        if (deriv == 0) {
            // Fast O(N_aux + N_obs^2) host bucketed candidate setup + 2D device-screened
            // tiled Hermite / low-L kernels (eliminates O(N_aux * N_obs^2) host task loop!).
            const bool has_sb_d0 = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());
            const GpuD0ScreenMode scr_mode =
                has_sb_d0 ? GpuD0ScreenMode::schwarz
                          : (use_ln_scr ? GpuD0ScreenMode::ln_est : GpuD0ScreenMode::none);
            const double scr_thresh =
                has_sb_d0 ? eff_cutoff : (use_ln_scr ? ln_cut : 0.0);

            std::array<std::vector<Df3cAuxCandD0>, 32> aux_bkt_vecs;
            for (int sa = aux_beg; sa < aux_end; ++sa) {
                const auto ia = static_cast<std::size_t>(sa);
                const auto& sp = aux_cache.host_shells[ia];
                if (sp.nprim_pairs <= 0) continue;

                double sv = 0.0;
                if (has_sb_d0) {
                    sv = sb->aux_schwarz_norm(sa);
                    if (!(sv * abs_ps > 0.0)) continue;
                } else if (use_ln_scr) {
                    sv = aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)];
                    if (sv < ln_cut) continue;
                }

                Df3cAuxCandD0 ac{};
                ac.aux_sh = sa;
                ac.r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
                ac.scr_val = sv;
                const int b_id = sp.l * 4 + static_cast<int>(sp.axis_mode);
                aux_bkt_vecs[static_cast<std::size_t>(b_id)].push_back(ac);
            }

            auto df_nprim_tier = [](int np) noexcept -> int {
                if (np <= 1) return 0;
                if (np <= 2) return 1;
                if (np <= 4) return 2;
                if (np <= 8) return 3;
                return 4;
            };

            std::vector<Df3cAuxBucketD0> active_aux_bkts;
            std::vector<Df3cAuxCandD0> flat_aux_cands;
            flat_aux_cands.reserve(static_cast<std::size_t>(aux_end - aux_beg));
            const auto* d_aux_host_shells = aux_cache.host_shells.data();
            for (int b_id = 0; b_id < 32; ++b_id) {
                auto& vec = aux_bkt_vecs[static_cast<std::size_t>(b_id)];
                if (vec.empty()) continue;
                if (vec.size() > 1) {
                    std::stable_sort(
                        vec.begin(), vec.end(),
                        [&](const Df3cAuxCandD0& a, const Df3cAuxCandD0& b) noexcept {
                            return df_nprim_tier(d_aux_host_shells[a.aux_sh].nprim_pairs) <
                                   df_nprim_tier(d_aux_host_shells[b.aux_sh].nprim_pairs);
                        });
                }
                double max_sv_aux = 0.0;
                for (const auto& ac : vec) {
                    if (ac.scr_val > max_sv_aux) max_sv_aux = ac.scr_val;
                }
                const int lp = b_id / 4;
                const auto mode_p = static_cast<GpuAxisMode>(b_id % 4);
                Df3cAuxBucketD0 info{};
                info.lp = lp;
                info.mode_p = mode_p;
                info.dim_p = gpu_axis_output_dim(lp, mode_p);
                info.offset = static_cast<int>(flat_aux_cands.size());
                info.count = static_cast<int>(vec.size());
                info.max_scr = max_sv_aux;
                flat_aux_cands.insert(flat_aux_cands.end(), vec.begin(), vec.end());
                active_aux_bkts.push_back(info);
            }

            if (!flat_aux_cands.empty()) {
                std::vector<std::vector<Df3cObsPairCandD0>> obs_bkt_vecs(784);
                std::vector<int> non_empty_obs_ids;
                non_empty_obs_ids.reserve(32);

                const bool use_post_sym_planes =
                    is_xs_xx && use_pair_sym &&
                    (obs1_beg == obs2_beg) && (obs1_end == obs2_end) &&
                    (n2 == n3) && (n2 >= 64u) && (chunk_total >= (1u << 20));

                const auto* d_obs_host_pairs = obs_cache.host_shell_pairs.data();
                for (int o1 = obs1_beg; o1 < obs1_end; ++o1) {
                    const auto io1 = static_cast<std::size_t>(o1);
                    const int r_o1 = static_cast<int>(obs_sh2bf[io1] - bf_obs1_base);
                    const bool o1_in_ov = use_pair_sym && (o1 >= ov_begin && o1 < ov_end);

                    for (int o2 = obs2_beg; o2 < obs2_end; ++o2) {
                        const bool both_in_ov = o1_in_ov && (o2 >= ov_begin && o2 < ov_end);
                        if (both_in_ov && o2 > o1) continue;

                        const int p_hi = std::max(o1, o2);
                        const int p_lo = std::min(o1, o2);
                        const std::size_t tri =
                            static_cast<std::size_t>(p_hi) *
                                (static_cast<std::size_t>(p_hi) + 1u) / 2u +
                            static_cast<std::size_t>(p_lo);
                        const int pair_idx = obs_cache.host_tri_to_pair_idx[tri];
                        if (pair_idx < 0) continue;

                        double sv = 0.0;
                        if (has_sb_d0) {
                            sv = d_obs_host_pairs[pair_idx].schwarz_norm;
                            if (!(sv > 0.0)) continue;
                        } else if (use_ln_scr) {
                            sv = estimate_pair_ln_scr(
                                obs_host_shells[io1],
                                obs_host_shells[static_cast<std::size_t>(o2)],
                                scr_method);
                            if (sv < ln_cut) continue;
                        }

                        const auto io2 = static_cast<std::size_t>(o2);
                        const bool emit_inline_mirror =
                            both_in_ov && (o1 != o2) && !use_post_sym_planes;
                        Df3cObsPairCandD0 oc{};
                        oc.obs_pair_idx = pair_idx;
                        oc.r_o1 = r_o1;
                        oc.r_o2 = static_cast<int>(obs_sh2bf[io2] - bf_obs2_base);
                        oc.mirror_r_o1 = emit_inline_mirror
                            ? static_cast<int>(obs_sh2bf[io2] - bf_obs1_base)
                            : -1;
                        oc.mirror_r_o2 = emit_inline_mirror
                            ? static_cast<int>(obs_sh2bf[io1] - bf_obs2_base)
                            : -1;
                        oc.swapped_obs = (o1 < o2) ? 1u : 0u;
                        oc.scr_val = sv;

                        const Shell& sh_hi = obs_host_shells[static_cast<std::size_t>(p_hi)];
                        const Shell& sh_lo = obs_host_shells[static_cast<std::size_t>(p_lo)];
                        const int l_hi = sh_hi.contr[0].l;
                        const int l_lo = sh_lo.contr[0].l;
                        const auto mode_hi = (l_hi <= 0)
                            ? GpuAxisMode::xl_cartesian
                            : (sh_hi.contr[0].pure
                                   ? (obs_cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                                                    : GpuAxisMode::pure_standard)
                                   : (obs_cache.cached_cart_norm ==
                                              CartesianShellNormalization::uniform
                                          ? GpuAxisMode::uniform_cartesian
                                          : GpuAxisMode::xl_cartesian));
                        const auto mode_lo = (l_lo <= 0)
                            ? GpuAxisMode::xl_cartesian
                            : (sh_lo.contr[0].pure
                                   ? (obs_cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                                                    : GpuAxisMode::pure_standard)
                                   : (obs_cache.cached_cart_norm ==
                                              CartesianShellNormalization::uniform
                                          ? GpuAxisMode::uniform_cartesian
                                          : GpuAxisMode::xl_cartesian));

                        const int key_hi = l_hi * 4 + static_cast<int>(mode_hi);
                        const int key_lo = l_lo * 4 + static_cast<int>(mode_lo);
                        const int b_id = key_hi * 28 + key_lo;
                        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
                        if (vec.empty()) non_empty_obs_ids.push_back(b_id);
                        vec.push_back(oc);
                    }
                }

                if (!non_empty_obs_ids.empty()) {
                    std::sort(non_empty_obs_ids.begin(), non_empty_obs_ids.end());
                    std::vector<Df3cObsBucketD0> active_obs_bkts;
                    active_obs_bkts.reserve(non_empty_obs_ids.size());
                    std::vector<Df3cObsPairCandD0> flat_obs_cands;

                    for (const int b_id : non_empty_obs_ids) {
                        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
                        if (vec.size() > 1) {
                            std::stable_sort(
                                vec.begin(), vec.end(),
                                [&](const Df3cObsPairCandD0& a,
                                    const Df3cObsPairCandD0& b) noexcept {
                                    return df_nprim_tier(
                                               d_obs_host_pairs[a.obs_pair_idx].nprim_pairs) <
                                           df_nprim_tier(
                                               d_obs_host_pairs[b.obs_pair_idx].nprim_pairs);
                                });
                        }
                        const int key_hi = b_id / 28;
                        const int key_lo = b_id % 28;
                        const int l_hi = key_hi / 4;
                        const auto mode_hi = static_cast<GpuAxisMode>(key_hi % 4);
                        const int l_lo = key_lo / 4;
                        const auto mode_lo = static_cast<GpuAxisMode>(key_lo % 4);
                        const int dim_cd_val =
                            gpu_axis_output_dim(l_hi, mode_hi) *
                            gpu_axis_output_dim(l_lo, mode_lo);
                        const int ncart_cd_val = gpu_ncart(l_hi) * gpu_ncart(l_lo);

                        auto emit_obs_sub = [&](std::size_t sbeg, std::size_t send) {
                            if (sbeg >= send) return;
                            Df3cObsBucketD0 info{};
                            info.l_hi = l_hi;
                            info.mode_hi = mode_hi;
                            info.l_lo = l_lo;
                            info.mode_lo = mode_lo;
                            info.dim_cd = dim_cd_val;
                            info.ncart_cd = ncart_cd_val;
                            info.offset = static_cast<int>(flat_obs_cands.size());
                            info.count = static_cast<int>(send - sbeg);
                            int max_np = 0;
                            double max_sv = 0.0;
                            for (std::size_t idx = sbeg; idx < send; ++idx) {
                                const auto& item = vec[idx];
                                const int np = d_obs_host_pairs[item.obs_pair_idx].nprim_pairs;
                                if (np > max_np) max_np = np;
                                if (item.scr_val > max_sv) max_sv = item.scr_val;
                            }
                            info.max_nprim = max_np;
                            info.max_scr = max_sv;
                            flat_obs_cands.insert(
                                flat_obs_cands.end(),
                                vec.begin() + static_cast<std::ptrdiff_t>(sbeg),
                                vec.begin() + static_cast<std::ptrdiff_t>(send));
                            active_obs_bkts.push_back(info);
                        };

                        if (vec.size() >= 32u) {
                            std::size_t cut1 = 0;
                            while (cut1 < vec.size() &&
                                   d_obs_host_pairs[vec[cut1].obs_pair_idx].nprim_pairs <= 1) {
                                ++cut1;
                            }
                            std::size_t cut4 = cut1;
                            while (cut4 < vec.size() &&
                                   d_obs_host_pairs[vec[cut4].obs_pair_idx].nprim_pairs <= 4) {
                                ++cut4;
                            }
                            if (cut1 >= 8u && cut1 < vec.size()) {
                                emit_obs_sub(0u, cut1);
                                if ((cut4 - cut1) >= 8u && (vec.size() - cut4) >= 4u) {
                                    emit_obs_sub(cut1, cut4);
                                    emit_obs_sub(cut4, vec.size());
                                } else {
                                    emit_obs_sub(cut1, vec.size());
                                }
                            } else if (cut4 >= 8u && (vec.size() - cut4) >= 4u) {
                                emit_obs_sub(0u, cut4);
                                emit_obs_sub(cut4, vec.size());
                            } else {
                                emit_obs_sub(0u, vec.size());
                            }
                        } else {
                            emit_obs_sub(0u, vec.size());
                        }
                    }

                    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
                    Df3cAuxCandD0* d_aux_cands =
                        scratch.upload(flat_aux_cands.data(), flat_aux_cands.size());
                    Df3cObsPairCandD0* d_obs_cands =
                        scratch.upload(flat_obs_cands.data(), flat_obs_cands.size());

                    launch_df3c_d0_bucket_pairs(
                        ws_impl, scratch, active_aux_bkts, active_obs_bkts,
                        d_aux_cands, d_obs_cands, is_xs_xx,
                        /*skip_host_bucket_screen=*/false,
                        scr_mode, abs_ps, scr_thresh,
                        rsh, prescale, n2, n3, d_dst);

                    if (use_post_sym_planes) {
                        const int n_obs_i = static_cast<int>(n2);
                        const int n_aux_i = static_cast<int>(chunk_n1);
                        const int n_tiles = (n_obs_i + 31) / 32;
                        const unsigned int n_tri_tiles =
                            static_cast<unsigned int>(n_tiles * (n_tiles + 1) / 2);
                        const unsigned int gy_sym = std::min<unsigned int>(
                            65535u, static_cast<unsigned int>(n_aux_i));
                        if (n_tri_tiles > 0u && gy_sym > 0u) {
                            df_3c_symmetrize_lower_to_upper_kernel<<<
                                dim3(n_tri_tiles, gy_sym), dim3(32u, 8u), 0, stream>>>(
                                d_dst, n_obs_i, n_aux_i, n_tiles);
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }
                    }
                }
            }
        } else {
            launch_df3c_block_deriv_chunk_gpu(
                deriv, is_xs_xx, aux_basis, obs_basis,
                aux_beg, aux_end, aux_full_beg,
                obs1_beg, obs1_end, obs2_beg, obs2_end,
                bf_aux_base, bf_obs1_base, bf_obs2_base,
                sb, scr_method, use_ln_scr, eff_cutoff, ln_cut,
                aux_ln_est.empty() ? nullptr : aux_ln_est.data(),
                rsh, prescale, n2, n3, chunk_vol, d_dst, ws);
        }

        if (!out_is_device) {
            const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n23;
            if (single_pass) {
                chunk_scope.copy_d2h(out_or_d_out, d_dst, chunk_total);
            } else {
                for (std::size_t set = 0; set < nsets; ++set) {
                    chunk_scope.copy_d2h(
                        out_or_d_out + set * vol + r1_dst_off,
                        d_dst + set * chunk_vol,
                        chunk_vol);
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_s1 = next_s1;
    }
}

void eval_df3c_block_d0_strip_to_device(
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_sh_begin,
    int aux_sh_end,
    const SchwarzBounds* sb,
    double sb_scale,
    bool use_sb,
    double eff_cutoff,
    const double* host_c_shell_l1,
    const double* dev_c_shell_l1,
    const GpuRshParams& rsh,
    double prescale,
    double* d_3c_strip,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const std::size_t strip_naux = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t total_elems = strip_naux * nbf * nbf;
    if (total_elems == 0) return;

    LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_3c_strip, 0, total_elems * sizeof(double), stream));

    auto& aux_cache = ws_impl.aux_cache_a;
    auto& obs_cache = ws_impl.basis_cache;
    if (obs_cache.host_shell_pairs.empty()) return;

    const double abs_ps = std::abs(prescale);
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const bool has_sb_d0 =
        use_sb && (eff_cutoff > 0.0) && (sb != nullptr) && sb->has_aux();
    const bool have_dev_l1 = has_sb_d0 && (host_c_shell_l1 == nullptr) && (dev_c_shell_l1 != nullptr);
    const GpuD0ScreenMode scr_mode =
        has_sb_d0 ? GpuD0ScreenMode::schwarz : GpuD0ScreenMode::none;
    const double scr_thresh = has_sb_d0 ? eff_cutoff : 0.0;

    const auto& aux_sh2bf = aux_basis.shell2bf();
    const auto& obs_sh2bf = obs_basis.shell2bf();
    const std::size_t bf_aux_base = aux_sh2bf[static_cast<std::size_t>(aux_sh_begin)];

    std::array<std::vector<Df3cAuxCandD0>, 32> aux_bkt_vecs;
    for (int sa = aux_sh_begin; sa < aux_sh_end; ++sa) {
        const auto ia = static_cast<std::size_t>(sa);
        const auto& sp = aux_cache.host_shells[ia];
        if (sp.nprim_pairs <= 0) continue;

        double sv = 0.0;
        if (has_sb_d0) {
            sv = sb->aux_schwarz_norm(sa);
            if (!(sv * abs_ps > 0.0)) continue;
        }
        Df3cAuxCandD0 ac{};
        ac.aux_sh = sa;
        ac.r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
        ac.scr_val = sv;
        const int b_id = sp.l * 4 + static_cast<int>(sp.axis_mode);
        aux_bkt_vecs[static_cast<std::size_t>(b_id)].push_back(ac);
    }

    std::vector<Df3cAuxBucketD0> active_aux_bkts;
    std::vector<Df3cAuxCandD0> flat_aux_cands;
    flat_aux_cands.reserve(static_cast<std::size_t>(aux_sh_end - aux_sh_begin));
    for (int b_id = 0; b_id < 32; ++b_id) {
        auto& vec = aux_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (vec.empty()) continue;
        if (has_sb_d0 && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const Df3cAuxCandD0& a, const Df3cAuxCandD0& b) noexcept {
                    return a.scr_val > b.scr_val;
                });
        }
        const int lp = b_id / 4;
        const auto mode_p = static_cast<GpuAxisMode>(b_id % 4);
        Df3cAuxBucketD0 info{};
        info.lp = lp;
        info.mode_p = mode_p;
        info.dim_p = gpu_axis_output_dim(lp, mode_p);
        info.offset = static_cast<int>(flat_aux_cands.size());
        info.count = static_cast<int>(vec.size());
        info.max_scr = vec.front().scr_val;
        flat_aux_cands.insert(flat_aux_cands.end(), vec.begin(), vec.end());
        active_aux_bkts.push_back(info);
    }
    if (flat_aux_cands.empty()) return;

    std::vector<std::vector<Df3cObsPairCandD0>> obs_bkt_vecs(784);
    std::vector<int> non_empty_obs_ids;
    non_empty_obs_ids.reserve(32);

    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        if (kp.nprim_pairs <= 0) continue;
        const int o1 = kp.i;
        const int o2 = kp.j;
        const auto io1 = static_cast<std::size_t>(o1);
        const auto io2 = static_cast<std::size_t>(o2);

        double c_fac = 1.0;
        if (host_c_shell_l1 != nullptr) {
            c_fac = std::max(host_c_shell_l1[io1], host_c_shell_l1[io2]);
            if (!(c_fac > 0.0)) continue;
        }
        double sv = 0.0;
        if (has_sb_d0) {
            sv = sb->schwarz_norm(o1, o2) * sb_scale * c_fac;
            if (!(sv > 0.0)) continue;
        }

        const auto& s_hi = obs_cache.host_shells[io1];
        const auto& s_lo = obs_cache.host_shells[io2];
        Df3cObsPairCandD0 oc{};
        oc.obs_pair_idx = pair_idx;
        oc.r_o1 = static_cast<int>(obs_sh2bf[io1]);
        oc.r_o2 = static_cast<int>(obs_sh2bf[io2]);
        oc.mirror_r_o1 = (o1 != o2) ? oc.r_o2 : -1;
        oc.mirror_r_o2 = (o1 != o2) ? oc.r_o1 : -1;
        oc.swapped_obs = 0u;
        oc.scr_val = sv;

        const int key_hi = s_hi.l * 4 + static_cast<int>(s_hi.axis_mode);
        const int key_lo = s_lo.l * 4 + static_cast<int>(s_lo.axis_mode);
        const int b_id = key_hi * 28 + key_lo;
        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (vec.empty()) non_empty_obs_ids.push_back(b_id);
        vec.push_back(oc);
    }
    if (non_empty_obs_ids.empty()) return;

    std::sort(non_empty_obs_ids.begin(), non_empty_obs_ids.end());
    std::vector<Df3cObsBucketD0> active_obs_bkts;
    active_obs_bkts.reserve(non_empty_obs_ids.size());
    std::vector<Df3cObsPairCandD0> flat_obs_cands;

    for (const int b_id : non_empty_obs_ids) {
        auto& vec = obs_bkt_vecs[static_cast<std::size_t>(b_id)];
        if (has_sb_d0 && !have_dev_l1 && vec.size() > 1) {
            std::stable_sort(
                vec.begin(), vec.end(),
                [](const Df3cObsPairCandD0& a, const Df3cObsPairCandD0& b) noexcept {
                    return a.scr_val > b.scr_val;
                });
        }
        const int key_hi = b_id / 28;
        const int key_lo = b_id % 28;
        const int l_hi = key_hi / 4;
        const auto mode_hi = static_cast<GpuAxisMode>(key_hi % 4);
        const int l_lo = key_lo / 4;
        const auto mode_lo = static_cast<GpuAxisMode>(key_lo % 4);

        Df3cObsBucketD0 info{};
        info.l_hi = l_hi;
        info.mode_hi = mode_hi;
        info.l_lo = l_lo;
        info.mode_lo = mode_lo;
        info.dim_cd =
            gpu_axis_output_dim(l_hi, mode_hi) * gpu_axis_output_dim(l_lo, mode_lo);
        info.ncart_cd = gpu_ncart(l_hi) * gpu_ncart(l_lo);
        info.offset = static_cast<int>(flat_obs_cands.size());
        info.count = static_cast<int>(vec.size());
        int max_np = 0;
        for (const auto& item : vec) {
            const int np =
                obs_cache.host_shell_pairs[static_cast<std::size_t>(item.obs_pair_idx)].nprim_pairs;
            if (np > max_np) max_np = np;
        }
        info.max_nprim = max_np;
        info.max_scr = have_dev_l1 ? std::numeric_limits<double>::infinity() : vec.front().scr_val;
        flat_obs_cands.insert(flat_obs_cands.end(), vec.begin(), vec.end());
        active_obs_bkts.push_back(info);
    }

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    Df3cAuxCandD0* d_aux_cands = scratch.upload(flat_aux_cands.data(), flat_aux_cands.size());
    Df3cObsPairCandD0* d_obs_cands = scratch.upload(flat_obs_cands.data(), flat_obs_cands.size());

    if (have_dev_l1) {
        const unsigned int n_obs_u = static_cast<unsigned int>(flat_obs_cands.size());
        const unsigned int grid = (n_obs_u + 127u) / 128u;
        df_3c_scale_obs_cands_by_mo_l1_kernel<<<grid, 128u, 0, stream>>>(
            d_obs_cands, static_cast<int>(n_obs_u),
            obs_cache.d_shell_pairs.data(), dev_c_shell_l1);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    launch_df3c_d0_bucket_pairs(
        ws_impl, scratch, active_aux_bkts, active_obs_bkts,
        d_aux_cands, d_obs_cands, /*aux_on_bra=*/true,
        /*skip_host_bucket_screen=*/have_dev_l1,
        scr_mode, abs_ps, scr_thresh,
        rsh, prescale, nbf, nbf, d_3c_strip);
}

}  // namespace detail

void compute3c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute3c_block_gpu(
        ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

}  // namespace libaoint::gpu
