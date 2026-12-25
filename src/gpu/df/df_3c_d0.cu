// SPDX-License-Identifier: Apache-2.0
//
// 3-center density-fitting blocks (`BraKet::xs_xx` / `BraKet::xx_xs`): Rys
// fallback & post-symmetrization kernels, multi-regime bucket dispatcher and
// candidate lists for `deriv_order == 0`, the driver of `compute3c_block` for
// `deriv_order` in `{0, 1, 2}`, and `eval_df3c_block_d0_strip_to_device`.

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
#include <stdexcept>
#include <string>
#include <utility>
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

// ---------------------------------------------------------------------------
// Candidate lists of the two `d0` drivers below: aux shells `P` and orbital pairs `(i j)`,
// `i >= j`, in buckets of equal angular momenta and output conventions
// ---------------------------------------------------------------------------

// Bucket keys: `4 * l + axis_mode` for a shell, the keys of `i` and `j` combined for a pair.
inline constexpr int kNumDf3cAuxKeys = 4 * (LIBAOINT_MAX_AM_FITTING + 1);
inline constexpr int kNumDf3cObsShellKeys = 4 * (kGpuMaxL + 1);
inline constexpr int kNumDf3cObsPairKeys = kNumDf3cObsShellKeys * kNumDf3cObsShellKeys;

// How `pass_d0_pair_screen_device` judges `(P | i j)` by the `scr_val` of `P` and of `(i j)`.
struct Df3cScreeningD0 {
    GpuD0ScreenMode mode = GpuD0ScreenMode::none;
    double abs_ps = 1.0;  // |prescale|
    double thresh = 0.0;
};

// Shells `[begin, end)`; `bf_base` is the first basis function of `begin`.
struct Df3cShellRange {
    int begin = 0;
    int end = 0;
    std::size_t bf_base = 0;
};

Df3cShellRange make_df3c_shell_range(const BasisContext& basis, int begin, int end)
{
    return {begin, end, basis.shell2bf()[static_cast<std::size_t>(begin)]};
}

// Aux shells by bucket key.
using Df3cAuxGroupsD0 = std::array<std::vector<Df3cAuxCandD0>, kNumDf3cAuxKeys>;

// Orbital pairs with the same bucket key.
struct Df3cObsGroupD0 {
    int key = 0;
    std::vector<Df3cObsPairCandD0> cands;
};

// Divides orbital pairs into groups. Few of the possible keys occur in a call, so that only the
// groups in use are created.
class Df3cObsGrouperD0 {
public:
    Df3cObsGrouperD0() { group_of_key_.fill(-1); }

    void add(const GpuShellData& sh_i, const GpuShellData& sh_j, const Df3cObsPairCandD0& oc)
    {
        const int key_i = sh_i.l * 4 + static_cast<int>(sh_i.axis_mode);
        const int key_j = sh_j.l * 4 + static_cast<int>(sh_j.axis_mode);
        const int key = key_i * kNumDf3cObsShellKeys + key_j;
        int& group = group_of_key_[static_cast<std::size_t>(key)];
        if (group < 0) {
            group = static_cast<int>(groups_.size());
            groups_.push_back({key, {}});
        }
        groups_[static_cast<std::size_t>(group)].cands.push_back(oc);
    }

    // Hands over the groups in the order of their keys.
    std::vector<Df3cObsGroupD0> take_groups()
    {
        std::sort(
            groups_.begin(), groups_.end(),
            [](const Df3cObsGroupD0& a, const Df3cObsGroupD0& b) noexcept {
                return a.key < b.key;
            });
        return std::move(groups_);
    }

private:
    std::vector<Df3cObsGroupD0> groups_;
    std::array<int, kNumDf3cObsPairKeys> group_of_key_;  // index into `groups_` or -1
};

// Candidates of all buckets in one array, in the order of `buckets`.
struct Df3cAuxListD0 {
    std::vector<Df3cAuxBucketD0> buckets;
    std::vector<Df3cAuxCandD0> cands;
};

struct Df3cObsListD0 {
    std::vector<Df3cObsBucketD0> buckets;
    std::vector<Df3cObsPairCandD0> cands;
};

// Collects the shells of `range`, without those that the screening excludes for any orbital pair.
// `ln_est` holds their logarithmic estimates and is read only for `GpuD0ScreenMode::ln_est`.
Df3cAuxGroupsD0 collect_df3c_aux_cands(
    const BasisContext& aux_basis,
    const DeviceAuxBasisCache& aux_cache,
    const Df3cShellRange& range,
    const Df3cScreeningD0& scr,
    const SchwarzBounds* sb,
    const double* ln_est)
{
    const auto& sh2bf = aux_basis.shell2bf();
    Df3cAuxGroupsD0 groups;
    for (int sa = range.begin; sa < range.end; ++sa) {
        const auto ia = static_cast<std::size_t>(sa);
        const auto& sp = aux_cache.host_shells[ia];
        if (sp.nprim_pairs <= 0) continue;

        Df3cAuxCandD0 ac{};
        ac.aux_sh = sa;
        ac.r_aux = static_cast<int>(sh2bf[ia] - range.bf_base);
        if (scr.mode == GpuD0ScreenMode::schwarz) {
            ac.scr_val = sb->aux_schwarz_norm(sa);
            if (!(ac.scr_val * scr.abs_ps > 0.0)) continue;
        } else if (scr.mode == GpuD0ScreenMode::ln_est) {
            ac.scr_val = ln_est[sa - range.begin];
            if (ac.scr_val < scr.thresh) continue;
        }
        const int key = sp.l * 4 + static_cast<int>(sp.axis_mode);
        groups[static_cast<std::size_t>(key)].push_back(ac);
    }
    return groups;
}

// Turns every group into one bucket, sorted by `before`.
template <typename Before>
Df3cAuxListD0 make_df3c_aux_list(Df3cAuxGroupsD0& groups, Before before)
{
    Df3cAuxListD0 list;
    for (int key = 0; key < kNumDf3cAuxKeys; ++key) {
        auto& group = groups[static_cast<std::size_t>(key)];
        if (group.empty()) continue;
        if (group.size() > 1) std::stable_sort(group.begin(), group.end(), before);

        Df3cAuxBucketD0 info{};
        info.lp = key / 4;
        info.mode_p = static_cast<GpuAxisMode>(key % 4);
        info.dim_p = gpu_axis_output_dim(info.lp, info.mode_p);
        info.offset = static_cast<int>(list.cands.size());
        info.count = static_cast<int>(group.size());
        for (const auto& ac : group) info.max_scr = std::max(info.max_scr, ac.scr_val);
        list.cands.insert(list.cands.end(), group.begin(), group.end());
        list.buckets.push_back(info);
    }
    return list;
}

// Appends the pairs `[first, last)`, which have the same `key`, as one bucket.
void append_df3c_obs_bucket(
    int key,
    const Df3cObsPairCandD0* first,
    const Df3cObsPairCandD0* last,
    const std::vector<GpuShellPairEntry>& pairs,
    Df3cObsListD0& list)
{
    const int key_i = key / kNumDf3cObsShellKeys;
    const int key_j = key % kNumDf3cObsShellKeys;
    Df3cObsBucketD0 info{};
    info.l_hi = key_i / 4;
    info.mode_hi = static_cast<GpuAxisMode>(key_i % 4);
    info.l_lo = key_j / 4;
    info.mode_lo = static_cast<GpuAxisMode>(key_j % 4);
    info.dim_cd =
        gpu_axis_output_dim(info.l_hi, info.mode_hi) * gpu_axis_output_dim(info.l_lo, info.mode_lo);
    info.ncart_cd = gpu_ncart(info.l_hi) * gpu_ncart(info.l_lo);
    info.offset = static_cast<int>(list.cands.size());
    info.count = static_cast<int>(last - first);
    for (const auto* oc = first; oc != last; ++oc) {
        const auto& pair = pairs[static_cast<std::size_t>(oc->obs_pair_idx)];
        info.max_nprim = std::max(info.max_nprim, pair.nprim_pairs);
        info.max_scr = std::max(info.max_scr, oc->scr_val);
    }
    list.cands.insert(list.cands.end(), first, last);
    list.buckets.push_back(info);
}

// ---------------------------------------------------------------------------
// Stages of `rys_or_general_compute3c_block_gpu`
// ---------------------------------------------------------------------------

// From this size on, a separate kernel fills in the upper triangles of a symmetric block.
inline constexpr std::size_t kMinDf3cPostSymNbf = 64u;
inline constexpr std::size_t kMinDf3cPostSymElems = 1u << 20;

// Output `[nsets, n1, n2, n3]` of one call.
struct Df3cBlockShape {
    std::size_t nsets = 0;
    std::size_t n1 = 0;
    std::size_t n2 = 0;
    std::size_t n3 = 0;
    std::size_t total_elems = 0;
};

Df3cBlockShape validate_df3c_block_args(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    const double* out_or_d_out,
    double cutoff,
    const char* caller)
{
    Df3cBlockShape shape;
    shape.nsets = ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    (void)ev.is_zero_operator();  // throws if the operator parameters are not valid

    const bool aux_on_bra = (ev.braket() == BraKet::xs_xx);
    const BasisContext& basis2 = aux_on_bra ? ev.ket_basis() : ev.bra_basis();
    shape.n1 = ev.bra_basis().shell_range_nbf(s1_begin, s1_end);
    shape.n2 = basis2.shell_range_nbf(s2_begin, s2_end);
    shape.n3 = ev.ket_basis().shell_range_nbf(s3_begin, s3_end);
    const std::size_t n23 = checked_mul_size(shape.n2, shape.n3, caller);
    const std::size_t set_elems = checked_mul_size(shape.n1, n23, caller);
    shape.total_elems = checked_mul_size(shape.nsets, set_elems, caller);
    if (shape.total_elems == 0) return shape;

    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (ev.deriv_order() < 0 || ev.deriv_order() > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    return shape;
}

// Settings of one call that all its chunks share.
struct Df3cBlockContext {
    Workspace& ws;
    const Evaluator& ev;
    const BasisContext& aux_basis;
    const BasisContext& obs_basis;
    bool aux_on_bra;  // aux shells on axis 1 (`BraKet::xs_xx`), otherwise on axis 3
    GpuRshParams rsh;
    double prescale;
    Df3cBlockShape shape;
    bool single_pass;  // the output is not divided into chunks

    // Screening by the bounds `sb` or, without them, by logarithmic estimates.
    const SchwarzBounds* sb = nullptr;
    double eff_cutoff = 0.0;
    bool use_ln_scr = false;
    double ln_cut = 0.0;
    int aux_begin = 0;                 // first aux shell of the call
    std::vector<double> aux_ln_est{};  // for the aux shells from `aux_begin` on, if `use_ln_scr`
};

// Part of the output with the rows `[row0, row0 + n1)` of axis 1.
struct Df3cBlockChunk {
    Df3cShellRange aux;
    Df3cShellRange obs1;  // first orbital axis
    Df3cShellRange obs2;  // second orbital axis
    std::size_t row0 = 0;
    std::size_t n1 = 0;
    std::size_t set_elems = 0;  // n1 * n2 * n3
    double* d_out = nullptr;    // [nsets, n1, n2, n3]
};

// Loads `aux_cache_a` and `basis_cache`, the latter with the pair norms of the external bounds.
void prepare_df3c_block_caches(
    const Df3cBlockContext& ctx,
    double rsh_full,
    double rsh_erf,
    double rsh_omega)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    const Evaluator& ev = ctx.ev;
    ws_impl.aux_cache_a.prepare(
        ctx.aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ws_impl.stream);
    ws_impl.basis_cache.prepare(
        ctx.obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), /*auto_schwarz=*/nullptr,
        rsh_full, rsh_erf, rsh_omega,
        ws_impl.stream,
        /*required_schwarz_deriv_order=*/ev.deriv_order());
}

// Selects the screening of a call with the aux shells `[aux_begin, aux_end)`.
void prepare_df3c_block_screening(
    double cutoff,
    int aux_begin,
    int aux_end,
    Df3cBlockContext& ctx)
{
    const Evaluator& ev = ctx.ev;
    ctx.sb = ev.schwarz_bounds();
    ctx.eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    ctx.use_ln_scr =
        (ctx.eff_cutoff > 0.0) && (ctx.sb == nullptr) &&
        (ev.screening_method() != ScreeningMethod::Invalid);
    ctx.aux_begin = aux_begin;
    if (!ctx.use_ln_scr) return;

    ctx.ln_cut = std::log(ctx.eff_cutoff);
    const auto& shells = ctx.aux_basis.shells();
    ctx.aux_ln_est.resize(static_cast<std::size_t>(aux_end - aux_begin));
    for (int sa = aux_begin; sa < aux_end; ++sa) {
        ctx.aux_ln_est[static_cast<std::size_t>(sa - aux_begin)] =
            estimate_unit_ln_scr(shells[static_cast<std::size_t>(sa)], ev.screening_method());
    }
}

// Returns the end of the longest run of shells from `begin` on that has at most
// `kMaxDfDeviceDoubles` output elements, `elems_per_bf` per basis function; at least one shell.
int find_df3c_chunk_end(
    const BasisContext& basis1,
    int begin,
    int end,
    std::size_t elems_per_bf)
{
    int chunk_end = begin + 1;
    while (chunk_end < end &&
           basis1.shell_range_nbf(begin, chunk_end + 1) * elems_per_bf <= kMaxDfDeviceDoubles) {
        ++chunk_end;
    }
    return chunk_end;
}

// Collects the orbital pairs of a chunk, without those that the screening excludes for any aux
// shell. If a single-pass block contains both `(o1, o2)` and `(o2, o1)`, only the one with
// `o1 > o2` is listed and the kernels write both, unless `post_sym` leaves the other one to
// `launch_df3c_symmetrize_planes`.
std::vector<Df3cObsGroupD0> collect_df3c_obs_cands(
    const Df3cBlockContext& ctx,
    const Df3cBlockChunk& chunk,
    const Df3cScreeningD0& scr,
    bool post_sym)
{
    const auto& cache = GpuInternalAccess::impl(ctx.ws).basis_cache;
    const auto* const pairs = cache.host_shell_pairs.data();
    const auto& shells = ctx.obs_basis.shells();
    const auto& sh2bf = ctx.obs_basis.shell2bf();
    const ScreeningMethod scr_method = ctx.ev.screening_method();
    const Df3cShellRange& range1 = chunk.obs1;
    const Df3cShellRange& range2 = chunk.obs2;
    const int common_begin = std::max(range1.begin, range2.begin);
    const int common_end = std::min(range1.end, range2.end);
    auto is_common = [&](int o) noexcept { return o >= common_begin && o < common_end; };

    Df3cObsGrouperD0 grouper;
    for (int o1 = range1.begin; o1 < range1.end; ++o1) {
        const auto io1 = static_cast<std::size_t>(o1);
        const bool o1_common = ctx.single_pass && is_common(o1);
        for (int o2 = range2.begin; o2 < range2.end; ++o2) {
            const auto io2 = static_cast<std::size_t>(o2);
            const bool has_mirror = o1_common && is_common(o2) && o1 != o2;
            if (has_mirror && o1 < o2) continue;

            const std::size_t i = std::max(io1, io2);
            const std::size_t j = std::min(io1, io2);
            const int pair_idx = cache.host_tri_to_pair_idx[i * (i + 1u) / 2u + j];
            if (pair_idx < 0) continue;

            Df3cObsPairCandD0 oc{};
            if (scr.mode == GpuD0ScreenMode::schwarz) {
                oc.scr_val = pairs[pair_idx].schwarz_norm;
                if (!(oc.scr_val > 0.0)) continue;
            } else if (scr.mode == GpuD0ScreenMode::ln_est) {
                oc.scr_val = estimate_pair_ln_scr(shells[io1], shells[io2], scr_method);
                if (oc.scr_val < scr.thresh) continue;
            }
            oc.obs_pair_idx = pair_idx;
            oc.r_o1 = static_cast<int>(sh2bf[io1] - range1.bf_base);
            oc.r_o2 = static_cast<int>(sh2bf[io2] - range2.bf_base);
            if (has_mirror && !post_sym) {
                oc.mirror_r_o1 = static_cast<int>(sh2bf[io2] - range1.bf_base);
                oc.mirror_r_o2 = static_cast<int>(sh2bf[io1] - range2.bf_base);
            }
            oc.swapped_obs = (o1 < o2) ? 1u : 0u;
            grouper.add(cache.host_shells[i], cache.host_shells[j], oc);
        }
    }
    return grouper.take_groups();
}

// Classes of similar contraction length, by which the candidates of a bucket are sorted.
int df3c_nprim_tier(int nprim) noexcept
{
    if (nprim <= 1) return 0;
    if (nprim <= 2) return 1;
    if (nprim <= 4) return 2;
    if (nprim <= 8) return 3;
    return 4;
}

// Turns the groups into buckets, sorted by contraction length. Pairs with one, up to four, and
// more primitive pairs get separate buckets if there are enough of them, because the choice of
// the kernel depends on the longest contraction of a bucket.
Df3cObsListD0 make_df3c_obs_list(
    std::vector<Df3cObsGroupD0>& groups,
    const std::vector<GpuShellPairEntry>& pairs)
{
    auto nprim = [&](const Df3cObsPairCandD0& oc) noexcept {
        return pairs[static_cast<std::size_t>(oc.obs_pair_idx)].nprim_pairs;
    };

    Df3cObsListD0 list;
    list.buckets.reserve(groups.size());
    for (auto& group : groups) {
        auto& cands = group.cands;
        const std::size_t count = cands.size();
        if (count > 1) {
            std::stable_sort(
                cands.begin(), cands.end(),
                [&](const Df3cObsPairCandD0& a, const Df3cObsPairCandD0& b) noexcept {
                    return df3c_nprim_tier(nprim(a)) < df3c_nprim_tier(nprim(b));
                });
        }

        std::size_t begin = 0;
        auto append_until = [&](std::size_t end) {
            append_df3c_obs_bucket(
                group.key, cands.data() + begin, cands.data() + end, pairs, list);
            begin = end;
        };
        if (count >= 32u) {
            std::size_t end1 = 0;
            while (end1 < count && nprim(cands[end1]) <= 1) ++end1;
            std::size_t end4 = end1;
            while (end4 < count && nprim(cands[end4]) <= 4) ++end4;
            if (end1 >= 8u && end1 < count) append_until(end1);
            if (end4 - begin >= 8u && count - end4 >= 4u) append_until(end4);
        }
        append_until(count);
    }
    return list;
}

// Copies the lower triangles of the `n_aux` planes `[n_obs, n_obs]` to the upper ones.
void launch_df3c_symmetrize_planes(
    double* d_out,
    std::size_t n_obs,
    std::size_t n_aux,
    cudaStream_t stream)
{
    const int n_tiles = (static_cast<int>(n_obs) + 31) / 32;
    const dim3 grid(
        static_cast<unsigned int>(n_tiles * (n_tiles + 1) / 2),
        std::min<unsigned int>(65535u, static_cast<unsigned int>(n_aux)));
    df_3c_symmetrize_lower_to_upper_kernel<<<grid, dim3(32u, 8u), 0, stream>>>(
        d_out, static_cast<int>(n_obs), static_cast<int>(n_aux), n_tiles);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

// Evaluates a chunk at `deriv_order == 0`. The host lists only the O(N_aux + N_obs^2) candidates;
// the kernels go through all combinations of an aux shell and an orbital pair and screen them.
void launch_df3c_block_d0_chunk(const Df3cBlockContext& ctx, const Df3cBlockChunk& chunk)
{
    auto& ws_impl = GpuInternalAccess::impl(ctx.ws);
    const auto& aux_cache = ws_impl.aux_cache_a;
    const std::size_t n2 = ctx.shape.n2;
    const std::size_t n3 = ctx.shape.n3;

    Df3cScreeningD0 scr;
    scr.abs_ps = std::abs(ctx.prescale);
    if (ctx.eff_cutoff > 0.0 && ctx.sb != nullptr && ctx.sb->has_aux()) {
        scr.mode = GpuD0ScreenMode::schwarz;
        scr.thresh = ctx.eff_cutoff;
    } else if (ctx.use_ln_scr) {
        scr.mode = GpuD0ScreenMode::ln_est;
        scr.thresh = ctx.ln_cut;
    }

    const double* ln_est =
        ctx.use_ln_scr ? ctx.aux_ln_est.data() + (chunk.aux.begin - ctx.aux_begin) : nullptr;
    Df3cAuxGroupsD0 aux_groups =
        collect_df3c_aux_cands(ctx.aux_basis, aux_cache, chunk.aux, scr, ctx.sb, ln_est);
    const auto* const aux_shells = aux_cache.host_shells.data();
    const Df3cAuxListD0 aux = make_df3c_aux_list(
        aux_groups, [&](const Df3cAuxCandD0& a, const Df3cAuxCandD0& b) noexcept {
            return df3c_nprim_tier(aux_shells[a.aux_sh].nprim_pairs) <
                   df3c_nprim_tier(aux_shells[b.aux_sh].nprim_pairs);
        });
    if (aux.cands.empty()) return;

    const bool post_sym =
        ctx.aux_on_bra && ctx.single_pass &&
        chunk.obs1.begin == chunk.obs2.begin && chunk.obs1.end == chunk.obs2.end &&
        n2 >= kMinDf3cPostSymNbf && chunk.set_elems >= kMinDf3cPostSymElems;
    std::vector<Df3cObsGroupD0> obs_groups = collect_df3c_obs_cands(ctx, chunk, scr, post_sym);
    const Df3cObsListD0 obs = make_df3c_obs_list(obs_groups, ws_impl.basis_cache.host_shell_pairs);
    if (obs.cands.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, ws_impl.stream);
    const Df3cAuxCandD0* d_aux_cands = scratch.upload(aux.cands.data(), aux.cands.size());
    const Df3cObsPairCandD0* d_obs_cands = scratch.upload(obs.cands.data(), obs.cands.size());
    launch_df3c_d0_bucket_pairs(
        ws_impl, scratch, aux.buckets, obs.buckets,
        d_aux_cands, d_obs_cands, ctx.aux_on_bra,
        /*skip_host_bucket_screen=*/false,
        scr.mode, scr.abs_ps, scr.thresh,
        ctx.rsh, ctx.prescale, n2, n3, chunk.d_out);
    if (post_sym) launch_df3c_symmetrize_planes(chunk.d_out, n2, chunk.n1, ws_impl.stream);
}

// Copies a chunk to the host output `[nsets, n1, n2, n3]` of the call.
void copy_df3c_chunk_to_host(
    const Df3cBlockContext& ctx,
    const Df3cBlockChunk& chunk,
    const GpuScratchScope& scope,
    double* out)
{
    const Df3cBlockShape& shape = ctx.shape;
    if (ctx.single_pass) {
        scope.copy_d2h(out, chunk.d_out, shape.total_elems);
    } else {
        for (std::size_t set = 0; set < shape.nsets; ++set) {
            scope.copy_d2h(
                out + (set * shape.n1 + chunk.row0) * shape.n2 * shape.n3,
                chunk.d_out + set * chunk.set_elems,
                chunk.set_elems);
        }
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(scope.stream()));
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
    const Df3cBlockShape shape = validate_df3c_block_args(
        ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
        out_or_d_out, cutoff, caller);
    if (shape.total_elems == 0) return;

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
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
    if (ev.is_zero_operator() || rsh.is_zero() || !(std::abs(prescale) > 0.0)) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                out_or_d_out, 0, shape.total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, shape.total_elems, 0.0);
        }
        return;
    }

    const bool aux_on_bra = (ev.braket() == BraKet::xs_xx);
    const BasisContext& basis1 = ev.bra_basis();
    const BasisContext& basis3 = ev.ket_basis();
    const BasisContext& aux_basis = aux_on_bra ? basis1 : basis3;
    const BasisContext& obs_basis = aux_on_bra ? basis3 : basis1;
    Df3cBlockContext ctx{
        ws, ev, aux_basis, obs_basis, aux_on_bra, rsh, prescale, shape,
        /*single_pass=*/out_is_device || shape.total_elems <= kMaxDfDeviceDoubles};
    prepare_df3c_block_caches(ctx, rsh_full, rsh_erf, rsh_omega);
    prepare_df3c_block_screening(
        cutoff, aux_on_bra ? s1_begin : s3_begin, aux_on_bra ? s1_end : s3_end, ctx);

    const std::size_t n23 = shape.n2 * shape.n3;
    const Df3cShellRange range2 = make_df3c_shell_range(obs_basis, s2_begin, s2_end);
    const Df3cShellRange range3 = make_df3c_shell_range(basis3, s3_begin, s3_end);
    std::size_t row0 = 0;
    for (int s1 = s1_begin; s1 < s1_end;) {
        const int next_s1 = ctx.single_pass
            ? s1_end
            : find_df3c_chunk_end(basis1, s1, s1_end, shape.nsets * n23);
        const Df3cShellRange range1 = make_df3c_shell_range(basis1, s1, next_s1);
        Df3cBlockChunk chunk;
        chunk.aux = aux_on_bra ? range1 : range3;
        chunk.obs1 = aux_on_bra ? range2 : range1;
        chunk.obs2 = aux_on_bra ? range3 : range2;
        chunk.row0 = row0;
        chunk.n1 = basis1.shell_range_nbf(s1, next_s1);
        chunk.set_elems = chunk.n1 * n23;

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        const std::size_t chunk_elems = shape.nsets * chunk.set_elems;
        if (out_is_device) {
            chunk.d_out = out_or_d_out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(chunk.d_out, 0, chunk_elems * sizeof(double), stream));
        } else {
            chunk.d_out = chunk_scope.zero<double>(chunk_elems);
        }

        if (ev.deriv_order() == 0) {
            launch_df3c_block_d0_chunk(ctx, chunk);
        } else {
            launch_df3c_block_deriv_chunk_gpu(
                ev.deriv_order(), aux_on_bra, aux_basis, obs_basis,
                chunk.aux.begin, chunk.aux.end, ctx.aux_begin,
                chunk.obs1.begin, chunk.obs1.end, chunk.obs2.begin, chunk.obs2.end,
                chunk.aux.bf_base, chunk.obs1.bf_base, chunk.obs2.bf_base,
                ctx.sb, ev.screening_method(), ctx.use_ln_scr, ctx.eff_cutoff, ctx.ln_cut,
                ctx.aux_ln_est.data(),
                rsh, prescale, shape.n2, shape.n3, chunk.set_elems, chunk.d_out, ws);
        }

        if (!out_is_device) copy_df3c_chunk_to_host(ctx, chunk, chunk_scope, out_or_d_out);
        row0 += chunk.n1;
        s1 = next_s1;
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
    // The factors of the MO coefficients are known only on the device, so that the host can
    // neither sort nor screen by the bounds of the orbital pairs.
    const bool have_dev_l1 =
        has_sb_d0 && (host_c_shell_l1 == nullptr) && (dev_c_shell_l1 != nullptr);
    const Df3cScreeningD0 scr{
        has_sb_d0 ? GpuD0ScreenMode::schwarz : GpuD0ScreenMode::none,
        abs_ps,
        has_sb_d0 ? eff_cutoff : 0.0};
    auto larger_scr_val = [](const auto& a, const auto& b) noexcept {
        return a.scr_val > b.scr_val;
    };

    Df3cAuxGroupsD0 aux_groups = collect_df3c_aux_cands(
        aux_basis, aux_cache, make_df3c_shell_range(aux_basis, aux_sh_begin, aux_sh_end),
        scr, sb, /*ln_est=*/nullptr);
    const Df3cAuxListD0 aux = make_df3c_aux_list(aux_groups, larger_scr_val);
    if (aux.cands.empty()) return;

    const auto& obs_sh2bf = obs_basis.shell2bf();
    Df3cObsGrouperD0 obs_grouper;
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
        obs_grouper.add(s_hi, s_lo, oc);
    }

    Df3cObsListD0 obs;
    for (auto& group : obs_grouper.take_groups()) {
        auto& cands = group.cands;
        if (has_sb_d0 && !have_dev_l1 && cands.size() > 1) {
            std::stable_sort(cands.begin(), cands.end(), larger_scr_val);
        }
        append_df3c_obs_bucket(
            group.key, cands.data(), cands.data() + cands.size(), obs_cache.host_shell_pairs, obs);
    }
    if (obs.cands.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    Df3cAuxCandD0* d_aux_cands = scratch.upload(aux.cands.data(), aux.cands.size());
    Df3cObsPairCandD0* d_obs_cands = scratch.upload(obs.cands.data(), obs.cands.size());

    if (have_dev_l1) {
        const unsigned int n_obs_u = static_cast<unsigned int>(obs.cands.size());
        const unsigned int grid = (n_obs_u + 127u) / 128u;
        df_3c_scale_obs_cands_by_mo_l1_kernel<<<grid, 128u, 0, stream>>>(
            d_obs_cands, static_cast<int>(n_obs_u),
            obs_cache.d_shell_pairs.data(), dev_c_shell_l1);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    launch_df3c_d0_bucket_pairs(
        ws_impl, scratch, aux.buckets, obs.buckets,
        d_aux_cands, d_obs_cands, /*aux_on_bra=*/true,
        /*skip_host_bucket_screen=*/have_dev_l1,
        scr.mode, scr.abs_ps, scr.thresh,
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
