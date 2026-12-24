// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`, `deriv_order == 0`) high-L PH-CYL Direct Rys fallback,
// post-symmetrization kernels, multi-regime host dispatcher, and public `compute4c_block`.

#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "eri4c/eri4c_block_d0_common.cuh"
#include "eri4c/eri4c_mo_kernels.cuh"
#include "eri4c/fock_kernels.cuh"
#include "general_2body/general_2body_drivers.hpp"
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

// Regime 4C-3: GPU PH-CYL Direct Rys 2D high-L kernel (`l > 4` or `L > 12` or Cart `(ff|ff)`):
// Shares `PhCylBlockShared` + `init_ph_cyl_block_tables_device` +
// `eval_ph_cyl_quartet_block_device` with `fock_tier2_block_rys_kernel`!
// Static shared memory: `~46.1 KB < 48 KB`.
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d0_high_l_2d_kernel(
    const Eri4cPairCandD0* __restrict__ bra_cands,
    int num_bra,
    const Eri4cPairCandD0* __restrict__ ket_cands,
    int num_ket,
    bool braket_sym,
    bool diag_sym,
    GpuD0ScreenMode scr_mode,
    double abs_ps,
    double scr_thresh,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ d_out)
{
    __shared__ PhCylBlockShared sh;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* vrr_block = (global_vrr_scratch != nullptr)
        ? (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2401u)
        : nullptr;
    const std::size_t total_pairs =
        static_cast<std::size_t>(num_bra) * static_cast<std::size_t>(num_ket);
    int prev_am_key = -1;

    for (std::size_t flat_idx = static_cast<std::size_t>(blockIdx.x);
         flat_idx < total_pairs;
         flat_idx += static_cast<std::size_t>(gridDim.x)) {
        const int bra_idx = static_cast<int>(flat_idx / static_cast<std::size_t>(num_ket));
        const int ket_idx = static_cast<int>(flat_idx % static_cast<std::size_t>(num_ket));
        if (diag_sym && bra_idx < ket_idx) continue;
        const Eri4cPairCandD0 bc = bra_cands[bra_idx];
        const Eri4cPairCandD0 kc = ket_cands[ket_idx];
        if (!pass_d0_pair_screen_device(scr_mode, bc.scr_val, kc.scr_val, abs_ps, scr_thresh)) {
            continue;
        }

        const GpuShellPairEntry bp_entry = bra_pairs[bc.pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[kc.pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

        const int am_key = (si.l << 12) | (sj.l << 8) | (sk.l << 4) | sl.l;
        if (am_key != prev_am_key) {
            init_ph_cyl_block_tables_device<kEri4cTier2Threads>(si.l, sj.l, sk.l, sl.l, sh);
            prev_am_key = am_key;
        }

        const double* eri_out = eval_ph_cyl_quartet_block_device<kEri4cTier2Threads>(
            si, sj, sk, sl, bp_entry, kp_entry,
            bra_prim_pairs, ket_prim_pairs, rsh, prescale, tables,
            sh, cart_buf, xform_buf, vrr_block);

        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        const bool mirror = braket_sym && (!diag_sym || (bra_idx > ket_idx));
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_cand_elem_d0_sym_device(
                bc, kc, a, b, c, d, eri_out[idx], mirror, n2, n3, n4, d_out);
        }
        __syncthreads();
    }
}


// Coalesced post-symmetrization kernels for 4-center ERI blocks:
//   1. `eri4c_symmetrize_ket_planes_kernel`: transposes strictly lower triangle
//      (`i3 > i4`) into strictly upper triangle (`i3 < i4`) across `[n_ket x n_ket]`
//      planes using bank-conflict-free `32x32` shared memory (`s_tile[32][33]`).
//   2. `eri4c_symmetrize_bra_slabs_kernel`: copies contiguous `slab_elems = n3 * n4`
//      slabs from `(i1, i2, :, :)` (`i1 > i2`) to `(i2, i1, :, :)`.
__global__ __launch_bounds__(256)
void eri4c_symmetrize_ket_planes_kernel(
    double* __restrict__ d_out,
    int n_bra1,
    int n_bra2,
    int n_ket,
    int n_ket_tiles,
    bool bra_lower_tri_only)
{
    __shared__ double s_tile[32][33];
    const int tri = static_cast<int>(blockIdx.x);
    int tile_row =
        static_cast<int>((std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
    while ((tile_row + 1) * (tile_row + 2) / 2 <= tri) ++tile_row;
    while (tile_row * (tile_row + 1) / 2 > tri) --tile_row;
    const int tile_col = tri - tile_row * (tile_row + 1) / 2;
    if (tile_row >= n_ket_tiles || tile_col > tile_row) return;

    const int row0 = tile_row * 32;
    const int col0 = tile_col * 32;
    const int tx = static_cast<int>(threadIdx.x);  // 0..31
    const int ty = static_cast<int>(threadIdx.y);  // 0..7
    const std::size_t n_ket_sz = static_cast<std::size_t>(n_ket);
    const std::size_t plane_stride = n_ket_sz * n_ket_sz;
    const std::size_t n_planes = bra_lower_tri_only
        ? (static_cast<std::size_t>(n_bra1) * (static_cast<std::size_t>(n_bra1) + 1u) / 2u)
        : (static_cast<std::size_t>(n_bra1) * static_cast<std::size_t>(n_bra2));

    for (std::size_t p = static_cast<std::size_t>(blockIdx.y);
         p < n_planes;
         p += static_cast<std::size_t>(gridDim.y)) {
        std::size_t plane_idx = p;
        if (bra_lower_tri_only) {
            std::size_t i1 = static_cast<std::size_t>(
                (std::sqrt(8.0 * static_cast<double>(p) + 1.0) - 1.0) * 0.5);
            while ((i1 + 1u) * (i1 + 2u) / 2u <= p) ++i1;
            while (i1 * (i1 + 1u) / 2u > p) --i1;
            const std::size_t i2 = p - i1 * (i1 + 1u) / 2u;
            plane_idx = i1 * static_cast<std::size_t>(n_bra2) + i2;
        }
        double* plane = d_out + plane_idx * plane_stride;
        const int c = col0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int r = row0 + ty + j;
            if (r < n_ket && c < n_ket) {
                s_tile[ty + j][tx] =
                    plane[static_cast<std::size_t>(r) * n_ket_sz +
                          static_cast<std::size_t>(c)];
            }
        }
        __syncthreads();

        const int out_c = row0 + tx;
        LIBAOINT_GPU_UNROLL
        for (int j = 0; j < 32; j += 8) {
            const int out_r = col0 + ty + j;
            if (out_r < n_ket && out_c < n_ket && out_r < out_c) {
                plane[static_cast<std::size_t>(out_r) * n_ket_sz +
                      static_cast<std::size_t>(out_c)] = s_tile[tx][ty + j];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void eri4c_symmetrize_bra_slabs_kernel(
    double* __restrict__ d_out,
    int n_bra,
    std::size_t slab_elems)
{
    const std::size_t n_bra_sz = static_cast<std::size_t>(n_bra);
    const std::size_t n_strict = (n_bra_sz > 0u) ? (n_bra_sz * (n_bra_sz - 1u) / 2u) : 0u;
    const std::size_t elem0 =
        static_cast<std::size_t>(blockIdx.x) * 256u +
        static_cast<std::size_t>(threadIdx.x);
    const std::size_t elem_step =
        static_cast<std::size_t>(gridDim.x) * 256u;

    for (std::size_t tri = static_cast<std::size_t>(blockIdx.y);
         tri < n_strict;
         tri += static_cast<std::size_t>(gridDim.y)) {
        std::size_t r0 = static_cast<std::size_t>(
            (std::sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0) * 0.5);
        while ((r0 + 1u) * (r0 + 2u) / 2u <= tri) ++r0;
        while (r0 * (r0 + 1u) / 2u > tri) --r0;
        const std::size_t i2 = tri - r0 * (r0 + 1u) / 2u;
        const std::size_t i1 = r0 + 1u;
        const double* src = d_out + (i1 * n_bra_sz + i2) * slab_elems;
        double* dst = d_out + (i2 * n_bra_sz + i1) * slab_elems;
        for (std::size_t k = elem0; k < slab_elems; k += elem_step) {
            dst[k] = src[k];
        }
    }
}

inline GpuAxisMode shell_axis_mode_4c(const Shell& sh, const DeviceBasisCache& cache) noexcept
{
    const int l = sh.contr[0].l;
    if (l <= 0) return GpuAxisMode::xl_cartesian;
    if (sh.contr[0].pure) {
        return cache.cached_gaussian_shg ? GpuAxisMode::pure_gaussian
                                         : GpuAxisMode::pure_standard;
    }
    return (cache.cached_cart_norm == CartesianShellNormalization::uniform)
               ? GpuAxisMode::uniform_cartesian
               : GpuAxisMode::xl_cartesian;
}

inline int eri_nprim_tier(int np) noexcept
{
    if (np <= 1) return 0;
    if (np <= 2) return 1;
    if (np <= 4) return 2;
    if (np <= 8) return 3;
    if (np <= 16) return 4;
    if (np <= 32) return 5;
    return 6;
}

inline int max_in_dim_for_out_4c(int dim_o) noexcept
{
    if (dim_o <= 16) return 192;
    if (dim_o <= 32) return 112;
    if (dim_o <= 48) return 72;
    if (dim_o <= 64) return 56;
    return 0;
}

inline int mid_max_in_dim_for_out_4c(int dim_o, int L_tot) noexcept
{
    if (dim_o <= 16) return 96;   // Ntx=32, MaxC=3
    if (dim_o <= 32) return 64;   // Ntx=16, MaxC=4
    if (dim_o <= 64) return (L_tot >= 9) ? 56 : 40;  // Ntx=8, MaxC=7 or 5
    return 0;
}

void build_pair_buckets_4c(
    int r1_beg,
    int r1_end,
    int r2_beg,
    int r2_end,
    std::size_t bf_r1_base,
    std::size_t bf_r2_base,
    bool suppress_rev_ori,
    const std::vector<Shell>& shells_vec,
    const std::vector<std::size_t>& sh2bf_vec,
    const DeviceBasisCache& pcache,
    bool has_sb_d0,
    const SchwarzBounds* sb,
    double abs_ps,
    bool use_ln_scr,
    ScreeningMethod scr_method,
    double ln_cut,
    GpuD0ScreenMode scr_mode,
    std::vector<PairBucketInfo4c>& out_bkts,
    std::vector<Eri4cPairCandD0>& out_cands)
{
    out_bkts.clear();
    out_cands.clear();
    std::array<int, 784> counts{};
    counts.fill(0);
    std::vector<int> non_empty_ids;
    non_empty_ids.reserve(32);

    struct TaggedCand {
        int b_id = 0;
        Eri4cPairCandD0 cand{};
    };
    std::vector<TaggedCand> tagged;
    const int p_min = std::min(r1_beg, r2_beg);
    const int p_max = std::max(r1_end, r2_end);
    const auto* host_pairs = pcache.host_shell_pairs.data();
    tagged.reserve(
        static_cast<std::size_t>(p_max - p_min) *
        static_cast<std::size_t>(p_max - p_min + 1) / 2u);

    for (int p = p_min; p < p_max; ++p) {
        for (int q = p_min; q <= p; ++q) {
            const bool fwd =
                (p >= r1_beg && p < r1_end) && (q >= r2_beg && q < r2_end);
            const bool rev = (p != q) &&
                (q >= r1_beg && q < r1_end) && (p >= r2_beg && p < r2_end);
            if (!fwd && !rev) continue;

            const std::size_t tri =
                static_cast<std::size_t>(p) * static_cast<std::size_t>(p + 1) / 2u +
                static_cast<std::size_t>(q);
            const int p_idx = pcache.host_tri_to_pair_idx[tri];
            if (p_idx < 0) continue;

            double sv = 0.0;
            if (has_sb_d0) {
                sv = sb->schwarz_norm(p, q);
                if (!(sv * abs_ps > 0.0)) continue;
            } else if (use_ln_scr) {
                sv = estimate_pair_ln_scr(
                    shells_vec[static_cast<std::size_t>(p)],
                    shells_vec[static_cast<std::size_t>(q)],
                    scr_method);
                if (sv < ln_cut) continue;
            }

            Eri4cPairCandD0 c{};
            c.pair_idx = p_idx;
            c.scr_val = sv;
            if (fwd) {
                c.r_first[c.n_ori] = static_cast<int>(
                    sh2bf_vec[static_cast<std::size_t>(p)] - bf_r1_base);
                c.r_second[c.n_ori] = static_cast<int>(
                    sh2bf_vec[static_cast<std::size_t>(q)] - bf_r2_base);
                c.swap_flag[c.n_ori] = 0u;
                ++c.n_ori;
            }
            if (rev && !suppress_rev_ori) {
                c.r_first[c.n_ori] = static_cast<int>(
                    sh2bf_vec[static_cast<std::size_t>(q)] - bf_r1_base);
                c.r_second[c.n_ori] = static_cast<int>(
                    sh2bf_vec[static_cast<std::size_t>(p)] - bf_r2_base);
                c.swap_flag[c.n_ori] = 1u;
                ++c.n_ori;
            }

            const Shell& sh1 = shells_vec[static_cast<std::size_t>(p)];
            const Shell& sh2 = shells_vec[static_cast<std::size_t>(q)];
            const int l1 = sh1.contr[0].l;
            const int l2 = sh2.contr[0].l;
            const GpuAxisMode m1 = shell_axis_mode_4c(sh1, pcache);
            const GpuAxisMode m2 = shell_axis_mode_4c(sh2, pcache);
            const int b_id = (l1 * 4 + static_cast<int>(m1)) * 28 +
                             (l2 * 4 + static_cast<int>(m2));
            if (counts[static_cast<std::size_t>(b_id)]++ == 0) {
                non_empty_ids.push_back(b_id);
            }
            tagged.push_back(TaggedCand{b_id, c});
        }
    }

    if (non_empty_ids.empty()) return;
    std::sort(non_empty_ids.begin(), non_empty_ids.end());

    std::array<int, 784> offsets{};
    int total_cands = 0;
    for (const int b_id : non_empty_ids) {
        offsets[static_cast<std::size_t>(b_id)] = total_cands;
        total_cands += counts[static_cast<std::size_t>(b_id)];
    }
    std::array<int, 784> write_pos = offsets;
    std::vector<Eri4cPairCandD0> grouped(static_cast<std::size_t>(total_cands));
    for (const auto& tc : tagged) {
        grouped[static_cast<std::size_t>(write_pos[static_cast<std::size_t>(tc.b_id)]++)] =
            tc.cand;
    }

    out_bkts.reserve(non_empty_ids.size() * 2u);
    out_cands.reserve(static_cast<std::size_t>(total_cands));

    for (const int b_id : non_empty_ids) {
        const std::size_t g_beg =
            static_cast<std::size_t>(offsets[static_cast<std::size_t>(b_id)]);
        const std::size_t g_cnt =
            static_cast<std::size_t>(counts[static_cast<std::size_t>(b_id)]);
        auto sub_beg_it = grouped.begin() + static_cast<std::ptrdiff_t>(g_beg);
        auto sub_end_it = sub_beg_it + static_cast<std::ptrdiff_t>(g_cnt);
        if (g_cnt > 1u) {
            if (scr_mode != GpuD0ScreenMode::none) {
                std::stable_sort(
                    sub_beg_it, sub_end_it,
                    [&](const Eri4cPairCandD0& a, const Eri4cPairCandD0& b) noexcept {
                        const int ta = eri_nprim_tier(host_pairs[a.pair_idx].nprim_pairs);
                        const int tb = eri_nprim_tier(host_pairs[b.pair_idx].nprim_pairs);
                        if (ta != tb) return ta < tb;
                        return a.scr_val > b.scr_val;
                    });
            } else {
                std::stable_sort(
                    sub_beg_it, sub_end_it,
                    [&](const Eri4cPairCandD0& a, const Eri4cPairCandD0& b) noexcept {
                        return host_pairs[a.pair_idx].nprim_pairs <
                               host_pairs[b.pair_idx].nprim_pairs;
                    });
            }
        }

        const int key1 = b_id / 28;
        const int key2 = b_id % 28;
        const int l1 = key1 / 4;
        const auto m1 = static_cast<GpuAxisMode>(key1 % 4);
        const int l2 = key2 / 4;
        const auto m2 = static_cast<GpuAxisMode>(key2 % 4);
        const int dim_p = gpu_axis_output_dim(l1, m1) * gpu_axis_output_dim(l2, m2);
        const int ncart_p = gpu_ncart(l1) * gpu_ncart(l2);
        const int prod_p = (l1 + 1) * (l2 + 1);

        auto emit_slice = [&](std::size_t s0, std::size_t s1) {
            if (s0 >= s1) return;
            PairBucketInfo4c info{};
            info.l1 = l1;
            info.m1 = m1;
            info.l2 = l2;
            info.m2 = m2;
            info.l_sum = l1 + l2;
            info.dim_pair = dim_p;
            info.ncart_pair = ncart_p;
            info.prod_l1 = prod_p;
            info.offset = static_cast<int>(out_cands.size());
            info.count = static_cast<int>(s1 - s0);
            int max_np = 0;
            double max_sv = 0.0;
            std::size_t sum_np = 0u;
            for (std::size_t idx = s0; idx < s1; ++idx) {
                const auto& item = grouped[g_beg + idx];
                const int np = host_pairs[item.pair_idx].nprim_pairs;
                if (np > max_np) max_np = np;
                if (item.scr_val > max_sv) max_sv = item.scr_val;
                sum_np += static_cast<std::size_t>(np);
            }
            info.max_nprim = max_np;
            info.max_scr = max_sv;
            info.avg_nprim =
                static_cast<double>(sum_np) / static_cast<double>(s1 - s0);
            out_cands.insert(
                out_cands.end(),
                grouped.begin() + static_cast<std::ptrdiff_t>(g_beg + s0),
                grouped.begin() + static_cast<std::ptrdiff_t>(g_beg + s1));
            out_bkts.push_back(info);
        };

        if (g_cnt >= 16u) {
            const int max_tail_np =
                host_pairs[grouped[g_beg + g_cnt - 1u].pair_idx].nprim_pairs;
            if (l1 + l2 >= 1 && max_tail_np > 2) {
                std::size_t cut2 = 0;
                while (cut2 < g_cnt &&
                       host_pairs[grouped[g_beg + cut2].pair_idx].nprim_pairs <= 2) {
                    ++cut2;
                }
                if (cut2 >= 8u && (g_cnt - cut2) >= 4u) {
                    emit_slice(0u, cut2);
                    emit_slice(cut2, g_cnt);
                } else {
                    emit_slice(0u, g_cnt);
                }
            } else if (max_tail_np >= 12) {
                std::size_t cut4 = 0;
                while (cut4 < g_cnt &&
                       host_pairs[grouped[g_beg + cut4].pair_idx].nprim_pairs <= 4) {
                    ++cut4;
                }
                if (cut4 >= 12u && (g_cnt - cut4) >= 4u) {
                    emit_slice(0u, cut4);
                    emit_slice(cut4, g_cnt);
                } else {
                    emit_slice(0u, g_cnt);
                }
            } else {
                emit_slice(0u, g_cnt);
            }
        } else {
            emit_slice(0u, g_cnt);
        }
    }
}

bool should_use_eri4c_d0_gemm(
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    int L_tot,
    bool can_bra_out,
    bool can_ket_out,
    int w_per_q_bra_out,
    int w_per_q_ket_out) noexcept
{
    if (!can_bra_out && !can_ket_out) return true;
    const int min_max_np = std::min(bb.max_nprim, kb.max_nprim);
    if (min_max_np > 2) return false;
    const std::size_t pair_prod =
        static_cast<std::size_t>(bb.count) * static_cast<std::size_t>(kb.count);
    const std::size_t inner_cols = static_cast<std::size_t>(
        (bb.max_nprim != kb.max_nprim)
            ? ((bb.max_nprim < kb.max_nprim)
                   ? (kb.count * kb.dim_pair)
                   : (bb.count * bb.dim_pair))
            : ((bb.l_sum > kb.l_sum ||
                (bb.l_sum == kb.l_sum && bb.dim_pair >= kb.dim_pair))
                   ? (kb.count * kb.dim_pair)
                   : (bb.count * bb.dim_pair)));
    if (L_tot >= 10) {
        return pair_prod >= 16u && inner_cols >= 48u;
    }
    if (L_tot == 9) {
        const bool fits_onchip_l9 =
            (can_bra_out && bb.dim_pair <= 64 && 2 * w_per_q_bra_out <= 2800) ||
            (can_ket_out && kb.dim_pair <= 64 && 2 * w_per_q_ket_out <= 2800);
        return !fits_onchip_l9 && pair_prod >= 16u && inner_cols >= 48u;
    }
    if (L_tot == 8 && min_max_np == 1 && bb.dim_pair >= 25 && kb.dim_pair >= 25) {
        return pair_prod >= 64u && inner_cols >= 200u;
    }
    return false;
}

void dispatch_eri4c_d0_gemm(
    GpuWorkspaceImpl& ws_impl,
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym)
{
    bool outer_is_bra = true;
    if (bb.max_nprim != kb.max_nprim) {
        outer_is_bra = (bb.max_nprim < kb.max_nprim);
    } else if (bb.l_sum != kb.l_sum) {
        outer_is_bra = (bb.l_sum > kb.l_sum);
    } else if (bb.dim_pair != kb.dim_pair) {
        outer_is_bra = (bb.dim_pair > kb.dim_pair);
    } else {
        outer_is_bra = (bb.count <= kb.count);
    }
    const auto& ob = outer_is_bra ? bb : kb;
    const auto& ib_info = outer_is_bra ? kb : bb;
    const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
    const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
    const auto& o_cache = outer_is_bra ? *ctx.bra_cache : *ctx.ket_cache;
    const auto& i_cache = outer_is_bra ? *ctx.ket_cache : *ctx.bra_cache;
    eval_eri4c_d0_batched_gemm_2pass(
        ws_impl.scratch_arena, ctx.stream,
        d_oc, ob.count, ob.max_nprim,
        ob.l1, ob.m1, ob.l2, ob.m2, ob.dim_pair,
        d_ic, ib_info.count,
        ib_info.l1, ib_info.m1, ib_info.l2, ib_info.m2, ib_info.dim_pair,
        outer_is_bra, braket_sym, diag_sym,
        ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
        o_cache, o_cache.d_pair_e_offsets.data(), o_cache.d_e_tilde.data(),
        i_cache, i_cache.d_pair_e_offsets.data(), i_cache.d_e_tilde.data(),
        ctx.rsh, ctx.prescale, ctx.tables,
        ctx.n2, ctx.n3, ctx.n4, ctx.d_dst);
}

void dispatch_eri4c_d0_hermite_general(
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym,
    bool can_bra_out,
    bool can_ket_out,
    int w_per_q_bra_out,
    int w_per_q_ket_out)
{
    const int L_tot = bb.l_sum + kb.l_sum;
    const int multi_w_cap = (L_tot <= 6) ? 2400 : 2000;
    const int mid_w_cap =
        (L_tot <= 6)
            ? 1120
            : ((L_tot == 7) ? 1320
                            : ((L_tot == 8) ? 1760
                                            : ((L_tot == 9) ? 2800 : 0)));
    auto pick_multi_to = [&](int dim_o, int dim_i, int wpq, int cnt_o) noexcept -> int {
        if (!ctx.have_bra_e || !ctx.have_ket_e || L_tot < 4 || L_tot > 8) return 0;
        if (cnt_o < 2 || dim_i > 64 || wpq <= 0) return 0;
        if (dim_o <= 4 && 8 * wpq <= multi_w_cap) return 8;
        if (dim_o <= 8 && 4 * wpq <= multi_w_cap) return 4;
        if (dim_o <= 16 && 2 * wpq <= multi_w_cap) return 2;
        return 0;
    };
    const int multi_to_bra =
        pick_multi_to(bb.dim_pair, kb.dim_pair, w_per_q_bra_out, bb.count);
    const int multi_to_ket =
        pick_multi_to(kb.dim_pair, bb.dim_pair, w_per_q_ket_out, kb.count);
    const bool bra_fits_mid =
        can_bra_out && L_tot <= 9 && bb.dim_pair <= 64 &&
        kb.dim_pair <= mid_max_in_dim_for_out_4c(bb.dim_pair, L_tot) &&
        (2 * w_per_q_bra_out <= mid_w_cap);
    const bool ket_fits_mid =
        can_ket_out && L_tot <= 9 && kb.dim_pair <= 64 &&
        bb.dim_pair <= mid_max_in_dim_for_out_4c(kb.dim_pair, L_tot) &&
        (2 * w_per_q_ket_out <= mid_w_cap);

    bool outer_is_bra = true;
    int chosen_multi_to = 0;
    if (multi_to_bra > 0 || multi_to_ket > 0) {
        if (multi_to_bra > 0 && multi_to_ket > 0) {
            if (bb.avg_nprim * 1.5 <= kb.avg_nprim) {
                outer_is_bra = true;
            } else if (kb.avg_nprim * 1.5 <= bb.avg_nprim) {
                outer_is_bra = false;
            } else if (multi_to_bra != multi_to_ket) {
                outer_is_bra = (multi_to_bra > multi_to_ket);
            } else {
                outer_is_bra = (w_per_q_bra_out <= w_per_q_ket_out);
            }
            chosen_multi_to = outer_is_bra ? multi_to_bra : multi_to_ket;
        } else if (multi_to_bra > 0) {
            if (kb.avg_nprim * 1.5 <= bb.avg_nprim && ket_fits_mid) {
                outer_is_bra = false;
            } else {
                outer_is_bra = true;
                chosen_multi_to = multi_to_bra;
            }
        } else {
            if (bb.avg_nprim * 1.5 <= kb.avg_nprim && bra_fits_mid) {
                outer_is_bra = true;
            } else {
                outer_is_bra = false;
                chosen_multi_to = multi_to_ket;
            }
        }
    } else if (can_bra_out && can_ket_out) {
        if (bra_fits_mid != ket_fits_mid) {
            outer_is_bra = bra_fits_mid;
        } else if (bb.avg_nprim != kb.avg_nprim) {
            outer_is_bra = (bb.avg_nprim < kb.avg_nprim);
        } else {
            outer_is_bra = (w_per_q_bra_out <= w_per_q_ket_out);
        }
    } else {
        outer_is_bra = can_bra_out;
    }

    const auto& ob = outer_is_bra ? bb : kb;
    const auto& ib_info = outer_is_bra ? kb : bb;
    const Eri4cPairCandD0* d_oc = outer_is_bra ? d_bb : d_kb;
    const Eri4cPairCandD0* d_ic = outer_is_bra ? d_kb : d_bb;
    const bool o_has_e = outer_is_bra ? ctx.have_bra_e : ctx.have_ket_e;
    const bool i_has_e = outer_is_bra ? ctx.have_ket_e : ctx.have_bra_e;
    const int w_per_q = outer_is_bra ? w_per_q_bra_out : w_per_q_ket_out;
    const bool use_mid_cached =
        (chosen_multi_to == 0 && o_has_e && i_has_e &&
         L_tot <= 9 && ob.dim_pair <= 64 &&
         ib_info.dim_pair <= mid_max_in_dim_for_out_4c(ob.dim_pair, L_tot) &&
         2 * w_per_q <= mid_w_cap);

    if (chosen_multi_to > 0) {
        launch_eri4c_d0_hermite_multi_out(
            ctx, ob, ib_info, d_oc, d_ic,
            outer_is_bra, braket_sym, diag_sym, chosen_multi_to, w_per_q);
    } else if (use_mid_cached) {
        launch_eri4c_d0_hermite_mid_cached(
            ctx, ob, ib_info, d_oc, d_ic,
            outer_is_bra, braket_sym, diag_sym, w_per_q);
    } else {
        launch_eri4c_d0_hermite_large_quartet(
            ctx, ob, ib_info, d_oc, d_ic,
            outer_is_bra, braket_sym, diag_sym, w_per_q);
    }
}

void launch_eri4c_d0_high_l_rys(
    GpuWorkspaceImpl& ws_impl,
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym,
    unsigned int max_high_l_blocks)
{
    const std::size_t n_pairs =
        static_cast<std::size_t>(bb.count) * static_cast<std::size_t>(kb.count);
    const std::size_t stride =
        static_cast<std::size_t>(std::max(1, bb.ncart_pair * kb.ncart_pair));
    const unsigned int mem_cap_blocks = static_cast<unsigned int>(
        std::max<std::size_t>(1u, kMaxEri4cDeviceDoubles / (2u * stride)));
    const unsigned int grid = std::min({
        static_cast<unsigned int>(std::min<std::size_t>(n_pairs, max_high_l_blocks)),
        max_high_l_blocks,
        mem_cap_blocks});

    GpuScratchScope hl_scope(ws_impl.scratch_arena, ctx.stream);
    double* d_hl_cart =
        hl_scope.alloc<double>(static_cast<std::size_t>(grid) * stride);
    double* d_hl_xform =
        hl_scope.alloc<double>(static_cast<std::size_t>(grid) * stride);
    double* d_hl_vrr = (bb.prod_l1 * kb.prod_l1 > kPhCylSharedVrrMaxAxis)
        ? hl_scope.alloc<double>(static_cast<std::size_t>(grid) * 3u * 2401u)
        : nullptr;

    eri4c_block_d0_high_l_2d_kernel<<<grid, kEri4cTier2Threads, 0, ctx.stream>>>(
        d_bb, bb.count, d_kb, kb.count, braket_sym, diag_sym,
        ctx.scr_mode, ctx.abs_ps, ctx.scr_thresh,
        ctx.bra_cache->d_shells.data(),
        ctx.bra_cache->d_shell_pairs.data(),
        ctx.bra_cache->d_prim_pairs.data(),
        ctx.ket_cache->d_shells.data(),
        ctx.ket_cache->d_shell_pairs.data(),
        ctx.ket_cache->d_prim_pairs.data(),
        ctx.rsh, ctx.prescale, ctx.tables,
        ctx.n2, ctx.n3, ctx.n4, stride,
        d_hl_cart, d_hl_xform, d_hl_vrr, ctx.d_dst);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void dispatch_eri4c_d0_bucket_pair(
    GpuWorkspaceImpl& ws_impl,
    const Eri4cD0BucketLaunchCtx& ctx,
    const PairBucketInfo4c& bb,
    const PairBucketInfo4c& kb,
    const Eri4cPairCandD0* d_bb,
    const Eri4cPairCandD0* d_kb,
    bool braket_sym,
    bool diag_sym,
    unsigned int max_high_l_blocks)
{
    const int L_tot = bb.l_sum + kb.l_sum;
    const bool all_l_le_4 =
        (bb.l1 <= 4 && bb.l2 <= 4 && kb.l1 <= 4 && kb.l2 <= 4);
    const int e_bra_sz = gpu_num_hermite(bb.l_sum) * bb.dim_pair;
    const int e_ket_sz = gpu_num_hermite(kb.l_sum) * kb.dim_pair;
    const bool has_ss_side = (bb.l_sum == 0 || kb.l_sum == 0);
    const bool heavy_is_bra = (kb.l_sum == 0);
    const int e_H_sz = heavy_is_bra ? e_bra_sz : e_ket_sz;
    const int dim_H = heavy_is_bra ? bb.dim_pair : kb.dim_pair;

    const int w_per_q_bra_out = kb.dim_pair * gpu_num_hermite(bb.l_sum);
    const int w_per_q_ket_out = bb.dim_pair * gpu_num_hermite(kb.l_sum);
    const bool can_bra_out =
        (w_per_q_bra_out <= kEri4cMaxEPairDoubles &&
         bb.dim_pair <= 64 &&
         kb.dim_pair <= max_in_dim_for_out_4c(bb.dim_pair));
    const bool can_ket_out =
        (w_per_q_ket_out <= kEri4cMaxEPairDoubles &&
         kb.dim_pair <= 64 &&
         bb.dim_pair <= max_in_dim_for_out_4c(kb.dim_pair));

    if (L_tot == 0) {
        launch_eri4c_d0_ssss(ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym);
    } else if (all_l_le_4 && has_ss_side && L_tot >= 1 && L_tot <= 8 &&
               dim_H <= 64 && (heavy_is_bra ? ctx.have_bra_e : ctx.have_ket_e)) {
        launch_eri4c_d0_ss_stream(ctx, bb, kb, d_bb, d_kb, heavy_is_bra, braket_sym);
    } else if (all_l_le_4 && !has_ss_side && L_tot >= 2 && L_tot <= 4 &&
               ctx.have_bra_e && ctx.have_ket_e &&
               !(L_tot == 4 && bb.dim_pair * kb.dim_pair >= 36 &&
                 bb.max_nprim <= 2 && kb.max_nprim <= 2 &&
                 (can_bra_out || can_ket_out))) {
        launch_eri4c_d0_low_l_md(ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym);
    } else if (L_tot <= 4) {
        launch_eri4c_d0_low_l_rys(ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym);
    } else if (all_l_le_4 && has_ss_side && L_tot <= 8 && dim_H <= 64 &&
               e_H_sz <= kEri4cMaxEPairDoubles &&
               e_H_sz + gpu_num_hermite(L_tot) <= kEri4cTiledPoolDoubles) {
        launch_eri4c_d0_hermite_ss_tiled(
            ctx, bb, kb, d_bb, d_kb, heavy_is_bra, braket_sym);
    } else if (all_l_le_4 && !has_ss_side && L_tot >= 5 && L_tot <= 12 &&
               ctx.have_bra_e && ctx.have_ket_e &&
               bb.max_nprim > 0 && kb.max_nprim > 0 &&
               bb.count > 0 && kb.count > 0 &&
               should_use_eri4c_d0_gemm(
                   bb, kb, L_tot, can_bra_out, can_ket_out,
                   w_per_q_bra_out, w_per_q_ket_out)) {
        dispatch_eri4c_d0_gemm(
            ws_impl, ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym);
    } else if (all_l_le_4 && !has_ss_side && L_tot <= 12 &&
               (can_bra_out || can_ket_out)) {
        dispatch_eri4c_d0_hermite_general(
            ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym,
            can_bra_out, can_ket_out, w_per_q_bra_out, w_per_q_ket_out);
    } else {
        launch_eri4c_d0_high_l_rys(
            ws_impl, ctx, bb, kb, d_bb, d_kb, braket_sym, diag_sym,
            max_high_l_blocks);
    }
}

void launch_eri4c_d0_post_symmetrize(
    double* d_chunk_dst,
    std::size_t chunk_n1,
    std::size_t n2,
    std::size_t n3,
    std::size_t n34,
    bool post_sym_bra,
    bool post_sym_ket,
    cudaStream_t stream)
{
    if (post_sym_ket) {
        const int n_b1_i = static_cast<int>(chunk_n1);
        const int n_b2_i = static_cast<int>(n2);
        const int n_k_i = static_cast<int>(n3);
        const std::size_t n_ket_tiles = (n3 + 31u) / 32u;
        const std::size_t n_tri_tiles_sz = n_ket_tiles * (n_ket_tiles + 1u) / 2u;
        const unsigned int n_tri_tiles = static_cast<unsigned int>(n_tri_tiles_sz);
        const std::size_t n_planes = post_sym_bra
            ? (chunk_n1 * (chunk_n1 + 1u) / 2u)
            : (chunk_n1 * n2);
        const unsigned int gy_sym = static_cast<unsigned int>(
            std::min<std::size_t>(65535u, n_planes));
        if (n_tri_tiles > 0u && gy_sym > 0u) {
            eri4c_symmetrize_ket_planes_kernel<<<
                dim3(n_tri_tiles, gy_sym), dim3(32u, 8u), 0, stream>>>(
                d_chunk_dst, n_b1_i, n_b2_i, n_k_i, static_cast<int>(n_ket_tiles), post_sym_bra);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (post_sym_bra) {
        const int n_b_i = static_cast<int>(chunk_n1);
        const std::size_t n_strict = (chunk_n1 > 0u) ? (chunk_n1 * (chunk_n1 - 1u) / 2u) : 0u;
        if (n_strict > 0u && n34 > 0u) {
            const unsigned int gx_sym = static_cast<unsigned int>(
                std::min<std::size_t>(1024u, (n34 + 255u) / 256u));
            const unsigned int gy_sym = static_cast<unsigned int>(
                std::min<std::size_t>(65535u, n_strict));
            eri4c_symmetrize_bra_slabs_kernel<<<
                dim3(gx_sym, gy_sym), 256u, 0, stream>>>(
                d_chunk_dst, n_b_i, n34);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    }
}

}  // namespace

void rys_or_general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller =
        out_is_device ? "libaoint::gpu::compute4c_block_device" : "libaoint::gpu::compute4c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(std::string(caller) + ": deriv_order must be 0, 1, or 2");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t n1 = bra_basis.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = bra_basis.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ket_basis.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n4 = ket_basis.shell_range_nbf(s4_begin, s4_end);
    const std::size_t nsets = ev.nshellsets();

    const std::size_t n34 = checked_mul_size(n3, n4, caller);
    const std::size_t n234 = checked_mul_size(n2, n34, caller);
    const std::size_t vol = checked_mul_size(n1, n234, caller);
    const std::size_t total_elems = checked_mul_size(nsets, vol, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_compute4c_block_gpu(
            ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
            out_or_d_out, out_is_device, ws, cutoff);
        return;
    }

    auto zero_output = [&]() {
        if (out_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
    };

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        zero_output();
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const bool same_ctx =
        bra_basis.same_shells(ket_basis) &&
        (bra_basis.shell2atom() == ket_basis.shell2atom());
    const SchwarzBounds* sb = ev.schwarz_bounds();

    auto& bra_cache = ws_impl.basis_cache;
    bra_cache.prepare(
        bra_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        same_ctx ? sb : nullptr,
        /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, deriv);

    auto& ket_cache = same_ctx ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_ctx) {
        ket_cache.prepare(
            ket_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            nullptr,
            /*want_auto_schwarz=*/false,
            rsh_full, rsh_erf, rsh_omega,
            stream, deriv);
    }

    const auto& b_shells = bra_basis.shells();
    const auto& k_shells = ket_basis.shells();
    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf1_base = b_sh2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = b_sh2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = k_sh2bf[static_cast<std::size_t>(s3_begin)];
    const std::size_t bf4_base = k_sh2bf[static_cast<std::size_t>(s4_begin)];

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    if (deriv != 0) {
        launch_eri4c_block_deriv_gpu(
            deriv, bra_basis, ket_basis, same_ctx,
            s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
            n1, n2, n3, n4, nsets,
            sb, scr_method, use_ln_scr, eff_cutoff, ln_cut,
            rsh, prescale, out_or_d_out, out_is_device, ws);
        return;
    }

    const bool has_sb_d0 = (eff_cutoff > 0.0 && sb != nullptr);
    const GpuD0ScreenMode scr_mode =
        has_sb_d0 ? GpuD0ScreenMode::schwarz
                  : (use_ln_scr ? GpuD0ScreenMode::ln_est : GpuD0ScreenMode::none);
    const double scr_thresh =
        has_sb_d0 ? eff_cutoff : (use_ln_scr ? ln_cut : 0.0);

    const bool will_single_pass =
        out_is_device || (total_elems <= kMaxEri4cDeviceDoubles);
    const bool post_sym_bra =
        will_single_pass && (nsets == 1u) &&
        (s1_begin == s2_begin) && (s1_end == s2_end) &&
        (n1 == n2) && (n1 >= 24u) &&
        (total_elems >= (1u << 20));
    const bool post_sym_ket =
        post_sym_bra &&
        (s3_begin == s4_begin) && (s3_end == s4_end) &&
        (n3 == n4) && (n3 >= 24u);

    std::vector<PairBucketInfo4c> active_ket_bkts;
    std::vector<Eri4cPairCandD0> flat_ket_cands;
    build_pair_buckets_4c(
        s3_begin, s3_end, s4_begin, s4_end,
        bf3_base, bf4_base, post_sym_ket, k_shells, k_sh2bf, ket_cache,
        has_sb_d0, sb, abs_ps, use_ln_scr, scr_method, ln_cut, scr_mode,
        active_ket_bkts, flat_ket_cands);

    if (active_ket_bkts.empty()) {
        zero_output();
        return;
    }

    const unsigned int max_high_l_blocks = static_cast<unsigned int>(
        std::max(1, 16 * ws_impl.multi_processor_count));
    const GpuMathTablesView tables_view = *ws_impl.tables;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = cur_s1;
        std::size_t chunk_n1 = 0;
        if (out_is_device) {
            next_s1 = s1_end;
            chunk_n1 = n1;
        } else {
            while (next_s1 < s1_end) {
                const std::size_t sh_sz = bra_basis.shell_size(next_s1);
                const std::size_t cand_n1 = chunk_n1 + sh_sz;
                const std::size_t cand_total = cand_n1 * n234 * nsets;
                if (next_s1 > cur_s1 && cand_total > kMaxEri4cDeviceDoubles) {
                    break;
                }
                chunk_n1 = cand_n1;
                ++next_s1;
            }
        }

        const bool single_pass = (cur_s1 == s1_begin && next_s1 == s1_end);
        const std::size_t bf1_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_s1)];
        const std::size_t chunk_vol = chunk_n1 * n234;
        const std::size_t chunk_total = nsets * chunk_vol;

        GpuScratchScope out_scope(ws_impl.scratch_arena, stream);
        double* d_chunk_dst = nullptr;
        if (out_is_device && single_pass) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, chunk_total * sizeof(double), stream));
            d_chunk_dst = out_or_d_out;
        } else {
            d_chunk_dst = out_scope.zero<double>(chunk_total);
        }

        const bool use_braket_sym =
            same_ctx && single_pass &&
            (s1_begin == s3_begin) && (s1_end == s3_end) &&
            (s2_begin == s4_begin) && (s2_end == s4_end);

        std::vector<PairBucketInfo4c> local_bra_bkts;
        std::vector<Eri4cPairCandD0> local_bra_cands;
        if (!use_braket_sym) {
            build_pair_buckets_4c(
                cur_s1, next_s1, s2_begin, s2_end,
                bf1_chunk_base, bf2_base, post_sym_bra && single_pass,
                b_shells, b_sh2bf, bra_cache,
                has_sb_d0, sb, abs_ps, use_ln_scr, scr_method, ln_cut, scr_mode,
                local_bra_bkts, local_bra_cands);
        }
        const auto& active_bra_bkts = use_braket_sym ? active_ket_bkts : local_bra_bkts;
        const auto& flat_bra_cands = use_braket_sym ? flat_ket_cands : local_bra_cands;

        if (!active_bra_bkts.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            Eri4cPairCandD0* d_ket_cands =
                chunk_scope.alloc<Eri4cPairCandD0>(flat_ket_cands.size());
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_ket_cands, flat_ket_cands.data(),
                flat_ket_cands.size() * sizeof(Eri4cPairCandD0),
                cudaMemcpyHostToDevice, stream));
            Eri4cPairCandD0* d_bra_cands = d_ket_cands;
            if (!use_braket_sym) {
                d_bra_cands = chunk_scope.alloc<Eri4cPairCandD0>(flat_bra_cands.size());
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    d_bra_cands, flat_bra_cands.data(),
                    flat_bra_cands.size() * sizeof(Eri4cPairCandD0),
                    cudaMemcpyHostToDevice, stream));
            }

            bool need_bra_e_cache = false;
            bool need_ket_e_cache = false;
            for (std::size_t bi = 0; bi < active_bra_bkts.size(); ++bi) {
                const auto& bb = active_bra_bkts[bi];
                const std::size_t ki_end =
                    use_braket_sym ? (bi + 1u) : active_ket_bkts.size();
                for (std::size_t ki = 0; ki < ki_end; ++ki) {
                    const auto& kb = active_ket_bkts[ki];
                    if (!pass_d0_pair_screen_device(
                            scr_mode, bb.max_scr, kb.max_scr, abs_ps, scr_thresh)) {
                        continue;
                    }
                    const int L_tot = bb.l_sum + kb.l_sum;
                    if (L_tot >= 1 && L_tot <= 12 &&
                        bb.l1 <= 4 && bb.l2 <= 4 && kb.l1 <= 4 && kb.l2 <= 4) {
                        if (bb.l_sum > 0) need_bra_e_cache = true;
                        if (kb.l_sum > 0) need_ket_e_cache = true;
                    }
                }
            }
            const bool have_bra_e =
                need_bra_e_cache && bra_cache.ensure_e_tilde_cache(tables_view, stream);
            const bool have_ket_e =
                same_ctx
                    ? (need_ket_e_cache &&
                       (have_bra_e || bra_cache.ensure_e_tilde_cache(tables_view, stream)))
                    : (need_ket_e_cache && ket_cache.ensure_e_tilde_cache(tables_view, stream));

            const Eri4cD0BucketLaunchCtx launch_ctx{
                stream, &bra_cache, &ket_cache, have_bra_e, have_ket_e,
                scr_mode, abs_ps, scr_thresh, rsh, prescale, tables_view,
                n2, n3, n4, d_chunk_dst};

            for (std::size_t bi = 0; bi < active_bra_bkts.size(); ++bi) {
                const auto& bb = active_bra_bkts[bi];
                const std::size_t ki_end =
                    use_braket_sym ? (bi + 1u) : active_ket_bkts.size();
                for (std::size_t ki = 0; ki < ki_end; ++ki) {
                    const auto& kb = active_ket_bkts[ki];
                    if (!pass_d0_pair_screen_device(
                            scr_mode, bb.max_scr, kb.max_scr, abs_ps, scr_thresh)) {
                        continue;
                    }
                    dispatch_eri4c_d0_bucket_pair(
                        ws_impl, launch_ctx, bb, kb,
                        d_bra_cands + bb.offset, d_ket_cands + kb.offset,
                        use_braket_sym, use_braket_sym && (bi == ki),
                        max_high_l_blocks);
                }
            }

            if (single_pass && (post_sym_ket || post_sym_bra)) {
                launch_eri4c_d0_post_symmetrize(
                    d_chunk_dst, chunk_n1, n2, n3, n34,
                    post_sym_bra, post_sym_ket, stream);
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n234;
        if (out_is_device) {
            if (!single_pass) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    out_or_d_out + r1_dst_off,
                    d_chunk_dst,
                    chunk_vol * sizeof(double),
                    cudaMemcpyDeviceToDevice,
                    stream));
            }
        } else {
            if (single_pass) {
                out_scope.copy_d2h(out_or_d_out, d_chunk_dst, chunk_total);
            } else {
                out_scope.copy_d2h(out_or_d_out + r1_dst_off, d_chunk_dst, chunk_vol);
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_s1 = next_s1;
    }
}

}  // namespace detail

void compute4c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_compute4c_block_gpu(
        ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
        out, /*out_is_device=*/false, ws, cutoff);
}

}  // namespace libaoint::gpu
