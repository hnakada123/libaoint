// SPDX-License-Identifier: Apache-2.0
//
// 1-pass SIMD Direct Rys 1st and 2nd nuclear-coordinate derivative evaluators.

#include "rys_direct.hpp"
#include "rys_direct_internal.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define LIBAOINT_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define LIBAOINT_ALWAYS_INLINE inline
#endif

namespace libaoint::engine {

namespace {

using detail::DirectRysFrame;
using detail::DirectRysPreparedPair;
using detail::build_direct_rys_axis_simd_seeded;
using detail::cart_component;
using detail::direct_rys_scratch;
using detail::fill_rys_config_root_batches;
using detail::fill_rys_config_roots;
using detail::rys_config_total_roots;
using detail::hadd4_vec4_add;
using detail::prepare_direct_frame_global;
using detail::prepare_direct_pairs_in_frame;

// Maximum pre-sliced 1D buffer budget (512 KiB = L2 cache size) for fusing
// multiple primitive-quartet groups into a single pass.
constexpr std::size_t kMaxPreSliceBytes = 512u * 1024u;
// L2-resident Cartesian tile threshold (32,768 doubles = 256 KiB). Quartets
// at or below this threshold transform whole blocks at once; larger high-AM
// quartets (e.g. (ff|ff)..(gg|gg) d2 up to 18.2 MiB) tile over `ab` chunks
// and apply early Ket Cart->Pure reduction in L2 cache.
constexpr std::size_t kL2CartTileDoubles = 32768u;

struct RysDerivBaseTables {
    static constexpr int kRysDim = rys::L_MAX + 1;
    static constexpr int kMax1D = kRysDim * kRysDim * kRysDim * kRysDim;
    static constexpr int kMaxPairCart = ncart(rys::L_MAX) * ncart(rys::L_MAX);

    std::uint32_t cached_key = 0xFFFFFFFFu;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int nAB_1d = 0, nCD_1d = 0;
    std::size_t n_cart = 0;
    std::size_t ext_axis_size = 0;
    int ext_step[4]{};
    int n1d = 0;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    unsigned short ab_ax[3][kMaxPairCart];
    unsigned short cd_ax[3][kMaxPairCart];
};

struct RysDerivScratch {
    RysDerivBaseTables tbl;
    std::vector<Simd> slice_buf;
    std::vector<double> tile_cd;
    std::vector<double> tile_ket_out;
    std::vector<double> half_acc;
    std::vector<double> cart_acc;
    std::vector<double> batch_out;
    std::vector<double> ord_buf;
};

RysDerivScratch& rys_deriv_scratch()
{
    static thread_local RysDerivScratch s;
    return s;
}

inline bool is_global_xl_axis_identity(int l, ShellAxisMode m) noexcept
{
    return l <= 0 || m == ShellAxisMode::xl_cartesian ||
           (l == 1 && m == ShellAxisMode::uniform_cartesian);
}

template <class T>
LIBAOINT_ALWAYS_INLINE void ensure_vec_size(std::vector<T>& v, std::size_t n)
{
    if (v.size() < n) v.resize(n);
}

void build_rys_deriv_base_tables(
    const std::array<int, 4>& l_arr,
    const std::array<int, 4>& l_ext,
    RysDerivBaseTables& tbl)
{
    const std::uint32_t key =
        static_cast<std::uint32_t>(l_arr[0] & 0xF) |
        (static_cast<std::uint32_t>(l_arr[1] & 0xF) << 4) |
        (static_cast<std::uint32_t>(l_arr[2] & 0xF) << 8) |
        (static_cast<std::uint32_t>(l_arr[3] & 0xF) << 12) |
        (static_cast<std::uint32_t>(l_ext[0] & 0xF) << 16) |
        (static_cast<std::uint32_t>(l_ext[1] & 0xF) << 20) |
        (static_cast<std::uint32_t>(l_ext[2] & 0xF) << 24) |
        (static_cast<std::uint32_t>(l_ext[3] & 0xF) << 28);
    if (tbl.cached_key == key) [[likely]] return;
    tbl.cached_key = key;

    const int la = l_arr[0], lb = l_arr[1], lc = l_arr[2], ld = l_arr[3];
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;

    tbl.na = ncart(la);
    tbl.nb = ncart(lb);
    tbl.nc = ncart(lc);
    tbl.nd = ncart(ld);
    tbl.nAB = tbl.na * tbl.nb;
    tbl.nCD = tbl.nc * tbl.nd;
    tbl.nAB_1d = (la + 1) * (lb + 1);
    tbl.nCD_1d = (lc + 1) * (ld + 1);
    tbl.n_cart = static_cast<std::size_t>(tbl.nAB) * tbl.nCD;
    tbl.ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[0] = 1;
    tbl.ext_step[1] = la_e + 1;
    tbl.ext_step[2] = (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[3] = (lc_e + 1) * (mmax_e + 1) * (la_e + 1);

    tbl.n1d = tbl.nAB_1d * tbl.nCD_1d;
    for (int p1 = 0; p1 <= lb; ++p1) {
        for (int p0 = 0; p0 <= la; ++p0) {
            const int ab_1d = p1 * (la + 1) + p0;
            for (int p3 = 0; p3 <= ld; ++p3) {
                for (int p2 = 0; p2 <= lc; ++p2) {
                    const int cd_1d = p3 * (lc + 1) + p2;
                    const int idx = ab_1d * tbl.nCD_1d + cd_1d;
                    tbl.ext_of_base[idx] =
                        p3 * tbl.ext_step[3] + p2 * tbl.ext_step[2] +
                        p1 * tbl.ext_step[1] + p0;
                    tbl.pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    tbl.pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    tbl.pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    tbl.pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    for (int ia = 0; ia < tbl.na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < tbl.nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * tbl.nb + ib;
            tbl.ab_ax[0][ab] =
                static_cast<unsigned short>((cb.lx * (la + 1) + ca.lx) * tbl.nCD_1d);
            tbl.ab_ax[1][ab] =
                static_cast<unsigned short>((cb.ly * (la + 1) + ca.ly) * tbl.nCD_1d);
            tbl.ab_ax[2][ab] =
                static_cast<unsigned short>((cb.lz * (la + 1) + ca.lz) * tbl.nCD_1d);
        }
    }
    for (int ic = 0; ic < tbl.nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < tbl.nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * tbl.nd + id;
            tbl.cd_ax[0][cd] = static_cast<unsigned short>(cdv.lx * (lc + 1) + cc.lx);
            tbl.cd_ax[1][cd] = static_cast<unsigned short>(cdv.ly * (lc + 1) + cc.ly);
            tbl.cd_ax[2][cd] = static_cast<unsigned short>(cdv.lz * (lc + 1) + cc.lz);
        }
    }
}

template <bool Overwrite>
LIBAOINT_ALWAYS_INLINE void write_or_add_hsum4(
    const Simd& s0, const Simd& s1, const Simd& s2, const Simd& s3,
    double* __restrict__ dst) noexcept
{
    if constexpr (Overwrite) {
        hsum4(s0, s1, s2, s3).storeu(dst);
    } else {
        hadd4_vec4_add(s0, s1, s2, s3, dst);
    }
}

// Register-resident 1-factor axis-group contraction (at most 12 YMM registers
// live for NB <= 2: 8 for p0..p3/q0..q3 + 4 for s0..s3 -> zero stack spills).
template <bool Overwrite, int NB>
LIBAOINT_ALWAYS_INLINE void contract_1factor_group_row(
    int nb_group,
    const Simd* const d_b0[],
    const Simd* const d_b1[],
    const Simd* __restrict__ p1_0,
    const Simd* __restrict__ p2_0,
    const Simd* __restrict__ p1_1,
    const Simd* __restrict__ p2_1,
    const unsigned short* __restrict__ kd,
    const unsigned short* __restrict__ k1,
    const unsigned short* __restrict__ k2,
    int nCD,
    double* const grp_dst[]) noexcept
{
    int cd = 0;
    for (; cd + 4 <= nCD; cd += 4) {
        const auto d0_i = kd[cd + 0], d1_i = kd[cd + 1], d2_i = kd[cd + 2], d3_i = kd[cd + 3];
        const Simd p0 = p1_0[k1[cd + 0]] * p2_0[k2[cd + 0]];
        const Simd p1 = p1_0[k1[cd + 1]] * p2_0[k2[cd + 1]];
        const Simd p2 = p1_0[k1[cd + 2]] * p2_0[k2[cd + 2]];
        const Simd p3 = p1_0[k1[cd + 3]] * p2_0[k2[cd + 3]];
        if constexpr (NB == 1) {
            for (int m = 0; m < nb_group; ++m) {
                const Simd* __restrict__ dv0 = d_b0[m];
                write_or_add_hsum4<Overwrite>(
                    dv0[d0_i] * p0, dv0[d1_i] * p1, dv0[d2_i] * p2, dv0[d3_i] * p3,
                    grp_dst[m] + cd);
            }
        } else {
            const Simd q0 = p1_1[k1[cd + 0]] * p2_1[k2[cd + 0]];
            const Simd q1 = p1_1[k1[cd + 1]] * p2_1[k2[cd + 1]];
            const Simd q2 = p1_1[k1[cd + 2]] * p2_1[k2[cd + 2]];
            const Simd q3 = p1_1[k1[cd + 3]] * p2_1[k2[cd + 3]];
            for (int m = 0; m < nb_group; ++m) {
                const Simd* __restrict__ dv0 = d_b0[m];
                const Simd* __restrict__ dv1 = d_b1[m];
                write_or_add_hsum4<Overwrite>(
                    dv0[d0_i] * p0 + dv1[d0_i] * q0,
                    dv0[d1_i] * p1 + dv1[d1_i] * q1,
                    dv0[d2_i] * p2 + dv1[d2_i] * q2,
                    dv0[d3_i] * p3 + dv1[d3_i] * q3,
                    grp_dst[m] + cd);
            }
        }
    }
    for (; cd < nCD; ++cd) {
        const auto di = kd[cd];
        const Simd p0 = p1_0[k1[cd]] * p2_0[k2[cd]];
        if constexpr (NB == 1) {
            for (int m = 0; m < nb_group; ++m) {
                const double val = hsum(d_b0[m][di] * p0);
                if constexpr (Overwrite) grp_dst[m][cd] = val;
                else grp_dst[m][cd] += val;
            }
        } else {
            const Simd q0 = p1_1[k1[cd]] * p2_1[k2[cd]];
            for (int m = 0; m < nb_group; ++m) {
                const double val = hsum(d_b0[m][di] * p0 + d_b1[m][di] * q0);
                if constexpr (Overwrite) grp_dst[m][cd] = val;
                else grp_dst[m][cd] += val;
            }
        }
    }
}

template <bool Overwrite, int NB>
LIBAOINT_ALWAYS_INLINE void contract_cross_group_row(
    int nb_group,
    const Simd* const d1i_b0[],
    const Simd* const d1j_b0[],
    const Simd* const d1i_b1[],
    const Simd* const d1j_b1[],
    const Simd* __restrict__ bo_0,
    const Simd* __restrict__ bo_1,
    const unsigned short* __restrict__ ki,
    const unsigned short* __restrict__ kj,
    const unsigned short* __restrict__ ko,
    int nCD,
    double* const grp_dst[]) noexcept
{
    int cd = 0;
    for (; cd + 4 <= nCD; cd += 4) {
        const auto i0 = ki[cd + 0], i1 = ki[cd + 1], i2 = ki[cd + 2], i3 = ki[cd + 3];
        const auto j0 = kj[cd + 0], j1 = kj[cd + 1], j2 = kj[cd + 2], j3 = kj[cd + 3];
        const Simd b0 = bo_0[ko[cd + 0]];
        const Simd b1 = bo_0[ko[cd + 1]];
        const Simd b2 = bo_0[ko[cd + 2]];
        const Simd b3 = bo_0[ko[cd + 3]];
        if constexpr (NB == 1) {
            for (int m = 0; m < nb_group; ++m) {
                const Simd* __restrict__ di0 = d1i_b0[m];
                const Simd* __restrict__ dj0 = d1j_b0[m];
                write_or_add_hsum4<Overwrite>(
                    (di0[i0] * dj0[j0]) * b0,
                    (di0[i1] * dj0[j1]) * b1,
                    (di0[i2] * dj0[j2]) * b2,
                    (di0[i3] * dj0[j3]) * b3,
                    grp_dst[m] + cd);
            }
        } else {
            const Simd c0 = bo_1[ko[cd + 0]];
            const Simd c1 = bo_1[ko[cd + 1]];
            const Simd c2 = bo_1[ko[cd + 2]];
            const Simd c3 = bo_1[ko[cd + 3]];
            for (int m = 0; m < nb_group; ++m) {
                const Simd* __restrict__ di0 = d1i_b0[m];
                const Simd* __restrict__ dj0 = d1j_b0[m];
                const Simd* __restrict__ di1 = d1i_b1[m];
                const Simd* __restrict__ dj1 = d1j_b1[m];
                write_or_add_hsum4<Overwrite>(
                    (di0[i0] * dj0[j0]) * b0 + (di1[i0] * dj1[j0]) * c0,
                    (di0[i1] * dj0[j1]) * b1 + (di1[i1] * dj1[j1]) * c1,
                    (di0[i2] * dj0[j2]) * b2 + (di1[i2] * dj1[j2]) * c2,
                    (di0[i3] * dj0[j3]) * b3 + (di1[i3] * dj1[j3]) * c3,
                    grp_dst[m] + cd);
            }
        }
    }
    for (; cd < nCD; ++cd) {
        const auto ii = ki[cd], jj = kj[cd];
        const Simd b0 = bo_0[ko[cd]];
        if constexpr (NB == 1) {
            for (int m = 0; m < nb_group; ++m) {
                const double val = hsum((d1i_b0[m][ii] * d1j_b0[m][jj]) * b0);
                if constexpr (Overwrite) grp_dst[m][cd] = val;
                else grp_dst[m][cd] += val;
            }
        } else {
            const Simd c0 = bo_1[ko[cd]];
            for (int m = 0; m < nb_group; ++m) {
                const double val = hsum(
                    (d1i_b0[m][ii] * d1j_b0[m][jj]) * b0 +
                    (d1i_b1[m][ii] * d1j_b1[m][jj]) * c0);
                if constexpr (Overwrite) grp_dst[m][cd] = val;
                else grp_dst[m][cd] += val;
            }
        }
    }
}

void transform_full_cart_blocks_to_ptrs(
    const std::array<int, 4>& l_arr,
    const std::array<ShellAxisMode, 4>& axis_modes,
    double prescale,
    int nblocks,
    std::size_t n_cart,
    std::size_t out_size,
    const double* cart_acc,
    double* const* block_out_ptrs,
    std::vector<double>& batch_out)
{
    if (nblocks > 1 && out_size <= 256u) {
        ensure_vec_size(batch_out, static_cast<std::size_t>(nblocks) * out_size);
        apply_global_xl_transform_batch_to_modes(
            l_arr, axis_modes, nblocks, prescale, cart_acc, batch_out.data());
        for (int blk = 0; blk < nblocks; ++blk) {
            std::memcpy(
                block_out_ptrs[blk],
                batch_out.data() + static_cast<std::size_t>(blk) * out_size,
                out_size * sizeof(double));
        }
        return;
    }
    for (int blk = 0; blk < nblocks; ++blk) {
        apply_global_xl_transform_to_modes(
            l_arr, axis_modes, prescale,
            cart_acc + static_cast<std::size_t>(blk) * n_cart,
            block_out_ptrs[blk]);
    }
}

bool compute_rys_quartet_deriv1_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;

    struct D1AxisBlock {
        int kind;  // 1 + ai
        int blk;
    };
    int act_centers[4]{};
    int nact = 0;
    D1AxisBlock ax_blocks[3][4]{};
    int n_ax_blocks[3]{};
    double* block_out_ptrs[12]{};
    int nblocks = 0;

    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) == 0) continue;
        bool any_ax = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (out[static_cast<std::size_t>(3 * c + ax)] != nullptr) any_ax = true;
        }
        if (!any_ax) continue;
        const int ai = nact;
        act_centers[nact++] = c;
        l_ext[static_cast<std::size_t>(c)] += 1;
        for (int ax = 0; ax < 3; ++ax) {
            double* p = out[static_cast<std::size_t>(3 * c + ax)];
            if (p == nullptr) continue;
            ax_blocks[ax][n_ax_blocks[ax]++] = {1 + ai, nblocks};
            block_out_ptrs[nblocks++] = p;
        }
    }
    if (nblocks == 0) return true;

    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const int nroots = (lsum + 1) / 2 + 1;
    const bool invalid_unit_pair =
        (is_unit_shell(*shells[0]) && is_unit_shell(*shells[1])) ||
        (is_unit_shell(*shells[2]) && is_unit_shell(*shells[3]));
    const int total_roots = rys_config_total_roots(config, nroots, invalid_unit_pair);
    if (total_roots < 0) return false;
    if (bra_pairs.empty() || ket_pairs.empty() || total_roots == 0) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(block_out_ptrs[b], block_out_ptrs[b] + out_size, 0.0);
        }
        return true;
    }

    auto& dscr = rys_deriv_scratch();
    auto& tbl = dscr.tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    const int n_bra = static_cast<int>(bra_pairs.size());
    const int n_ket = static_cast<int>(ket_pairs.size());
    prepare_direct_pairs_in_frame(frame, bra_pairs.data(), n_bra, frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs.data(), n_ket, frame.ket_second, scr.ket);

    ensure_vec_size(scr.axis_x, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_y, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_z, tbl.ext_axis_size);

    const int root_batches = (total_roots + 3) / 4;
    const int n_ket_vec4 = n_ket / 4;
    const int n_ket_rem = n_ket % 4;
    const int n_groups = n_bra * (n_ket_vec4 + n_ket_rem);
    const int batches_per_bra = n_ket_vec4 * total_roots + n_ket_rem * root_batches;
    const int total_all_batches = n_bra * batches_per_bra;
    const int max_group_batches =
        (n_ket_vec4 > 0) ? std::max(total_roots, root_batches) : root_batches;

    const int n_kinds = 1 + nact;  // 0: B, 1..nact: D1[ai]
    const std::size_t bytes_per_batch =
        static_cast<std::size_t>(3 * n_kinds) * n1d * sizeof(Simd);
    const bool single_pass =
        (n_groups == 1) ||
        (static_cast<std::size_t>(total_all_batches) * bytes_per_batch <= kMaxPreSliceBytes);
    const int nb_cap = single_pass ? total_all_batches : max_group_batches;

    ensure_vec_size(dscr.slice_buf, static_cast<std::size_t>(3 * n_kinds * nb_cap) * n1d);
    auto slice_ptr = [&](int ax, int kind, int b) noexcept -> Simd* {
        return dscr.slice_buf.data() +
               static_cast<std::size_t>((ax * n_kinds + kind) * nb_cap + b) * n1d;
    };

    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);

    auto extract_d1_batch_slices = [&](int b_slot, const Simd two_a[4]) noexcept {
        const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
        for (int ax = 0; ax < 3; ++ax) {
            const Simd* __restrict__ ie = ext_ptrs[ax];
            Simd* __restrict__ bs = slice_ptr(ax, 0, b_slot);
            for (int idx = 0; idx < n1d; ++idx) {
                bs[idx] = ie[tbl.ext_of_base[idx]];
            }
            for (int ai = 0; ai < nact; ++ai) {
                const int c = act_centers[ai];
                const int step = tbl.ext_step[c];
                const Simd v_two_a = two_a[c];
                const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                Simd* __restrict__ d1 = slice_ptr(ax, 1 + ai, b_slot);
                for (int idx = 0; idx < n1d; ++idx) {
                    const int e = tbl.ext_of_base[idx];
                    const int p = pw[idx];
                    const Simd up = v_two_a * ie[e + step];
                    d1[idx] = (p > 0) ? (up - Simd(static_cast<double>(p)) * ie[e - step]) : up;
                }
            }
        }
    };

    auto contract_ab_row_d1 = [&](int ab, int nb_total, bool init_overwrite,
                                  double* const dst_ptrs[12]) noexcept {
        const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
        static constexpr int kOther1[3] = {1, 0, 0};
        static constexpr int kOther2[3] = {2, 2, 1};

        for (int b0 = 0; b0 < nb_total; b0 += 2) {
            const int b_chunk = std::min(2, nb_total - b0);
            const bool ovw = init_overwrite && (b0 == 0);

            for (int ax = 0; ax < 3; ++ax) {
                const int nb_ax = n_ax_blocks[ax];
                if (nb_ax == 0) continue;
                const int o1 = kOther1[ax], o2 = kOther2[ax];
                const Simd* p1_0 = slice_ptr(o1, 0, b0) + b_off[o1];
                const Simd* p2_0 = slice_ptr(o2, 0, b0) + b_off[o2];
                const Simd* p1_1 = (b_chunk == 2) ? (slice_ptr(o1, 0, b0 + 1) + b_off[o1]) : nullptr;
                const Simd* p2_1 = (b_chunk == 2) ? (slice_ptr(o2, 0, b0 + 1) + b_off[o2]) : nullptr;

                const Simd* d_b0[4]{};
                const Simd* d_b1[4]{};
                double* grp_dst[4]{};
                for (int m = 0; m < nb_ax; ++m) {
                    const auto& sp = ax_blocks[ax][m];
                    d_b0[m] = slice_ptr(ax, sp.kind, b0) + b_off[ax];
                    if (b_chunk == 2) d_b1[m] = slice_ptr(ax, sp.kind, b0 + 1) + b_off[ax];
                    grp_dst[m] = dst_ptrs[sp.blk];
                }

                if (ovw) {
                    if (b_chunk == 1) {
                        contract_1factor_group_row<true, 1>(
                            nb_ax, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[ax], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    } else {
                        contract_1factor_group_row<true, 2>(
                            nb_ax, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[ax], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    }
                } else {
                    if (b_chunk == 1) {
                        contract_1factor_group_row<false, 1>(
                            nb_ax, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[ax], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    } else {
                        contract_1factor_group_row<false, 2>(
                            nb_ax, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[ax], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    }
                }
            }
        }
    };

    auto build_group_4ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m2x,
                                const Simd& v_bp_m2y,
                                const Simd& v_bp_m2z,
                                int ikp0,
                                int b_base) noexcept -> int {
        const auto& k0 = scr.ket[static_cast<std::size_t>(ikp0 + 0)];
        const auto& k1 = scr.ket[static_cast<std::size_t>(ikp0 + 1)];
        const auto& k2 = scr.ket[static_cast<std::size_t>(ikp0 + 2)];
        const auto& k3 = scr.ket[static_cast<std::size_t>(ikp0 + 3)];

        const Simd v_k_half_inv =
            make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
        const Simd v_k_m2x =
            make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
        const Simd v_k_m2y =
            make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
        const Simd v_k_m2z =
            make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

        alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
        alignas(32) double ex41h_lane[4], b10t_lane[4], bp01t_lane[4];
        alignas(32) double cx_lane[4], cy_lane[4], cz_lane[4];
        alignas(32) double cpx_lane[4], cpy_lane[4], cpz_lane[4];

        const DirectRysPreparedPair* kblock[4] = {&k0, &k1, &k2, &k3};
        for (int lane = 0; lane < 4; ++lane) {
            const auto& kp = *kblock[lane];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            fill_rys_config_roots(
                nroots, T, rho, base_pref,
                config, omega2,
                t2_lane[lane], prefW_lane[lane]);

            ex41h_lane[lane] = 0.5 * ex41;
            b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
            bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
            cx_lane[lane] = bp.zeta * pqx * ex41;
            cy_lane[lane] = bp.zeta * pqy * ex41;
            cz_lane[lane] = bp.zeta * pqz * ex41;
            cpx_lane[lane] = kp.zeta * pqx * ex41;
            cpy_lane[lane] = kp.zeta * pqy * ex41;
            cpz_lane[lane] = kp.zeta * pqz * ex41;
        }

        const Simd v_ex41h = load_simd(ex41h_lane);
        const Simd v_b10t = load_simd(b10t_lane);
        const Simd v_bp01t = load_simd(bp01t_lane);
        const Simd v_cx = load_simd(cx_lane);
        const Simd v_cy = load_simd(cy_lane);
        const Simd v_cz = load_simd(cz_lane);
        const Simd v_cpx = load_simd(cpx_lane);
        const Simd v_cpy = load_simd(cpy_lane);
        const Simd v_cpz = load_simd(cpz_lane);

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            make_simd4(2.0 * k0.ex1, 2.0 * k1.ex1, 2.0 * k2.ex1, 2.0 * k3.ex1),
            make_simd4(2.0 * k0.ex2, 2.0 * k1.ex2, 2.0 * k2.ex2, 2.0 * k3.ex2),
        };

        for (int b = 0; b < total_roots; ++b) {
            const Simd v_tr = make_simd4(
                t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
            const Simd v_seed = make_simd4(
                prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
            const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

            extract_d1_batch_slices(b_base + b, two_a);
        }
        return total_roots;
    };

    auto build_group_1ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m2x,
                                const Simd& v_bp_m2y,
                                const Simd& v_bp_m2z,
                                int ikp,
                                int b_base) noexcept -> int {
        const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
        const double pqx = bp.center[0] - kp.center[0];
        const double pqy = bp.center[1] - kp.center[1];
        const double pqz = bp.center[2] - kp.center[2];
        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
        const double rho = bp.zeta * kp.zeta * ex41;
        const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
        const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

        alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
        alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
        const int nbatches = fill_rys_config_root_batches(
            nroots, T, rho, base_pref,
            config, omega2,
            all_t2, all_prefW);

        const Simd v_ex41h(0.5 * ex41);
        const Simd v_k_half_inv(kp.half_inv);
        const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
        const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
        const Simd v_k_m2x(kp.minus_second[0]);
        const Simd v_k_m2y(kp.minus_second[1]);
        const Simd v_k_m2z(kp.minus_second[2]);
        const Simd v_cx(bp.zeta * pqx * ex41);
        const Simd v_cy(bp.zeta * pqy * ex41);
        const Simd v_cz(bp.zeta * pqz * ex41);
        const Simd v_cpx(kp.zeta * pqx * ex41);
        const Simd v_cpy(kp.zeta * pqy * ex41);
        const Simd v_cpz(kp.zeta * pqz * ex41);

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            Simd(2.0 * kp.ex1),
            Simd(2.0 * kp.ex2),
        };

        for (int b = 0; b < nbatches; ++b) {
            const Simd v_tr = load_simd(all_t2 + 4 * b);
            const Simd v_seed = load_simd(all_prefW + 4 * b);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
            const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

            extract_d1_batch_slices(b_base + b, two_a);
        }
        return nbatches;
    };

    const bool bra_id = is_global_xl_axis_identity(la, config.axis_modes[0]) &&
                        is_global_xl_axis_identity(lb, config.axis_modes[1]);
    const bool ket_id = is_global_xl_axis_identity(lc, config.axis_modes[2]) &&
                        is_global_xl_axis_identity(ld, config.axis_modes[3]);

    if (single_pass) {
        int b_cur = 0;
        for (int ibp = 0; ibp < n_bra; ++ibp) {
            const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
            const Simd v_bp_half_inv(bp.half_inv);
            const Simd v_bp_m2x(bp.minus_second[0]);
            const Simd v_bp_m2y(bp.minus_second[1]);
            const Simd v_bp_m2z(bp.minus_second[2]);
            int ikp = 0;
            for (; ikp + 4 <= n_ket; ikp += 4) {
                b_cur += build_group_4ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
            for (; ikp < n_ket; ++ikp) {
                b_cur += build_group_1ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
        }

        double* dst_ptrs[12]{};
        if (ket_id && bra_id && config.prescale == 1.0) {
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] = block_out_ptrs[blk] + row_off;
                }
                contract_ab_row_d1(ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }
            return true;
        }

        const std::size_t total_cart = static_cast<std::size_t>(nblocks) * n_cart;
        if (ket_id || total_cart <= kL2CartTileDoubles) {
            ensure_vec_size(dscr.cart_acc, total_cart);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d1(ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }
            transform_full_cart_blocks_to_ptrs(
                l_arr, config.axis_modes, config.prescale,
                nblocks, n_cart, out_size,
                dscr.cart_acc.data(), block_out_ptrs, dscr.batch_out);
            return true;
        }

        // Large high-AM quartet (> 256 KiB): L2-tiled `ab` chunks + early Ket transform.
        const std::size_t out_CD =
            static_cast<std::size_t>(out_dims[2]) * static_cast<std::size_t>(out_dims[3]);
        const int ab_tile = std::clamp(
            static_cast<int>(kL2CartTileDoubles / (static_cast<std::size_t>(nblocks) * nCD)),
            8, nAB);
        ensure_vec_size(dscr.tile_cd, static_cast<std::size_t>(nblocks) * ab_tile * nCD);
        ensure_vec_size(dscr.tile_ket_out, static_cast<std::size_t>(nblocks) * ab_tile * out_CD);
        if (!bra_id) {
            ensure_vec_size(dscr.half_acc, static_cast<std::size_t>(nblocks) * nAB * out_CD);
        }
        const double ket_scale = bra_id ? config.prescale : 1.0;

        for (int ab0 = 0; ab0 < nAB; ab0 += ab_tile) {
            const int ab_len = std::min(ab_tile, nAB - ab0);
            const std::size_t tile_blk_in_stride = static_cast<std::size_t>(ab_len) * nCD;
            const std::size_t tile_blk_out_stride = static_cast<std::size_t>(ab_len) * out_CD;

            for (int t = 0; t < ab_len; ++t) {
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.tile_cd.data() +
                        static_cast<std::size_t>(blk) * tile_blk_in_stride +
                        static_cast<std::size_t>(t) * nCD;
                }
                contract_ab_row_d1(ab0 + t, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }

            apply_global_xl_pair_batch_to_modes(
                lc, ld, config.axis_modes[2], config.axis_modes[3],
                nblocks * ab_len, 1, ket_scale,
                dscr.tile_cd.data(), dscr.tile_ket_out.data());

            const std::size_t dst_off = static_cast<std::size_t>(ab0) * out_CD;
            if (bra_id) {
                for (int blk = 0; blk < nblocks; ++blk) {
                    std::memcpy(
                        block_out_ptrs[blk] + dst_off,
                        dscr.tile_ket_out.data() + static_cast<std::size_t>(blk) * tile_blk_out_stride,
                        tile_blk_out_stride * sizeof(double));
                }
            } else {
                for (int blk = 0; blk < nblocks; ++blk) {
                    std::memcpy(
                        dscr.half_acc.data() + static_cast<std::size_t>(blk) * nAB * out_CD + dst_off,
                        dscr.tile_ket_out.data() + static_cast<std::size_t>(blk) * tile_blk_out_stride,
                        tile_blk_out_stride * sizeof(double));
                }
            }
        }
        if (bra_id) return true;

        for (int blk = 0; blk < nblocks; ++blk) {
            apply_global_xl_pair_batch_to_modes(
                la, lb, config.axis_modes[0], config.axis_modes[1],
                1, static_cast<int>(out_CD), config.prescale,
                dscr.half_acc.data() + static_cast<std::size_t>(blk) * nAB * out_CD,
                block_out_ptrs[blk]);
        }
        return true;
    }

    // Multi-group fallback when all-group pre-slicing exceeds 512 KiB budget.
    ensure_vec_size(dscr.cart_acc, static_cast<std::size_t>(nblocks) * n_cart);
    bool first_group = true;
    double* dst_ptrs[12]{};

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        int ikp = 0;
        for (; ikp + 4 <= n_ket; ikp += 4) {
            const int nb = build_group_4ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d1(ab, nb, first_group, dst_ptrs);
            }
            first_group = false;
        }
        for (; ikp < n_ket; ++ikp) {
            const int nb = build_group_1ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d1(ab, nb, first_group, dst_ptrs);
            }
            first_group = false;
        }
    }

    transform_full_cart_blocks_to_ptrs(
        l_arr, config.axis_modes, config.prescale,
        nblocks, n_cart, out_size,
        dscr.cart_acc.data(), block_out_ptrs, dscr.batch_out);
    return true;
}

bool compute_rys_quartet_deriv2_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int ai_of_center[4] = {-1, -1, -1, -1};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            ai_of_center[c] = nact;
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 2;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 2 > rys::LSUM_MAX) return false;

    int pair_slot_table[4][4]{};
    int npair = 0;
    for (int a = 0; a < nact; ++a) {
        for (int b = a + 1; b < nact; ++b) {
            pair_slot_table[a][b] = npair++;
        }
    }

    const int kind_d1_base = 1;
    const int kind_d2_same_base = 1 + nact;
    const int kind_d2_pair_base = 1 + 2 * nact;
    const int n_kinds = 1 + 2 * nact + npair;

    struct SameAxisBlock {
        int d2_kind;
        int blk;
    };
    struct CrossAxisBlock {
        int d1_kind_i;
        int d1_kind_j;
        int blk;
    };

    SameAxisBlock same_blocks[3][16]{};
    int n_same[3]{};
    CrossAxisBlock cross_blocks[3][24]{};
    int n_cross[3]{};
    double* block_out_ptrs[78]{};
    int nblocks = 0;

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same_c = (X == Y);
            const int ai = ai_of_center[X];
            const int aj = ai_of_center[Y];
            const int ps = same_c ? -1 : pair_slot_table[ai][aj];
            for (int i = 0; i < 3; ++i) {
                for (int j = same_c ? i : 0; j < 3; ++j) {
                    double* p = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (p == nullptr) continue;
                    const int blk = nblocks++;
                    block_out_ptrs[blk] = p;
                    if (i == j) {
                        const int kind = same_c ? (kind_d2_same_base + ai)
                                                : (kind_d2_pair_base + ps);
                        same_blocks[i][n_same[i]++] = {kind, blk};
                    } else {
                        int ax_i = i, ax_j = j;
                        int ci = ai, cj = aj;
                        if (ax_i > ax_j) {
                            std::swap(ax_i, ax_j);
                            std::swap(ci, cj);
                        }
                        const int cg = (ax_i == 0) ? (ax_j == 1 ? 0 : 1) : 2;
                        cross_blocks[cg][n_cross[cg]++] = {
                            kind_d1_base + ci, kind_d1_base + cj, blk};
                    }
                }
            }
        }
    }
    if (nblocks == 0) return true;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const int nroots = (lsum + 2) / 2 + 1;
    const bool invalid_unit_pair =
        (is_unit_shell(*shells[0]) && is_unit_shell(*shells[1])) ||
        (is_unit_shell(*shells[2]) && is_unit_shell(*shells[3]));
    const int total_roots = rys_config_total_roots(config, nroots, invalid_unit_pair);
    if (total_roots < 0) return false;
    if (bra_pairs.empty() || ket_pairs.empty() || total_roots == 0) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(block_out_ptrs[b], block_out_ptrs[b] + out_size, 0.0);
        }
        return true;
    }

    auto& dscr = rys_deriv_scratch();
    auto& tbl = dscr.tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    const int n_bra = static_cast<int>(bra_pairs.size());
    const int n_ket = static_cast<int>(ket_pairs.size());
    prepare_direct_pairs_in_frame(frame, bra_pairs.data(), n_bra, frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs.data(), n_ket, frame.ket_second, scr.ket);

    ensure_vec_size(scr.axis_x, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_y, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_z, tbl.ext_axis_size);

    const int root_batches = (total_roots + 3) / 4;
    const int n_ket_vec4 = n_ket / 4;
    const int n_ket_rem = n_ket % 4;
    const int n_groups = n_bra * (n_ket_vec4 + n_ket_rem);
    const int batches_per_bra = n_ket_vec4 * total_roots + n_ket_rem * root_batches;
    const int total_all_batches = n_bra * batches_per_bra;
    const int max_group_batches =
        (n_ket_vec4 > 0) ? std::max(total_roots, root_batches) : root_batches;

    const std::size_t bytes_per_batch =
        static_cast<std::size_t>(3 * n_kinds) * n1d * sizeof(Simd);
    const bool single_pass =
        (n_groups == 1) ||
        (static_cast<std::size_t>(total_all_batches) * bytes_per_batch <= kMaxPreSliceBytes);
    const int nb_cap = single_pass ? total_all_batches : max_group_batches;

    ensure_vec_size(dscr.slice_buf, static_cast<std::size_t>(3 * n_kinds * nb_cap) * n1d);
    auto slice_ptr = [&](int ax, int kind, int b) noexcept -> Simd* {
        return dscr.slice_buf.data() +
               static_cast<std::size_t>((ax * n_kinds + kind) * nb_cap + b) * n1d;
    };

    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);

    auto extract_d2_batch_slices = [&](int b_slot, const Simd two_a[4]) noexcept {
        const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
        for (int ax = 0; ax < 3; ++ax) {
            const Simd* __restrict__ ie = ext_ptrs[ax];
            Simd* __restrict__ bs = slice_ptr(ax, 0, b_slot);
            for (int idx = 0; idx < n1d; ++idx) {
                bs[idx] = ie[tbl.ext_of_base[idx]];
            }
            for (int ai = 0; ai < nact; ++ai) {
                const int c = act_centers[ai];
                const int step = tbl.ext_step[c];
                const Simd v_two_a = two_a[c];
                const Simd v_four_a2 = v_two_a * v_two_a;
                const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                Simd* __restrict__ d1 = slice_ptr(ax, kind_d1_base + ai, b_slot);
                Simd* __restrict__ d2 = slice_ptr(ax, kind_d2_same_base + ai, b_slot);
                for (int idx = 0; idx < n1d; ++idx) {
                    const int e = tbl.ext_of_base[idx];
                    const int p = pw[idx];
                    const Simd up1 = v_two_a * ie[e + step];
                    d1[idx] = (p > 0) ? (up1 - Simd(static_cast<double>(p)) * ie[e - step]) : up1;
                    Simd v2 = v_four_a2 * ie[e + 2 * step] -
                              (v_two_a * Simd(static_cast<double>(2 * p + 1))) * ie[e];
                    if (p >= 2) {
                        v2 += Simd(static_cast<double>(p * (p - 1))) * ie[e - 2 * step];
                    }
                    d2[idx] = v2;
                }
            }
            int ps = 0;
            for (int ai = 0; ai < nact; ++ai) {
                for (int aj = ai + 1; aj < nact; ++aj, ++ps) {
                    const int cX = act_centers[ai];
                    const int cY = act_centers[aj];
                    const int sX = tbl.ext_step[cX];
                    const int sY = tbl.ext_step[cY];
                    const Simd v_two_aX = two_a[cX];
                    const Simd v_two_aY = two_a[cY];
                    const Simd v_four_aXY = v_two_aX * v_two_aY;
                    const unsigned char* __restrict__ pwX = tbl.pow_of_base[cX];
                    const unsigned char* __restrict__ pwY = tbl.pow_of_base[cY];
                    Simd* __restrict__ d2p = slice_ptr(ax, kind_d2_pair_base + ps, b_slot);
                    for (int idx = 0; idx < n1d; ++idx) {
                        const int e = tbl.ext_of_base[idx];
                        const int pX = pwX[idx];
                        const int pY = pwY[idx];
                        Simd v = v_four_aXY * ie[e + sX + sY];
                        if (pY > 0) {
                            v -= (v_two_aX * Simd(static_cast<double>(pY))) * ie[e + sX - sY];
                        }
                        if (pX > 0) {
                            v -= (v_two_aY * Simd(static_cast<double>(pX))) * ie[e - sX + sY];
                        }
                        if (pX > 0 && pY > 0) {
                            v += Simd(static_cast<double>(pX * pY)) * ie[e - sX - sY];
                        }
                        d2p[idx] = v;
                    }
                }
            }
        }
    };

    auto contract_ab_row_d2 = [&](int ab, int nb_total, bool init_overwrite,
                                  double* const dst_ptrs[78]) noexcept {
        const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
        static constexpr int kOther1[3] = {1, 0, 0};
        static constexpr int kOther2[3] = {2, 2, 1};
        static constexpr int kCrossAxI[3] = {0, 0, 1};
        static constexpr int kCrossAxJ[3] = {1, 2, 2};
        static constexpr int kCrossAxO[3] = {2, 1, 0};

        for (int b0 = 0; b0 < nb_total; b0 += 2) {
            const int b_chunk = std::min(2, nb_total - b0);
            const bool ovw = init_overwrite && (b0 == 0);

            for (int mu = 0; mu < 3; ++mu) {
                const int nb_same = n_same[mu];
                if (nb_same == 0) continue;
                const int o1 = kOther1[mu], o2 = kOther2[mu];
                const Simd* p1_0 = slice_ptr(o1, 0, b0) + b_off[o1];
                const Simd* p2_0 = slice_ptr(o2, 0, b0) + b_off[o2];
                const Simd* p1_1 = (b_chunk == 2) ? (slice_ptr(o1, 0, b0 + 1) + b_off[o1]) : nullptr;
                const Simd* p2_1 = (b_chunk == 2) ? (slice_ptr(o2, 0, b0 + 1) + b_off[o2]) : nullptr;

                const Simd* d2_b0[16]{};
                const Simd* d2_b1[16]{};
                double* grp_dst[16]{};
                for (int m = 0; m < nb_same; ++m) {
                    const auto& sp = same_blocks[mu][m];
                    d2_b0[m] = slice_ptr(mu, sp.d2_kind, b0) + b_off[mu];
                    if (b_chunk == 2) d2_b1[m] = slice_ptr(mu, sp.d2_kind, b0 + 1) + b_off[mu];
                    grp_dst[m] = dst_ptrs[sp.blk];
                }

                if (ovw) {
                    if (b_chunk == 1) {
                        contract_1factor_group_row<true, 1>(
                            nb_same, d2_b0, d2_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[mu], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    } else {
                        contract_1factor_group_row<true, 2>(
                            nb_same, d2_b0, d2_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[mu], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    }
                } else {
                    if (b_chunk == 1) {
                        contract_1factor_group_row<false, 1>(
                            nb_same, d2_b0, d2_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[mu], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    } else {
                        contract_1factor_group_row<false, 2>(
                            nb_same, d2_b0, d2_b1, p1_0, p2_0, p1_1, p2_1,
                            tbl.cd_ax[mu], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
                    }
                }
            }

            for (int cg = 0; cg < 3; ++cg) {
                const int nb_cr = n_cross[cg];
                if (nb_cr == 0) continue;
                const int ax_i = kCrossAxI[cg];
                const int ax_j = kCrossAxJ[cg];
                const int ax_o = kCrossAxO[cg];

                const Simd* bo_0 = slice_ptr(ax_o, 0, b0) + b_off[ax_o];
                const Simd* bo_1 = (b_chunk == 2) ? (slice_ptr(ax_o, 0, b0 + 1) + b_off[ax_o]) : nullptr;

                const Simd* d1i_b0[24]{};
                const Simd* d1j_b0[24]{};
                const Simd* d1i_b1[24]{};
                const Simd* d1j_b1[24]{};
                double* grp_dst[24]{};
                for (int m = 0; m < nb_cr; ++m) {
                    const auto& sp = cross_blocks[cg][m];
                    d1i_b0[m] = slice_ptr(ax_i, sp.d1_kind_i, b0) + b_off[ax_i];
                    d1j_b0[m] = slice_ptr(ax_j, sp.d1_kind_j, b0) + b_off[ax_j];
                    if (b_chunk == 2) {
                        d1i_b1[m] = slice_ptr(ax_i, sp.d1_kind_i, b0 + 1) + b_off[ax_i];
                        d1j_b1[m] = slice_ptr(ax_j, sp.d1_kind_j, b0 + 1) + b_off[ax_j];
                    }
                    grp_dst[m] = dst_ptrs[sp.blk];
                }

                if (ovw) {
                    if (b_chunk == 1) {
                        contract_cross_group_row<true, 1>(
                            nb_cr, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1,
                            tbl.cd_ax[ax_i], tbl.cd_ax[ax_j], tbl.cd_ax[ax_o], nCD, grp_dst);
                    } else {
                        contract_cross_group_row<true, 2>(
                            nb_cr, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1,
                            tbl.cd_ax[ax_i], tbl.cd_ax[ax_j], tbl.cd_ax[ax_o], nCD, grp_dst);
                    }
                } else {
                    if (b_chunk == 1) {
                        contract_cross_group_row<false, 1>(
                            nb_cr, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1,
                            tbl.cd_ax[ax_i], tbl.cd_ax[ax_j], tbl.cd_ax[ax_o], nCD, grp_dst);
                    } else {
                        contract_cross_group_row<false, 2>(
                            nb_cr, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1,
                            tbl.cd_ax[ax_i], tbl.cd_ax[ax_j], tbl.cd_ax[ax_o], nCD, grp_dst);
                    }
                }
            }
        }
    };

    auto build_group_4ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m2x,
                                const Simd& v_bp_m2y,
                                const Simd& v_bp_m2z,
                                int ikp0,
                                int b_base) noexcept -> int {
        const auto& k0 = scr.ket[static_cast<std::size_t>(ikp0 + 0)];
        const auto& k1 = scr.ket[static_cast<std::size_t>(ikp0 + 1)];
        const auto& k2 = scr.ket[static_cast<std::size_t>(ikp0 + 2)];
        const auto& k3 = scr.ket[static_cast<std::size_t>(ikp0 + 3)];

        const Simd v_k_half_inv =
            make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
        const Simd v_k_m2x =
            make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
        const Simd v_k_m2y =
            make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
        const Simd v_k_m2z =
            make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

        alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
        alignas(32) double ex41h_lane[4], b10t_lane[4], bp01t_lane[4];
        alignas(32) double cx_lane[4], cy_lane[4], cz_lane[4];
        alignas(32) double cpx_lane[4], cpy_lane[4], cpz_lane[4];

        const DirectRysPreparedPair* kblock[4] = {&k0, &k1, &k2, &k3};
        for (int lane = 0; lane < 4; ++lane) {
            const auto& kp = *kblock[lane];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            fill_rys_config_roots(
                nroots, T, rho, base_pref,
                config, omega2,
                t2_lane[lane], prefW_lane[lane]);

            ex41h_lane[lane] = 0.5 * ex41;
            b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
            bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
            cx_lane[lane] = bp.zeta * pqx * ex41;
            cy_lane[lane] = bp.zeta * pqy * ex41;
            cz_lane[lane] = bp.zeta * pqz * ex41;
            cpx_lane[lane] = kp.zeta * pqx * ex41;
            cpy_lane[lane] = kp.zeta * pqy * ex41;
            cpz_lane[lane] = kp.zeta * pqz * ex41;
        }

        const Simd v_ex41h = load_simd(ex41h_lane);
        const Simd v_b10t = load_simd(b10t_lane);
        const Simd v_bp01t = load_simd(bp01t_lane);
        const Simd v_cx = load_simd(cx_lane);
        const Simd v_cy = load_simd(cy_lane);
        const Simd v_cz = load_simd(cz_lane);
        const Simd v_cpx = load_simd(cpx_lane);
        const Simd v_cpy = load_simd(cpy_lane);
        const Simd v_cpz = load_simd(cpz_lane);

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            make_simd4(2.0 * k0.ex1, 2.0 * k1.ex1, 2.0 * k2.ex1, 2.0 * k3.ex1),
            make_simd4(2.0 * k0.ex2, 2.0 * k1.ex2, 2.0 * k2.ex2, 2.0 * k3.ex2),
        };

        for (int b = 0; b < total_roots; ++b) {
            const Simd v_tr = make_simd4(
                t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
            const Simd v_seed = make_simd4(
                prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
            const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

            extract_d2_batch_slices(b_base + b, two_a);
        }
        return total_roots;
    };

    auto build_group_1ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m2x,
                                const Simd& v_bp_m2y,
                                const Simd& v_bp_m2z,
                                int ikp,
                                int b_base) noexcept -> int {
        const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
        const double pqx = bp.center[0] - kp.center[0];
        const double pqy = bp.center[1] - kp.center[1];
        const double pqz = bp.center[2] - kp.center[2];
        const double ex41 = 1.0 / (bp.zeta + kp.zeta);
        const double rho = bp.zeta * kp.zeta * ex41;
        const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
        const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

        alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
        alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
        const int nbatches = fill_rys_config_root_batches(
            nroots, T, rho, base_pref,
            config, omega2,
            all_t2, all_prefW);

        const Simd v_ex41h(0.5 * ex41);
        const Simd v_k_half_inv(kp.half_inv);
        const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
        const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
        const Simd v_k_m2x(kp.minus_second[0]);
        const Simd v_k_m2y(kp.minus_second[1]);
        const Simd v_k_m2z(kp.minus_second[2]);
        const Simd v_cx(bp.zeta * pqx * ex41);
        const Simd v_cy(bp.zeta * pqy * ex41);
        const Simd v_cz(bp.zeta * pqz * ex41);
        const Simd v_cpx(kp.zeta * pqx * ex41);
        const Simd v_cpy(kp.zeta * pqy * ex41);
        const Simd v_cpz(kp.zeta * pqz * ex41);

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            Simd(2.0 * kp.ex1),
            Simd(2.0 * kp.ex2),
        };

        for (int b = 0; b < nbatches; ++b) {
            const Simd v_tr = load_simd(all_t2 + 4 * b);
            const Simd v_seed = load_simd(all_prefW + 4 * b);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
            const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

            extract_d2_batch_slices(b_base + b, two_a);
        }
        return nbatches;
    };

    const bool bra_id = is_global_xl_axis_identity(la, config.axis_modes[0]) &&
                        is_global_xl_axis_identity(lb, config.axis_modes[1]);
    const bool ket_id = is_global_xl_axis_identity(lc, config.axis_modes[2]) &&
                        is_global_xl_axis_identity(ld, config.axis_modes[3]);

    if (single_pass) {
        int b_cur = 0;
        for (int ibp = 0; ibp < n_bra; ++ibp) {
            const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
            const Simd v_bp_half_inv(bp.half_inv);
            const Simd v_bp_m2x(bp.minus_second[0]);
            const Simd v_bp_m2y(bp.minus_second[1]);
            const Simd v_bp_m2z(bp.minus_second[2]);
            int ikp = 0;
            for (; ikp + 4 <= n_ket; ikp += 4) {
                b_cur += build_group_4ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
            for (; ikp < n_ket; ++ikp) {
                b_cur += build_group_1ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
        }

        double* dst_ptrs[78]{};
        if (ket_id && bra_id && config.prescale == 1.0) {
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] = block_out_ptrs[blk] + row_off;
                }
                contract_ab_row_d2(ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }
            return true;
        }

        const std::size_t total_cart = static_cast<std::size_t>(nblocks) * n_cart;
        if (ket_id || total_cart <= kL2CartTileDoubles) {
            ensure_vec_size(dscr.cart_acc, total_cart);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d2(ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }
            transform_full_cart_blocks_to_ptrs(
                l_arr, config.axis_modes, config.prescale,
                nblocks, n_cart, out_size,
                dscr.cart_acc.data(), block_out_ptrs, dscr.batch_out);
            return true;
        }

        // Large high-AM quartet (> 256 KiB): L2-tiled `ab` chunks + early Ket transform.
        const std::size_t out_CD =
            static_cast<std::size_t>(out_dims[2]) * static_cast<std::size_t>(out_dims[3]);
        const int ab_tile = std::clamp(
            static_cast<int>(kL2CartTileDoubles / (static_cast<std::size_t>(nblocks) * nCD)),
            8, nAB);
        ensure_vec_size(dscr.tile_cd, static_cast<std::size_t>(nblocks) * ab_tile * nCD);
        ensure_vec_size(dscr.tile_ket_out, static_cast<std::size_t>(nblocks) * ab_tile * out_CD);
        if (!bra_id) {
            ensure_vec_size(dscr.half_acc, static_cast<std::size_t>(nblocks) * nAB * out_CD);
        }
        const double ket_scale = bra_id ? config.prescale : 1.0;

        for (int ab0 = 0; ab0 < nAB; ab0 += ab_tile) {
            const int ab_len = std::min(ab_tile, nAB - ab0);
            const std::size_t tile_blk_in_stride = static_cast<std::size_t>(ab_len) * nCD;
            const std::size_t tile_blk_out_stride = static_cast<std::size_t>(ab_len) * out_CD;

            for (int t = 0; t < ab_len; ++t) {
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.tile_cd.data() +
                        static_cast<std::size_t>(blk) * tile_blk_in_stride +
                        static_cast<std::size_t>(t) * nCD;
                }
                contract_ab_row_d2(ab0 + t, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }

            apply_global_xl_pair_batch_to_modes(
                lc, ld, config.axis_modes[2], config.axis_modes[3],
                nblocks * ab_len, 1, ket_scale,
                dscr.tile_cd.data(), dscr.tile_ket_out.data());

            const std::size_t dst_off = static_cast<std::size_t>(ab0) * out_CD;
            if (bra_id) {
                for (int blk = 0; blk < nblocks; ++blk) {
                    std::memcpy(
                        block_out_ptrs[blk] + dst_off,
                        dscr.tile_ket_out.data() + static_cast<std::size_t>(blk) * tile_blk_out_stride,
                        tile_blk_out_stride * sizeof(double));
                }
            } else {
                for (int blk = 0; blk < nblocks; ++blk) {
                    std::memcpy(
                        dscr.half_acc.data() + static_cast<std::size_t>(blk) * nAB * out_CD + dst_off,
                        dscr.tile_ket_out.data() + static_cast<std::size_t>(blk) * tile_blk_out_stride,
                        tile_blk_out_stride * sizeof(double));
                }
            }
        }
        if (bra_id) return true;

        for (int blk = 0; blk < nblocks; ++blk) {
            apply_global_xl_pair_batch_to_modes(
                la, lb, config.axis_modes[0], config.axis_modes[1],
                1, static_cast<int>(out_CD), config.prescale,
                dscr.half_acc.data() + static_cast<std::size_t>(blk) * nAB * out_CD,
                block_out_ptrs[blk]);
        }
        return true;
    }

    // Multi-group fallback when all-group pre-slicing exceeds 512 KiB budget.
    ensure_vec_size(dscr.cart_acc, static_cast<std::size_t>(nblocks) * n_cart);
    bool first_group = true;
    double* dst_ptrs[78]{};

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        int ikp = 0;
        for (; ikp + 4 <= n_ket; ikp += 4) {
            const int nb = build_group_4ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d2(ab, nb, first_group, dst_ptrs);
            }
            first_group = false;
        }
        for (; ikp < n_ket; ++ikp) {
            const int nb = build_group_1ket(bp, v_bp_half_inv, v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0);
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] =
                        dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
                }
                contract_ab_row_d2(ab, nb, first_group, dst_ptrs);
            }
            first_group = false;
        }
    }

    transform_full_cart_blocks_to_ptrs(
        l_arr, config.axis_modes, config.prescale,
        nblocks, n_cart, out_size,
        dscr.cart_acc.data(), block_out_ptrs, dscr.batch_out);
    return true;
}

bool should_swap_deriv_pair(
    const md_eri::Shell& s0, int l_ext0,
    const md_eri::Shell& s1, int l_ext1) noexcept
{
    if (l_ext0 != l_ext1) return l_ext0 > l_ext1;
    if (s0.l != s1.l) return s0.l > s1.l;
    if (s0.center == s1.center) return false;
    auto max_exp = [](const md_eri::Shell& s) noexcept {
        double mx = 0.0;
        for (const auto& p : s.primitives) {
            if (p.exponent > mx) mx = p.exponent;
        }
        return mx;
    };
    return max_exp(s0) > max_exp(s1);
}

}  // namespace

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 1 : 0);
    }
    const bool swap_ab = should_swap_deriv_pair(*shells[0], l_ext[0], *shells[1], l_ext[1]);
    const bool swap_cd = should_swap_deriv_pair(*shells[2], l_ext[2], *shells[3], l_ext[3]);
    std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    const std::size_t nb_p = bra_pairs.size();
    const std::size_t nk_p = ket_pairs.size();
    if (nb_p * nk_p > k4_limit) return false;

    const bool already_perm = swap_ab || swap_cd;
    const bool swap_bk =
        (nb_p > 0 && nk_p > 0) &&
        (already_perm
             ? ((nb_p / 4 > nk_p / 4) ||
                (nb_p == nk_p &&
                 ncart(ord_shells[0]->l) * ncart(ord_shells[1]->l) >
                     ncart(ord_shells[2]->l) * ncart(ord_shells[3]->l)))
             : ((nk_p < 4 && nb_p >= 4) || (nb_p / 4 >= nk_p / 4 + 2)));
    if (swap_bk) {
        std::swap(pos[0], pos[2]);
        std::swap(pos[1], pos[3]);
        std::swap(ord_shells[0], ord_shells[2]);
        std::swap(ord_shells[1], ord_shells[3]);
        std::swap(bra_pairs, ket_pairs);
    }

    if (!already_perm && !swap_bk) {
        return compute_rys_quartet_deriv1_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    auto& ord_buf = rys_deriv_scratch().ord_buf;
    ensure_vec_size(ord_buf, 12 * out_size);
    std::array<double*, 12> ord_out{};
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            if (out[static_cast<std::size_t>(3 * p + ax)] != nullptr) {
                ord_out[static_cast<std::size_t>(3 * k + ax)] =
                    ord_buf.data() + static_cast<std::size_t>(3 * k + ax) * out_size;
            }
        }
    }
    if (!compute_rys_quartet_deriv1_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * p + ax)];
            const double* src = ord_out[static_cast<std::size_t>(3 * k + ax)];
            if (dst != nullptr && src != nullptr) {
                reorder_from_pos_dims(pos, out_dims, ord_dims, src, dst);
            }
        }
    }
    return true;
}

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 2 : 0);
    }
    const bool swap_ab = should_swap_deriv_pair(*shells[0], l_ext[0], *shells[1], l_ext[1]);
    const bool swap_cd = should_swap_deriv_pair(*shells[2], l_ext[2], *shells[3], l_ext[3]);
    std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    const std::size_t nb_p = bra_pairs.size();
    const std::size_t nk_p = ket_pairs.size();
    if (nb_p * nk_p > k4_limit) return false;

    const bool already_perm = swap_ab || swap_cd;
    const bool swap_bk =
        (nb_p > 0 && nk_p > 0) &&
        (already_perm
             ? ((nb_p / 4 > nk_p / 4) ||
                (nb_p == nk_p &&
                 ncart(ord_shells[0]->l) * ncart(ord_shells[1]->l) >
                     ncart(ord_shells[2]->l) * ncart(ord_shells[3]->l)))
             : ((nk_p < 4 && nb_p >= 4) || (nb_p / 4 >= nk_p / 4 + 2)));
    if (swap_bk) {
        std::swap(pos[0], pos[2]);
        std::swap(pos[1], pos[3]);
        std::swap(ord_shells[0], ord_shells[2]);
        std::swap(ord_shells[1], ord_shells[3]);
        std::swap(bra_pairs, ket_pairs);
    }

    if (!already_perm && !swap_bk) {
        return compute_rys_quartet_deriv2_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    int slot_of_in[4]{};
    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        slot_of_in[p] = k;
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    struct MapPair {
        const double* src;
        double* dst;
    };
    MapPair maps[78]{};
    int nmaps = 0;
    auto& ord_buf = rys_deriv_scratch().ord_buf;
    ensure_vec_size(ord_buf, 78 * out_size);
    std::array<double*, 144> ord_out{};

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (dst == nullptr) continue;
                    int po = 3 * slot_of_in[X] + i;
                    int qo = 3 * slot_of_in[Y] + j;
                    if (po > qo) std::swap(po, qo);
                    double* buf = ord_buf.data() + static_cast<std::size_t>(nmaps) * out_size;
                    ord_out[static_cast<std::size_t>(po * 12 + qo)] = buf;
                    maps[nmaps++] = {buf, dst};
                }
            }
        }
    }
    if (!compute_rys_quartet_deriv2_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int m = 0; m < nmaps; ++m) {
        reorder_from_pos_dims(pos, out_dims, ord_dims, maps[m].src, maps[m].dst);
    }
    return true;
}

}  // namespace libaoint::engine
