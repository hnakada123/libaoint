// SPDX-License-Identifier: Apache-2.0
//
// 1-pass SIMD Direct Rys 1st and 2nd nuclear-coordinate derivative evaluators.

#include "rys_direct.hpp"
#include "rys_direct_internal.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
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
using detail::hadd4_vec4_add;
using detail::prepare_direct_frame_global;
using detail::prepare_direct_pairs_in_frame;
using detail::rys_fmadd_exact;
using detail::rys_fnmadd_exact;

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
    std::vector<RysPairWork> unit_bra_heap;
    std::vector<RysPairWork> unit_ket_heap;
    std::vector<int> n_ket_of_bra;
    std::vector<double> ket_suffix_max;
};

RysDerivScratch& rys_deriv_scratch()
{
    return engine_scratch_slot<ScratchSlot::RysDeriv, RysDerivScratch>();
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
        static_cast<std::size_t>(ld_e + 1) * (lc_e + 1) * (lb_e + 1) * (la_e + 1);
    tbl.ext_step[0] = 1;
    tbl.ext_step[1] = la_e + 1;
    tbl.ext_step[2] = (lb_e + 1) * (la_e + 1);
    tbl.ext_step[3] = (lc_e + 1) * (lb_e + 1) * (la_e + 1);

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

LIBAOINT_ALWAYS_INLINE void dispatch_contract_1factor_group_row(
    bool ovw, int b_chunk, int nb_group,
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
    if (ovw) {
        if (b_chunk == 1) {
            contract_1factor_group_row<true, 1>(
                nb_group, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1, kd, k1, k2, nCD, grp_dst);
        } else {
            contract_1factor_group_row<true, 2>(
                nb_group, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1, kd, k1, k2, nCD, grp_dst);
        }
    } else {
        if (b_chunk == 1) {
            contract_1factor_group_row<false, 1>(
                nb_group, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1, kd, k1, k2, nCD, grp_dst);
        } else {
            contract_1factor_group_row<false, 2>(
                nb_group, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1, kd, k1, k2, nCD, grp_dst);
        }
    }
}

LIBAOINT_ALWAYS_INLINE void dispatch_contract_cross_group_row(
    bool ovw, int b_chunk, int nb_group,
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
    if (ovw) {
        if (b_chunk == 1) {
            contract_cross_group_row<true, 1>(
                nb_group, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1, ki, kj, ko, nCD, grp_dst);
        } else {
            contract_cross_group_row<true, 2>(
                nb_group, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1, ki, kj, ko, nCD, grp_dst);
        }
    } else {
        if (b_chunk == 1) {
            contract_cross_group_row<false, 1>(
                nb_group, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1, ki, kj, ko, nCD, grp_dst);
        } else {
            contract_cross_group_row<false, 2>(
                nb_group, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1, ki, kj, ko, nCD, grp_dst);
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
    if (nblocks > 1 && out_size <= 1024u) {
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

enum class RysPlanStatus {
    empty_done,
    unsupported,
    active,
};

struct RysDeriv1Plan {
    static constexpr int kDerivOrder = 1;
    static constexpr int kMaxBlocks = 12;

    struct AxisBlock {
        int kind;  // 1 + ai
        int blk;
    };

    std::array<int, 4> l_arr{};
    std::array<int, 4> l_ext{};
    int act_centers[4]{};
    int nact = 0;
    int n_kinds = 0;
    AxisBlock ax_blocks[3][4]{};
    int n_ax_blocks[3]{};
    double* block_out_ptrs[kMaxBlocks]{};
    int nblocks = 0;

    RysPlanStatus init(
        const std::array<const md_eri::Shell*, 4>& shells,
        unsigned eval_mask,
        const std::array<double*, 12>& out) noexcept
    {
        if (eval_mask == 0) return RysPlanStatus::empty_done;
        l_arr = {shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        l_ext = l_arr;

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
        if (nblocks == 0) return RysPlanStatus::empty_done;

        const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
        const int lsum = l_arr[0] + l_arr[1] + l_arr[2] + l_arr[3];
        if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return RysPlanStatus::unsupported;

        n_kinds = 1 + nact;  // 0: B, 1..nact: D1[ai]
        return RysPlanStatus::active;
    }

    template <class SlicePtrFn>
    void extract_batch_slices(
        const RysDerivBaseTables& tbl,
        const Simd* const ext_ptrs[3],
        SlicePtrFn&& slice_ptr,
        int b_slot,
        const Simd two_a[4]) const noexcept
    {
        const int n1d = tbl.n1d;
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
    }

    template <class SlicePtrFn>
    void extract_batch_slices_vec8(
        const RysDerivBaseTables& tbl,
        const Vec8d* const ext_ptrs[3],
        SlicePtrFn&& slice_ptr,
        int b_slot0,
        const Vec8d two_a[4]) const noexcept
    {
        const int n1d = tbl.n1d;
        for (int ax = 0; ax < 3; ++ax) {
            const Vec8d* __restrict__ ie = ext_ptrs[ax];
            Simd* __restrict__ bs0 = slice_ptr(ax, 0, b_slot0);
            Simd* __restrict__ bs1 = slice_ptr(ax, 0, b_slot0 + 1);
            for (int idx = 0; idx < n1d; ++idx) {
                const Vec8d v = ie[tbl.ext_of_base[idx]];
                bs0[idx] = v.lo();
                bs1[idx] = v.hi();
            }
            for (int ai = 0; ai < nact; ++ai) {
                const int c = act_centers[ai];
                const int step = tbl.ext_step[c];
                const Vec8d v_two_a = two_a[c];
                const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                Simd* __restrict__ d1_0 = slice_ptr(ax, 1 + ai, b_slot0);
                Simd* __restrict__ d1_1 = slice_ptr(ax, 1 + ai, b_slot0 + 1);
                for (int idx = 0; idx < n1d; ++idx) {
                    const int e = tbl.ext_of_base[idx];
                    const int p = pw[idx];
                    const Vec8d up = v_two_a * ie[e + step];
                    const Vec8d v =
                        (p > 0) ? (up - Vec8d(static_cast<double>(p)) * ie[e - step]) : up;
                    d1_0[idx] = v.lo();
                    d1_1[idx] = v.hi();
                }
            }
        }
    }

    template <class SlicePtrFn>
    void contract_ab_row(
        const RysDerivBaseTables& tbl,
        SlicePtrFn&& slice_ptr,
        int ab,
        int nb_total,
        bool init_overwrite,
        double* const dst_ptrs[kMaxBlocks]) const noexcept
    {
        const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
        static constexpr int kOther1[3] = {1, 0, 0};
        static constexpr int kOther2[3] = {2, 2, 1};
        const int nCD = tbl.nCD;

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

                dispatch_contract_1factor_group_row(
                    ovw, b_chunk, nb_ax, d_b0, d_b1, p1_0, p2_0, p1_1, p2_1,
                    tbl.cd_ax[ax], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
            }
        }
    }
};

struct RysDeriv2Plan {
    static constexpr int kDerivOrder = 2;
    static constexpr int kMaxBlocks = 78;

    struct SameAxisBlock {
        int d2_kind;
        int blk;
    };
    struct CrossAxisBlock {
        int d1_kind_i;
        int d1_kind_j;
        int blk;
    };

    std::array<int, 4> l_arr{};
    std::array<int, 4> l_ext{};
    int act_centers[4]{};
    int nact = 0;
    int kind_d1_base = 1;
    int kind_d2_same_base = 1;
    int kind_d2_pair_base = 1;
    int n_kinds = 0;
    SameAxisBlock same_blocks[3][16]{};
    int n_same[3]{};
    CrossAxisBlock cross_blocks[3][24]{};
    int n_cross[3]{};
    double* block_out_ptrs[kMaxBlocks]{};
    int nblocks = 0;

    RysPlanStatus init(
        const std::array<const md_eri::Shell*, 4>& shells,
        unsigned eval_mask,
        const std::array<double*, 144>& out) noexcept
    {
        if (eval_mask == 0) return RysPlanStatus::empty_done;
        l_arr = {shells[0]->l, shells[1]->l, shells[2]->l, shells[3]->l};
        l_ext = l_arr;
        int ai_of_center[4] = {-1, -1, -1, -1};
        for (int c = 0; c < 4; ++c) {
            if ((eval_mask & (1u << c)) != 0) {
                ai_of_center[c] = nact;
                act_centers[nact++] = c;
                l_ext[static_cast<std::size_t>(c)] += 2;
            }
        }
        const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
        const int lsum = l_arr[0] + l_arr[1] + l_arr[2] + l_arr[3];
        if (max_ext > rys::L_MAX || lsum + 2 > rys::LSUM_MAX) return RysPlanStatus::unsupported;

        int pair_slot_table[4][4]{};
        int npair = 0;
        for (int a = 0; a < nact; ++a) {
            for (int b = a + 1; b < nact; ++b) {
                pair_slot_table[a][b] = npair++;
            }
        }

        kind_d1_base = 1;
        kind_d2_same_base = 1 + nact;
        kind_d2_pair_base = 1 + 2 * nact;
        n_kinds = 1 + 2 * nact + npair;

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
        return (nblocks == 0) ? RysPlanStatus::empty_done : RysPlanStatus::active;
    }

    template <class SlicePtrFn>
    void extract_batch_slices(
        const RysDerivBaseTables& tbl,
        const Simd* const ext_ptrs[3],
        SlicePtrFn&& slice_ptr,
        int b_slot,
        const Simd two_a[4]) const noexcept
    {
        const int n1d = tbl.n1d;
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
    }

    template <class SlicePtrFn>
    void extract_batch_slices_vec8(
        const RysDerivBaseTables& tbl,
        const Vec8d* const ext_ptrs[3],
        SlicePtrFn&& slice_ptr,
        int b_slot0,
        const Vec8d two_a[4]) const noexcept
    {
        const int n1d = tbl.n1d;
        for (int ax = 0; ax < 3; ++ax) {
            const Vec8d* __restrict__ ie = ext_ptrs[ax];
            Simd* __restrict__ bs0 = slice_ptr(ax, 0, b_slot0);
            Simd* __restrict__ bs1 = slice_ptr(ax, 0, b_slot0 + 1);
            for (int idx = 0; idx < n1d; ++idx) {
                const Vec8d v = ie[tbl.ext_of_base[idx]];
                bs0[idx] = v.lo();
                bs1[idx] = v.hi();
            }
            for (int ai = 0; ai < nact; ++ai) {
                const int c = act_centers[ai];
                const int step = tbl.ext_step[c];
                const Vec8d v_two_a = two_a[c];
                const Vec8d v_four_a2 = v_two_a * v_two_a;
                const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                Simd* __restrict__ d1_0 = slice_ptr(ax, kind_d1_base + ai, b_slot0);
                Simd* __restrict__ d1_1 = slice_ptr(ax, kind_d1_base + ai, b_slot0 + 1);
                Simd* __restrict__ d2_0 = slice_ptr(ax, kind_d2_same_base + ai, b_slot0);
                Simd* __restrict__ d2_1 = slice_ptr(ax, kind_d2_same_base + ai, b_slot0 + 1);
                for (int idx = 0; idx < n1d; ++idx) {
                    const int e = tbl.ext_of_base[idx];
                    const int p = pw[idx];
                    const Vec8d up1 = v_two_a * ie[e + step];
                    const Vec8d v1 =
                        (p > 0) ? (up1 - Vec8d(static_cast<double>(p)) * ie[e - step]) : up1;
                    d1_0[idx] = v1.lo();
                    d1_1[idx] = v1.hi();
                    Vec8d v2 = v_four_a2 * ie[e + 2 * step] -
                               (v_two_a * Vec8d(static_cast<double>(2 * p + 1))) * ie[e];
                    if (p >= 2) {
                        v2 += Vec8d(static_cast<double>(p * (p - 1))) * ie[e - 2 * step];
                    }
                    d2_0[idx] = v2.lo();
                    d2_1[idx] = v2.hi();
                }
            }
            int ps = 0;
            for (int ai = 0; ai < nact; ++ai) {
                for (int aj = ai + 1; aj < nact; ++aj, ++ps) {
                    const int cX = act_centers[ai];
                    const int cY = act_centers[aj];
                    const int sX = tbl.ext_step[cX];
                    const int sY = tbl.ext_step[cY];
                    const Vec8d v_two_aX = two_a[cX];
                    const Vec8d v_two_aY = two_a[cY];
                    const Vec8d v_four_aXY = v_two_aX * v_two_aY;
                    const unsigned char* __restrict__ pwX = tbl.pow_of_base[cX];
                    const unsigned char* __restrict__ pwY = tbl.pow_of_base[cY];
                    Simd* __restrict__ d2p_0 = slice_ptr(ax, kind_d2_pair_base + ps, b_slot0);
                    Simd* __restrict__ d2p_1 = slice_ptr(ax, kind_d2_pair_base + ps, b_slot0 + 1);
                    for (int idx = 0; idx < n1d; ++idx) {
                        const int e = tbl.ext_of_base[idx];
                        const int pX = pwX[idx];
                        const int pY = pwY[idx];
                        Vec8d v = v_four_aXY * ie[e + sX + sY];
                        if (pY > 0) {
                            v -= (v_two_aX * Vec8d(static_cast<double>(pY))) * ie[e + sX - sY];
                        }
                        if (pX > 0) {
                            v -= (v_two_aY * Vec8d(static_cast<double>(pX))) * ie[e - sX + sY];
                        }
                        if (pX > 0 && pY > 0) {
                            v += Vec8d(static_cast<double>(pX * pY)) * ie[e - sX - sY];
                        }
                        d2p_0[idx] = v.lo();
                        d2p_1[idx] = v.hi();
                    }
                }
            }
        }
    }

    template <class SlicePtrFn>
    void contract_ab_row(
        const RysDerivBaseTables& tbl,
        SlicePtrFn&& slice_ptr,
        int ab,
        int nb_total,
        bool init_overwrite,
        double* const dst_ptrs[kMaxBlocks]) const noexcept
    {
        const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
        static constexpr int kOther1[3] = {1, 0, 0};
        static constexpr int kOther2[3] = {2, 2, 1};
        static constexpr int kCrossAxI[3] = {0, 0, 1};
        static constexpr int kCrossAxJ[3] = {1, 2, 2};
        static constexpr int kCrossAxO[3] = {2, 1, 0};
        const int nCD = tbl.nCD;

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

                dispatch_contract_1factor_group_row(
                    ovw, b_chunk, nb_same, d2_b0, d2_b1, p1_0, p2_0, p1_1, p2_1,
                    tbl.cd_ax[mu], tbl.cd_ax[o1], tbl.cd_ax[o2], nCD, grp_dst);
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

                dispatch_contract_cross_group_row(
                    ovw, b_chunk, nb_cr, d1i_b0, d1j_b0, d1i_b1, d1j_b1, bo_0, bo_1,
                    tbl.cd_ax[ax_i], tbl.cd_ax[ax_j], tbl.cd_ax[ax_o], nCD, grp_dst);
            }
        }
    }
};

// Shared 1-pass / L2-tiled / multi-group SIMD Direct Rys derivative driver
// parameterized by `Plan` (`RysDeriv1Plan` or `RysDeriv2Plan`).
template <class Plan>
bool execute_rys_quartet_deriv_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const Plan& plan)
{
    const auto& l_arr = plan.l_arr;
    const auto& l_ext = plan.l_ext;
    const int la = l_arr[0], lb = l_arr[1], lc = l_arr[2], ld = l_arr[3];
    const int lsum = la + lb + lc + ld;
    const int nblocks = plan.nblocks;
    const int n_kinds = plan.n_kinds;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const int nroots = (lsum + Plan::kDerivOrder) / 2 + 1;
    const bool invalid_unit_pair =
        (is_unit_shell(*shells[0]) && is_unit_shell(*shells[1])) ||
        (is_unit_shell(*shells[2]) && is_unit_shell(*shells[3]));
    const int total_roots = rys_config_total_roots(config, nroots, invalid_unit_pair);
    if (total_roots < 0) return false;
    if (bra_pairs.empty() || ket_pairs.empty() || total_roots == 0) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(plan.block_out_ptrs[b], plan.block_out_ptrs[b] + out_size, 0.0);
        }
        return true;
    }

    auto& dscr = rys_deriv_scratch();
    auto& tbl = dscr.tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const bool u0 = is_unit_shell(*shells[0]);
    const bool u1 = is_unit_shell(*shells[1]);
    const bool u2 = is_unit_shell(*shells[2]);
    const bool u3 = is_unit_shell(*shells[3]);
    const DirectRysFrame frame = prepare_direct_frame_global(
        (u0 ? shells[1] : shells[0])->center.data(),
        (u1 ? shells[0] : shells[1])->center.data(),
        (u2 ? shells[3] : shells[2])->center.data(),
        (u3 ? shells[2] : shells[3])->center.data());
    auto& scr = direct_rys_scratch();
    const int n_bra = static_cast<int>(bra_pairs.size());
    const int n_ket = static_cast<int>(ket_pairs.size());
    prepare_direct_pairs_in_frame(frame, bra_pairs.data(), n_bra, frame.AB, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs.data(), n_ket, frame.CD, scr.ket);

    ensure_vec_size(scr.axis_x, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_y, tbl.ext_axis_size);
    ensure_vec_size(scr.axis_z, tbl.ext_axis_size);

    const int root_batches = (total_roots + 3) / 4;
    ensure_vec_size(dscr.n_ket_of_bra, static_cast<std::size_t>(n_bra));
    int n_groups = 0;
    int total_all_batches = 0;
    bool any_ket_vec8 = false;
    bool any_ket_vec4 = false;

    if (config.precision > 0.0 && (n_bra > 1 || n_ket > 1)) {
        const double tol = config.precision * (1.0 - 1.0e-12);
        const bool b0_act = (la_e > la);
        const bool b1_act = (lb_e > lb);
        const bool k0_act = (lc_e > lc);
        const bool k1_act = (ld_e > ld);
        const double b_floor = static_cast<double>(std::max(1, std::max(la, lb)));
        const double k_floor = static_cast<double>(std::max(1, std::max(lc, ld)));
        const double ab_len = std::sqrt(frame.AB[0] * frame.AB[0] + frame.AB[1] * frame.AB[1] +
                                        frame.AB[2] * frame.AB[2]);
        const double cd_len = std::sqrt(frame.CD[0] * frame.CD[0] + frame.CD[1] * frame.CD[1] +
                                        frame.CD[2] * frame.CD[2]);
        const int lb_ext_sum = la_e + lb_e;
        const int lk_ext_sum = lc_e + ld_e;

        auto pair_dmag = [](const DirectRysPreparedPair& p,
                            bool a0, bool a1, double flr,
                            int l_ext_sum, double d_len) noexcept {
            const double inv_z = 2.0 * p.half_inv;
            double mag = 5.914967172795613 * std::abs(p.pref) * std::sqrt(std::sqrt(inv_z));
            if (l_ext_sum > 0) {
                const double step = std::max(1.0, d_len) * std::max(1.0, 6.0 * inv_z);
                for (int k = 0; k < l_ext_sum; ++k) mag *= step;
            }
            if (!a0 && !a1) return mag;
            double f = flr;
            if (a0) f = std::max(f, 2.0 * p.ex1);
            if (a1) f = std::max(f, 2.0 * p.ex2);
            return mag * ((Plan::kDerivOrder == 1) ? f : (f * f));
        };

        ensure_vec_size(dscr.ket_suffix_max, static_cast<std::size_t>(n_ket));
        double cur_max = 0.0;
        for (int ik = n_ket - 1; ik >= 0; --ik) {
            cur_max = std::max(cur_max, pair_dmag(scr.ket[static_cast<std::size_t>(ik)],
                                                  k0_act, k1_act, k_floor, lk_ext_sum, cd_len));
            dscr.ket_suffix_max[static_cast<std::size_t>(ik)] = cur_max;
        }
        for (int ib = 0; ib < n_bra; ++ib) {
            const double bm = pair_dmag(
                scr.bra[static_cast<std::size_t>(ib)], b0_act, b1_act, b_floor, lb_ext_sum, ab_len);
            int nk_cur = 0;
            if (bm * dscr.ket_suffix_max[0] >= tol) {
                nk_cur = n_ket;
                while (nk_cur > 0 &&
                       !(bm * dscr.ket_suffix_max[static_cast<std::size_t>(nk_cur - 1)] >= tol)) {
                    --nk_cur;
                }
            }
            dscr.n_ket_of_bra[static_cast<std::size_t>(ib)] = nk_cur;
            const int kv8 = nk_cur / 8;
            const int kv4_rem = (nk_cur % 8) / 4;
            const int krem = nk_cur % 4;
            if (kv8 > 0) any_ket_vec8 = true;
            if (nk_cur >= 4) any_ket_vec4 = true;
            n_groups += kv8 + kv4_rem + krem;
            total_all_batches += (2 * kv8 + kv4_rem) * total_roots + krem * root_batches;
        }
        if (total_all_batches == 0) {
            for (int b = 0; b < nblocks; ++b) {
                std::fill(plan.block_out_ptrs[b], plan.block_out_ptrs[b] + out_size, 0.0);
            }
            return true;
        }
    } else {
        const int kv8 = n_ket / 8;
        const int kv4_rem = (n_ket % 8) / 4;
        const int krem = n_ket % 4;
        any_ket_vec8 = (kv8 > 0);
        any_ket_vec4 = (n_ket >= 4);
        n_groups = n_bra * (kv8 + kv4_rem + krem);
        total_all_batches = n_bra * ((2 * kv8 + kv4_rem) * total_roots + krem * root_batches);
        for (int ib = 0; ib < n_bra; ++ib) {
            dscr.n_ket_of_bra[static_cast<std::size_t>(ib)] = n_ket;
        }
    }
    if (any_ket_vec8) {
        ensure_vec_size(scr.axis_x8, tbl.ext_axis_size);
        ensure_vec_size(scr.axis_y8, tbl.ext_axis_size);
        ensure_vec_size(scr.axis_z8, tbl.ext_axis_size);
    }
    const int max_group_batches =
        any_ket_vec8 ? std::max(2 * total_roots, root_batches)
                     : (any_ket_vec4 ? std::max(total_roots, root_batches) : root_batches);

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

    const Simd one(1.0);
    const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
    const Vec8d* ext_ptrs8[3] = {scr.axis_x8.data(), scr.axis_y8.data(), scr.axis_z8.data()};

    auto build_and_extract_batches = [&](
        int nbatches, int b_base,
        const Simd& v_bp_half_inv,
        const Simd& v_bp_m1x, const Simd& v_bp_m1y, const Simd& v_bp_m1z,
        const Simd& v_bp_m2x, const Simd& v_bp_m2y, const Simd& v_bp_m2z,
        const Simd& v_ex41h, const Simd& v_k_half_inv,
        const Simd& v_b10t, const Simd& v_bp01t,
        const Simd& v_k_m1x, const Simd& v_k_m1y, const Simd& v_k_m1z,
        const Simd& v_k_m2x, const Simd& v_k_m2y, const Simd& v_k_m2z,
        const Simd& v_cx, const Simd& v_cy, const Simd& v_cz,
        const Simd& v_cpx, const Simd& v_cpy, const Simd& v_cpz,
        const Simd two_a[4],
        auto&& load_batch_tr_seed) noexcept {
        for (int b = 0; b < nbatches; ++b) {
            Simd v_tr, v_seed;
            load_batch_tr_seed(b, v_tr, v_seed);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = rys_fnmadd_exact(v_b10t, v_tr, v_k_half_inv);
            const Simd v_bp01 = rys_fnmadd_exact(v_bp01t, v_tr, v_bp_half_inv);

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                rys_fmadd_exact(v_cx, v_tr, v_k_m1x),
                rys_fmadd_exact(v_cx, v_tr, v_k_m2x),
                rys_fnmadd_exact(v_cpx, v_tr, v_bp_m1x),
                rys_fnmadd_exact(v_cpx, v_tr, v_bp_m2x),
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one,
                rys_fmadd_exact(v_cy, v_tr, v_k_m1y),
                rys_fmadd_exact(v_cy, v_tr, v_k_m2y),
                rys_fnmadd_exact(v_cpy, v_tr, v_bp_m1y),
                rys_fnmadd_exact(v_cpy, v_tr, v_bp_m2y),
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                rys_fmadd_exact(v_cz, v_tr, v_k_m1z),
                rys_fmadd_exact(v_cz, v_tr, v_k_m2z),
                rys_fnmadd_exact(v_cpz, v_tr, v_bp_m1z),
                rys_fnmadd_exact(v_cpz, v_tr, v_bp_m2z),
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

            plan.extract_batch_slices(tbl, ext_ptrs, slice_ptr, b_base + b, two_a);
        }
    };

    auto build_group_8ket = [&](const DirectRysPreparedPair& bp,
                                int ikp0,
                                int b_base) noexcept -> int {
        alignas(64) double t2_lane[8][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[8][2 * rys::N_RYS_MAX];
        alignas(64) double ex41h_lane[8], k_hinv_lane[8], b10t_lane[8], bp01t_lane[8];
        alignas(64) double km1x_lane[8], km1y_lane[8], km1z_lane[8];
        alignas(64) double km2x_lane[8], km2y_lane[8], km2z_lane[8];
        alignas(64) double cx_lane[8], cy_lane[8], cz_lane[8];
        alignas(64) double cpx_lane[8], cpy_lane[8], cpz_lane[8];
        alignas(64) double k_two_ex1[8], k_two_ex2[8];

        for (int lane = 0; lane < 8; ++lane) {
            const auto& kp = scr.ket[static_cast<std::size_t>(ikp0 + lane)];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            fill_rys_config_roots(
                nroots, T, rho, base_pref,
                config,
                t2_lane[lane], prefW_lane[lane]);

            ex41h_lane[lane] = 0.5 * ex41;
            k_hinv_lane[lane] = kp.half_inv;
            b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
            bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
            km1x_lane[lane] = kp.minus_first[0];
            km1y_lane[lane] = kp.minus_first[1];
            km1z_lane[lane] = kp.minus_first[2];
            km2x_lane[lane] = kp.minus_second[0];
            km2y_lane[lane] = kp.minus_second[1];
            km2z_lane[lane] = kp.minus_second[2];
            cx_lane[lane] = bp.zeta * pqx * ex41;
            cy_lane[lane] = bp.zeta * pqy * ex41;
            cz_lane[lane] = bp.zeta * pqz * ex41;
            cpx_lane[lane] = kp.zeta * pqx * ex41;
            cpy_lane[lane] = kp.zeta * pqy * ex41;
            cpz_lane[lane] = kp.zeta * pqz * ex41;
            k_two_ex1[lane] = 2.0 * kp.ex1;
            k_two_ex2[lane] = 2.0 * kp.ex2;
        }

        const Vec8d one8(1.0);
        const Vec8d v_bp_half_inv8(bp.half_inv);
        const Vec8d v_bp_m1x8(bp.minus_first[0]);
        const Vec8d v_bp_m1y8(bp.minus_first[1]);
        const Vec8d v_bp_m1z8(bp.minus_first[2]);
        const Vec8d v_bp_m2x8(bp.minus_second[0]);
        const Vec8d v_bp_m2y8(bp.minus_second[1]);
        const Vec8d v_bp_m2z8(bp.minus_second[2]);
        const Vec8d v_ex41h = Vec8d::load(ex41h_lane);
        const Vec8d v_k_half_inv = Vec8d::load(k_hinv_lane);
        const Vec8d v_b10t = Vec8d::load(b10t_lane);
        const Vec8d v_bp01t = Vec8d::load(bp01t_lane);
        const Vec8d v_k_m1x = Vec8d::load(km1x_lane);
        const Vec8d v_k_m1y = Vec8d::load(km1y_lane);
        const Vec8d v_k_m1z = Vec8d::load(km1z_lane);
        const Vec8d v_k_m2x = Vec8d::load(km2x_lane);
        const Vec8d v_k_m2y = Vec8d::load(km2y_lane);
        const Vec8d v_k_m2z = Vec8d::load(km2z_lane);
        const Vec8d v_cx = Vec8d::load(cx_lane);
        const Vec8d v_cy = Vec8d::load(cy_lane);
        const Vec8d v_cz = Vec8d::load(cz_lane);
        const Vec8d v_cpx = Vec8d::load(cpx_lane);
        const Vec8d v_cpy = Vec8d::load(cpy_lane);
        const Vec8d v_cpz = Vec8d::load(cpz_lane);
        const Vec8d two_a8[4] = {
            Vec8d(2.0 * bp.ex1),
            Vec8d(2.0 * bp.ex2),
            Vec8d::load(k_two_ex1),
            Vec8d::load(k_two_ex2),
        };

        for (int b = 0; b < total_roots; ++b) {
            const Vec8d v_tr = Vec8d::make(
                t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b],
                t2_lane[4][b], t2_lane[5][b], t2_lane[6][b], t2_lane[7][b]);
            const Vec8d v_seed = Vec8d::make(
                prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b],
                prefW_lane[4][b], prefW_lane[5][b], prefW_lane[6][b], prefW_lane[7][b]);
            const Vec8d v_b00 = v_ex41h * v_tr;
            const Vec8d v_b10 = rys_fnmadd_exact(v_b10t, v_tr, v_k_half_inv);
            const Vec8d v_bp01 = rys_fnmadd_exact(v_bp01t, v_tr, v_bp_half_inv8);

            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one8,
                rys_fmadd_exact(v_cx, v_tr, v_k_m1x),
                rys_fmadd_exact(v_cx, v_tr, v_k_m2x),
                rys_fnmadd_exact(v_cpx, v_tr, v_bp_m1x8),
                rys_fnmadd_exact(v_cpx, v_tr, v_bp_m2x8),
                v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x8.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, one8,
                rys_fmadd_exact(v_cy, v_tr, v_k_m1y),
                rys_fmadd_exact(v_cy, v_tr, v_k_m2y),
                rys_fnmadd_exact(v_cpy, v_tr, v_bp_m1y8),
                rys_fnmadd_exact(v_cpy, v_tr, v_bp_m2y8),
                v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y8.data());
            build_direct_rys_axis_simd_seeded(
                la_e, lb_e, lc_e, ld_e, v_seed,
                rys_fmadd_exact(v_cz, v_tr, v_k_m1z),
                rys_fmadd_exact(v_cz, v_tr, v_k_m2z),
                rys_fnmadd_exact(v_cpz, v_tr, v_bp_m1z8),
                rys_fnmadd_exact(v_cpz, v_tr, v_bp_m2z8),
                v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z8.data());

            plan.extract_batch_slices_vec8(tbl, ext_ptrs8, slice_ptr, b_base + 2 * b, two_a8);
        }
        return 2 * total_roots;
    };

    auto build_group_4ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m1x,
                                const Simd& v_bp_m1y,
                                const Simd& v_bp_m1z,
                                const Simd& v_bp_m2x,
                                const Simd& v_bp_m2y,
                                const Simd& v_bp_m2z,
                                int ikp0,
                                int b_base) noexcept -> int {
        const auto& k0 = scr.ket[static_cast<std::size_t>(ikp0 + 0)];
        const auto& k1 = scr.ket[static_cast<std::size_t>(ikp0 + 1)];
        const auto& k2 = scr.ket[static_cast<std::size_t>(ikp0 + 2)];
        const auto& k3 = scr.ket[static_cast<std::size_t>(ikp0 + 3)];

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
                config,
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

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            make_simd4(2.0 * k0.ex1, 2.0 * k1.ex1, 2.0 * k2.ex1, 2.0 * k3.ex1),
            make_simd4(2.0 * k0.ex2, 2.0 * k1.ex2, 2.0 * k2.ex2, 2.0 * k3.ex2),
        };

        build_and_extract_batches(
            total_roots, b_base,
            v_bp_half_inv,
            v_bp_m1x, v_bp_m1y, v_bp_m1z,
            v_bp_m2x, v_bp_m2y, v_bp_m2z,
            load_simd(ex41h_lane),
            make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv),
            load_simd(b10t_lane), load_simd(bp01t_lane),
            make_simd4(k0.minus_first[0], k1.minus_first[0], k2.minus_first[0], k3.minus_first[0]),
            make_simd4(k0.minus_first[1], k1.minus_first[1], k2.minus_first[1], k3.minus_first[1]),
            make_simd4(k0.minus_first[2], k1.minus_first[2], k2.minus_first[2], k3.minus_first[2]),
            make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]),
            make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]),
            make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]),
            load_simd(cx_lane), load_simd(cy_lane), load_simd(cz_lane),
            load_simd(cpx_lane), load_simd(cpy_lane), load_simd(cpz_lane),
            two_a,
            [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                v_tr = make_simd4(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                v_seed = make_simd4(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
            });
        return total_roots;
    };

    auto build_group_1ket = [&](const DirectRysPreparedPair& bp,
                                const Simd& v_bp_half_inv,
                                const Simd& v_bp_m1x,
                                const Simd& v_bp_m1y,
                                const Simd& v_bp_m1z,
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
            config,
            all_t2, all_prefW);

        const Simd two_a[4] = {
            Simd(2.0 * bp.ex1),
            Simd(2.0 * bp.ex2),
            Simd(2.0 * kp.ex1),
            Simd(2.0 * kp.ex2),
        };

        build_and_extract_batches(
            nbatches, b_base,
            v_bp_half_inv,
            v_bp_m1x, v_bp_m1y, v_bp_m1z,
            v_bp_m2x, v_bp_m2y, v_bp_m2z,
            Simd(0.5 * ex41), Simd(kp.half_inv),
            Simd(bp.zeta * kp.half_inv * ex41),
            Simd(kp.zeta * bp.half_inv * ex41),
            Simd(kp.minus_first[0]), Simd(kp.minus_first[1]), Simd(kp.minus_first[2]),
            Simd(kp.minus_second[0]), Simd(kp.minus_second[1]), Simd(kp.minus_second[2]),
            Simd(bp.zeta * pqx * ex41), Simd(bp.zeta * pqy * ex41), Simd(bp.zeta * pqz * ex41),
            Simd(kp.zeta * pqx * ex41), Simd(kp.zeta * pqy * ex41), Simd(kp.zeta * pqz * ex41),
            two_a,
            [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                v_tr = load_simd(all_t2 + 4 * b);
                v_seed = load_simd(all_prefW + 4 * b);
            });
        return nbatches;
    };

    const bool bra_id = is_global_xl_axis_identity(la, config.axis_modes[0]) &&
                        is_global_xl_axis_identity(lb, config.axis_modes[1]);
    const bool ket_id = is_global_xl_axis_identity(lc, config.axis_modes[2]) &&
                        is_global_xl_axis_identity(ld, config.axis_modes[3]);

    if (single_pass) {
        int b_cur = 0;
        for (int ibp = 0; ibp < n_bra; ++ibp) {
            const int nk_cur = dscr.n_ket_of_bra[static_cast<std::size_t>(ibp)];
            if (nk_cur == 0) continue;
            const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
            const Simd v_bp_half_inv(bp.half_inv);
            const Simd v_bp_m1x(bp.minus_first[0]);
            const Simd v_bp_m1y(bp.minus_first[1]);
            const Simd v_bp_m1z(bp.minus_first[2]);
            const Simd v_bp_m2x(bp.minus_second[0]);
            const Simd v_bp_m2y(bp.minus_second[1]);
            const Simd v_bp_m2z(bp.minus_second[2]);
            int ikp = 0;
            for (; ikp + 8 <= nk_cur; ikp += 8) {
                b_cur += build_group_8ket(bp, ikp, b_cur);
            }
            for (; ikp + 4 <= nk_cur; ikp += 4) {
                b_cur += build_group_4ket(
                    bp, v_bp_half_inv, v_bp_m1x, v_bp_m1y, v_bp_m1z,
                    v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
            for (; ikp < nk_cur; ++ikp) {
                b_cur += build_group_1ket(
                    bp, v_bp_half_inv, v_bp_m1x, v_bp_m1y, v_bp_m1z,
                    v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, b_cur);
            }
        }

        double* dst_ptrs[Plan::kMaxBlocks]{};
        if (ket_id && bra_id && config.prescale == 1.0) {
            for (int ab = 0; ab < nAB; ++ab) {
                const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
                for (int blk = 0; blk < nblocks; ++blk) {
                    dst_ptrs[blk] = plan.block_out_ptrs[blk] + row_off;
                }
                plan.contract_ab_row(tbl, slice_ptr, ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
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
                plan.contract_ab_row(tbl, slice_ptr, ab, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }
            transform_full_cart_blocks_to_ptrs(
                l_arr, config.axis_modes, config.prescale,
                nblocks, n_cart, out_size,
                dscr.cart_acc.data(), plan.block_out_ptrs, dscr.batch_out);
            return true;
        }

        // Large high-AM quartet (> 256 KiB): L2-tiled `ab` chunks + early Ket transform.
        const std::size_t out_CD =
            static_cast<std::size_t>(out_dims[2]) * static_cast<std::size_t>(out_dims[3]);
        const int ab_min = std::min(8, nAB);
        const int ab_tile = std::clamp(
            static_cast<int>(kL2CartTileDoubles / (static_cast<std::size_t>(nblocks) * nCD)),
            ab_min, nAB);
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
                plan.contract_ab_row(tbl, slice_ptr, ab0 + t, b_cur, /*init_overwrite=*/true, dst_ptrs);
            }

            apply_global_xl_pair_batch_to_modes(
                lc, ld, config.axis_modes[2], config.axis_modes[3],
                nblocks * ab_len, 1, ket_scale,
                dscr.tile_cd.data(), dscr.tile_ket_out.data());

            const std::size_t dst_off = static_cast<std::size_t>(ab0) * out_CD;
            if (bra_id) {
                for (int blk = 0; blk < nblocks; ++blk) {
                    std::memcpy(
                        plan.block_out_ptrs[blk] + dst_off,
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
                plan.block_out_ptrs[blk]);
        }
        return true;
    }

    // Multi-group fallback when all-group pre-slicing exceeds 512 KiB budget.
    ensure_vec_size(dscr.cart_acc, static_cast<std::size_t>(nblocks) * n_cart);
    bool first_group = true;
    double* dst_ptrs[Plan::kMaxBlocks]{};

    auto accumulate_group_rows = [&](int nb) noexcept {
        for (int ab = 0; ab < nAB; ++ab) {
            const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;
            for (int blk = 0; blk < nblocks; ++blk) {
                dst_ptrs[blk] =
                    dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off;
            }
            plan.contract_ab_row(tbl, slice_ptr, ab, nb, first_group, dst_ptrs);
        }
        first_group = false;
    };

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const int nk_cur = dscr.n_ket_of_bra[static_cast<std::size_t>(ibp)];
        if (nk_cur == 0) continue;
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m1x(bp.minus_first[0]);
        const Simd v_bp_m1y(bp.minus_first[1]);
        const Simd v_bp_m1z(bp.minus_first[2]);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        int ikp = 0;
        for (; ikp + 8 <= nk_cur; ikp += 8) {
            accumulate_group_rows(build_group_8ket(bp, ikp, 0));
        }
        for (; ikp + 4 <= nk_cur; ikp += 4) {
            accumulate_group_rows(
                build_group_4ket(bp, v_bp_half_inv, v_bp_m1x, v_bp_m1y, v_bp_m1z,
                                 v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0));
        }
        for (; ikp < nk_cur; ++ikp) {
            accumulate_group_rows(
                build_group_1ket(bp, v_bp_half_inv, v_bp_m1x, v_bp_m1y, v_bp_m1z,
                                 v_bp_m2x, v_bp_m2y, v_bp_m2z, ikp, 0));
        }
    }

    transform_full_cart_blocks_to_ptrs(
        l_arr, config.axis_modes, config.prescale,
        nblocks, n_cart, out_size,
        dscr.cart_acc.data(), plan.block_out_ptrs, dscr.batch_out);
    return true;
}

template <class Plan, std::size_t NOut>
bool compute_rys_quartet_deriv_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, NOut>& out)
{
    Plan plan;
    const RysPlanStatus st = plan.init(shells, eval_mask, out);
    if (st == RysPlanStatus::empty_done) return true;
    if (st == RysPlanStatus::unsupported) return false;
    return execute_rys_quartet_deriv_ordered(config, shells, bra_pairs, ket_pairs, plan);
}

bool should_swap_deriv_pair(
    const md_eri::Shell& s0, int l_ext0,
    const md_eri::Shell& s1, int l_ext1) noexcept
{
    // Only swap when s1 has output dimension 1 (s or unit shell), which hits
    // the la_e == 0 / lc_e == 0 3-index VRR specialization at ZERO 4D memory
    // permutation cost (`mem_swap == false`).
    if (l_ext1 == 0 && l_ext0 > 0) return true;
    if (s1.l == 0 && s0.l > 0) return l_ext0 > l_ext1;
    return false;
}

template <class Plan, std::size_t NOut>
bool compute_rys_quartet_deriv_direct_impl(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, NOut>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? Plan::kDerivOrder : 0);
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
    auto& dscr = rys_deriv_scratch();
    rys_pool_cache().begin();
    RysPairWork unit_bra_stk[32];
    RysPairWork unit_ket_stk[32];
    auto bra_pairs = detail::get_or_build_rys_pairs_fast(
        *ord_shells[0], *ord_shells[1], config.precision,
        unit_bra_stk, 32u, dscr.unit_bra_heap);
    auto ket_pairs = detail::get_or_build_rys_pairs_fast(
        *ord_shells[2], *ord_shells[3], config.precision,
        unit_ket_stk, 32u, dscr.unit_ket_heap);
    const std::size_t nb_p = bra_pairs.size();
    const std::size_t nk_p = ket_pairs.size();
    if (nb_p * nk_p > k4_limit) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const bool mem_swap_ab = swap_ab && (out_dims[0] > 1 && out_dims[1] > 1);
    const bool mem_swap_cd = swap_cd && (out_dims[2] > 1 && out_dims[3] > 1);
    const bool already_mem_perm = mem_swap_ab || mem_swap_cd;
    const bool bk_changes_mem =
        (out_dims[0] * out_dims[1] > 1) && (out_dims[2] * out_dims[3] > 1);
    const bool swap_bk =
        (nb_p > 0 && nk_p > 0) &&
        (already_mem_perm
             ? ((nb_p / 4 > nk_p / 4) ||
                (nb_p == nk_p &&
                 ncart(ord_shells[0]->l) * ncart(ord_shells[1]->l) >
                     ncart(ord_shells[2]->l) * ncart(ord_shells[3]->l)))
             : (!bk_changes_mem
                    ? ((nk_p < 4 && nb_p >= 4) || (nb_p / 4 > nk_p / 4))
                    : ((nk_p < 4 && nb_p >= 4) || (nb_p / 4 >= nk_p / 4 + 2))));
    if (swap_bk) {
        std::swap(pos[0], pos[2]);
        std::swap(pos[1], pos[3]);
        std::swap(ord_shells[0], ord_shells[2]);
        std::swap(ord_shells[1], ord_shells[3]);
        std::swap(bra_pairs, ket_pairs);
    }

    if (!swap_ab && !swap_cd && !swap_bk) {
        return compute_rys_quartet_deriv_direct_ordered<Plan>(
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

    const bool need_mem_reorder = already_mem_perm || (swap_bk && bk_changes_mem);
    if (!need_mem_reorder) {
        std::array<double*, NOut> ord_out{};
        if constexpr (Plan::kDerivOrder == 1) {
            for (int k = 0; k < 4; ++k) {
                if ((ord_mask & (1u << k)) == 0) continue;
                const int p = pos[static_cast<std::size_t>(k)];
                for (int ax = 0; ax < 3; ++ax) {
                    ord_out[static_cast<std::size_t>(3 * k + ax)] =
                        out[static_cast<std::size_t>(3 * p + ax)];
                }
            }
        } else {
            for (int X = 0; X < 4; ++X) {
                if ((eval_mask & (1u << X)) == 0) continue;
                for (int Y = X; Y < 4; ++Y) {
                    if ((eval_mask & (1u << Y)) == 0) continue;
                    const bool same = (X == Y);
                    for (int i = 0; i < 3; ++i) {
                        for (int j = same ? i : 0; j < 3; ++j) {
                            double* dst =
                                out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                            if (dst == nullptr) continue;
                            int po = 3 * slot_of_in[X] + i;
                            int qo = 3 * slot_of_in[Y] + j;
                            if (po > qo) std::swap(po, qo);
                            ord_out[static_cast<std::size_t>(po * 12 + qo)] = dst;
                        }
                    }
                }
            }
        }
        return compute_rys_quartet_deriv_direct_ordered<Plan>(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out);
    }

    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    struct MapPair {
        const double* src;
        double* dst;
    };
    MapPair maps[Plan::kMaxBlocks]{};
    int nmaps = 0;
    auto& ord_buf = dscr.ord_buf;
    ensure_vec_size(ord_buf, static_cast<std::size_t>(Plan::kMaxBlocks) * out_size);
    std::array<double*, NOut> ord_out{};

    if constexpr (Plan::kDerivOrder == 1) {
        for (int k = 0; k < 4; ++k) {
            if ((ord_mask & (1u << k)) == 0) continue;
            const int p = pos[static_cast<std::size_t>(k)];
            for (int ax = 0; ax < 3; ++ax) {
                double* dst = out[static_cast<std::size_t>(3 * p + ax)];
                if (dst == nullptr) continue;
                double* buf = ord_buf.data() + static_cast<std::size_t>(nmaps) * out_size;
                ord_out[static_cast<std::size_t>(3 * k + ax)] = buf;
                maps[nmaps++] = {buf, dst};
            }
        }
    } else {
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
    }

    if (!compute_rys_quartet_deriv_direct_ordered<Plan>(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int m = 0; m < nmaps; ++m) {
        reorder_from_pos_dims(pos, out_dims, ord_dims, maps[m].src, maps[m].dst);
    }
    return true;
}

}  // namespace

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out)
{
    return compute_rys_quartet_deriv_direct_impl<RysDeriv1Plan>(
        config, shells, eval_mask, k4_limit, out);
}

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out)
{
    return compute_rys_quartet_deriv_direct_impl<RysDeriv2Plan>(
        config, shells, eval_mask, k4_limit, out);
}

}  // namespace libaoint::engine
