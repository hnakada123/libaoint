// SPDX-License-Identifier: Apache-2.0
//
// Direct Rys quadrature backend for undifferentiated ERIs:
//   - Global Direct Rys (with factored 2-shell compact representative reduction)
//   - Pople-Hehre Cylindrical Direct Rys + sparse CYL->pure projection + SO(3) Wigner-D

#include "rys_direct.hpp"
#include "rys_direct_internal.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "wigner_so3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace detail {

DirectRysScratch& direct_rys_scratch()
{
    return engine_scratch_slot<ScratchSlot::DirectRys, DirectRysScratch>();
}

}  // namespace detail

bool is_1root_per_term_rys_kernel(const TwoBodyKernel* kernel) noexcept
{
    return detail::is_1root_per_term_rys_kernel(kernel);
}

int rys_config_total_roots(
    const QuartetConfig& config, int nroots, bool invalid_unit_pair) noexcept
{
    return detail::rys_config_total_roots(config, nroots, invalid_unit_pair);
}

namespace {

using detail::DirectRysFrame;
using detail::DirectRysPreparedPair;
using detail::DirectRysScratch;
using detail::RysKetGroupParams;
using detail::RysOpConfig;
using detail::build_direct_rys_axis_3idx_ket_vrr;
using detail::build_direct_rys_axis_simd_seeded;
using detail::cart_component;
using detail::direct_rys_scratch;
using detail::fill_rys_rsh_roots;
using detail::hadd4_vec4_add;
using detail::prepare_direct_frame_global;
using detail::prepare_direct_pairs_in_frame;
using detail::prepare_rys_ket_group1;
using detail::prepare_rys_ket_group_n;
using detail::rys_fmadd_exact;
using detail::rys_fnmadd_exact;

constexpr int kPairLBase = kGeneralMaxL + 1;  // 9
constexpr int kMaxPairCart = ncart(kGeneralMaxL) * ncart(kGeneralMaxL);  // 2025

inline unsigned long long pack_rep_key(std::initializer_list<int> vals) noexcept
{
    unsigned long long key = 0;
    for (int v : vals) key = key * 16ull + static_cast<unsigned long long>(v);
    return key;
}

inline int find_or_add_rep_idx(
    std::vector<unsigned long long>& keys, unsigned long long key)
{
    for (std::size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == key) return static_cast<int>(i);
    }
    const int idx = static_cast<int>(keys.size());
    keys.push_back(key);
    return idx;
}

// ---------------------------------------------------------------------------
// Factored 2-shell Bra (324 slots) and Ket (972 slots) representative tables,
// replacing the 157,464-slot (1.26 MiB) 4-shell cache & global mutex.
// ---------------------------------------------------------------------------
struct BraRepPlan {
    int la = 0, lb = 0;
    int na = 0, nb = 0, nAB = 0;
    int mmax = 0, nRepAB = 0;
    std::vector<int> rep_of_ab;
    std::vector<unsigned char> bra_y_odd;
    std::vector<unsigned short> bra_x;
    std::vector<unsigned short> bra_xsum;
    std::vector<unsigned short> bra_y;
    std::vector<unsigned short> bra_ysum;
    std::vector<unsigned short> bra_z;
};

struct KetRepPlan {
    int lc = 0, ld = 0;
    int nc = 0, nd = 0, nCD = 0;
    int nmax = 0, nRepCD = 0, nRepCD_even_y = 0;
    bool cd_y_partitioned = false;
    std::vector<int> rep_of_cd;
    std::vector<unsigned short> kx_2d;
    std::vector<unsigned short> kx_sum;
    std::vector<unsigned short> ky_2d;
    std::vector<unsigned short> ky_sum;
    std::vector<unsigned short> kz_2d;
};

BraRepPlan build_bra_rep_plan(int la, int lb, bool reduce_xy, bool reduce_z)
{
    BraRepPlan p;
    p.la = la;
    p.lb = lb;
    p.na = ncart(la);
    p.nb = ncart(lb);
    p.nAB = p.na * p.nb;
    p.mmax = la + lb;
    p.rep_of_ab.resize(static_cast<std::size_t>(p.nAB));

    std::vector<int> rep_list;
    if (reduce_xy || reduce_z) {
        std::vector<unsigned long long> keys;
        keys.reserve(static_cast<std::size_t>(p.nAB));
        for (int ia = 0; ia < p.na; ++ia) {
            const auto& ca = cart_component(la, ia);
            for (int ib = 0; ib < p.nb; ++ib) {
                const int ab = ia * p.nb + ib;
                const auto& cb = cart_component(lb, ib);
                const int x0 = reduce_xy ? (ca.lx + cb.lx) : ca.lx;
                const int x1 = reduce_xy ? 0 : cb.lx;
                const int y0 = reduce_xy ? (ca.ly + cb.ly) : ca.ly;
                const int y1 = reduce_xy ? 0 : cb.ly;
                const int z0 = reduce_z ? (ca.lz + cb.lz) : ca.lz;
                const int z1 = reduce_z ? 0 : cb.lz;
                const int r = find_or_add_rep_idx(keys, pack_rep_key({x0, x1, y0, y1, z0, z1}));
                if (r == p.nRepAB) {
                    rep_list.push_back(ab);
                    ++p.nRepAB;
                }
                p.rep_of_ab[static_cast<std::size_t>(ab)] = r;
            }
        }
    } else {
        p.nRepAB = p.nAB;
        rep_list.resize(static_cast<std::size_t>(p.nAB));
        for (int ab = 0; ab < p.nAB; ++ab) {
            p.rep_of_ab[static_cast<std::size_t>(ab)] = ab;
            rep_list[static_cast<std::size_t>(ab)] = ab;
        }
    }

    p.bra_y_odd.resize(static_cast<std::size_t>(p.nRepAB));
    p.bra_x.resize(static_cast<std::size_t>(p.nRepAB));
    p.bra_xsum.resize(static_cast<std::size_t>(p.nRepAB));
    p.bra_y.resize(static_cast<std::size_t>(p.nRepAB));
    p.bra_ysum.resize(static_cast<std::size_t>(p.nRepAB));
    p.bra_z.resize(static_cast<std::size_t>(p.nRepAB));
    for (int r = 0; r < p.nRepAB; ++r) {
        const int ab = rep_list[static_cast<std::size_t>(r)];
        const auto& ca = cart_component(la, ab / p.nb);
        const auto& cb = cart_component(lb, ab % p.nb);
        const auto rs = static_cast<std::size_t>(r);
        p.bra_y_odd[rs] = static_cast<unsigned char>((ca.ly + cb.ly) & 1);
        p.bra_x[rs] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
        p.bra_xsum[rs] = static_cast<unsigned short>(ca.lx + cb.lx);
        p.bra_y[rs] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
        p.bra_ysum[rs] = static_cast<unsigned short>(ca.ly + cb.ly);
        p.bra_z[rs] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
    }
    return p;
}

KetRepPlan build_ket_rep_plan(int lc, int ld, int cd_reduce_mode, bool reduce_z, bool part_y)
{
    KetRepPlan p;
    p.lc = lc;
    p.ld = ld;
    p.nc = ncart(lc);
    p.nd = ncart(ld);
    p.nCD = p.nc * p.nd;
    p.nmax = lc + ld;
    p.rep_of_cd.resize(static_cast<std::size_t>(p.nCD));

    std::vector<int> rep_list;
    if (cd_reduce_mode != 0 || reduce_z) {
        std::vector<unsigned long long> keys;
        keys.reserve(static_cast<std::size_t>(p.nCD));
        for (int ic = 0; ic < p.nc; ++ic) {
            const auto& cc = cart_component(lc, ic);
            for (int id = 0; id < p.nd; ++id) {
                const int cd = ic * p.nd + id;
                const auto& cdv = cart_component(ld, id);
                const int x0 = (cd_reduce_mode == 2) ? (cc.lx + cdv.lx) : cc.lx;
                const int x1 = (cd_reduce_mode == 2) ? 0 : cdv.lx;
                const int y0 = (cd_reduce_mode != 0) ? (cc.ly + cdv.ly) : cc.ly;
                const int y1 = (cd_reduce_mode != 0) ? 0 : cdv.ly;
                const int z0 = reduce_z ? (cc.lz + cdv.lz) : cc.lz;
                const int z1 = reduce_z ? 0 : cdv.lz;
                const int r = find_or_add_rep_idx(keys, pack_rep_key({x0, x1, y0, y1, z0, z1}));
                if (r == p.nRepCD) {
                    rep_list.push_back(cd);
                    ++p.nRepCD;
                }
                p.rep_of_cd[static_cast<std::size_t>(cd)] = r;
            }
        }
    } else {
        p.nRepCD = p.nCD;
        rep_list.resize(static_cast<std::size_t>(p.nCD));
        for (int cd = 0; cd < p.nCD; ++cd) {
            p.rep_of_cd[static_cast<std::size_t>(cd)] = cd;
            rep_list[static_cast<std::size_t>(cd)] = cd;
        }
    }

    if (part_y && cd_reduce_mode != 0) {
        p.cd_y_partitioned = true;
        std::vector<int> even_list, odd_list;
        even_list.reserve(static_cast<std::size_t>(p.nRepCD));
        odd_list.reserve(static_cast<std::size_t>(p.nRepCD));
        std::vector<int> remap(static_cast<std::size_t>(p.nRepCD), 0);
        for (int rcd = 0; rcd < p.nRepCD; ++rcd) {
            const int cd = rep_list[static_cast<std::size_t>(rcd)];
            const auto& cc = cart_component(lc, cd / p.nd);
            const auto& cdv = cart_component(ld, cd % p.nd);
            if (((cc.ly + cdv.ly) & 1) == 0) {
                remap[static_cast<std::size_t>(rcd)] = static_cast<int>(even_list.size());
                even_list.push_back(cd);
            } else {
                odd_list.push_back(cd);
            }
        }
        p.nRepCD_even_y = static_cast<int>(even_list.size());
        int odd_pos = p.nRepCD_even_y;
        for (int rcd = 0; rcd < p.nRepCD; ++rcd) {
            const int cd = rep_list[static_cast<std::size_t>(rcd)];
            const auto& cc = cart_component(lc, cd / p.nd);
            const auto& cdv = cart_component(ld, cd % p.nd);
            if (((cc.ly + cdv.ly) & 1) != 0) {
                remap[static_cast<std::size_t>(rcd)] = odd_pos++;
            }
        }
        for (int cd = 0; cd < p.nCD; ++cd) {
            p.rep_of_cd[static_cast<std::size_t>(cd)] =
                remap[static_cast<std::size_t>(p.rep_of_cd[static_cast<std::size_t>(cd)])];
        }
        even_list.insert(even_list.end(), odd_list.begin(), odd_list.end());
        rep_list = std::move(even_list);
    }

    p.kx_2d.resize(static_cast<std::size_t>(p.nRepCD));
    p.kx_sum.resize(static_cast<std::size_t>(p.nRepCD));
    p.ky_2d.resize(static_cast<std::size_t>(p.nRepCD));
    p.ky_sum.resize(static_cast<std::size_t>(p.nRepCD));
    p.kz_2d.resize(static_cast<std::size_t>(p.nRepCD));
    for (int rcd = 0; rcd < p.nRepCD; ++rcd) {
        const int cd = rep_list[static_cast<std::size_t>(rcd)];
        const auto& cc = cart_component(lc, cd / p.nd);
        const auto& cdv = cart_component(ld, cd % p.nd);
        const auto rs = static_cast<std::size_t>(rcd);
        p.kx_2d[rs] = static_cast<unsigned short>(cdv.lx * (lc + 1) + cc.lx);
        p.kx_sum[rs] = static_cast<unsigned short>(cc.lx + cdv.lx);
        p.ky_2d[rs] = static_cast<unsigned short>(cdv.ly * (lc + 1) + cc.ly);
        p.ky_sum[rs] = static_cast<unsigned short>(cc.ly + cdv.ly);
        p.kz_2d[rs] = static_cast<unsigned short>(cdv.lz * (lc + 1) + cc.lz);
    }
    return p;
}

const BraRepPlan& get_bra_rep_plan(int la, int lb, bool reduce_xy, bool reduce_z)
{
    constexpr int kCount = 4 * kPairLBase * kPairLBase;  // 324
    static std::array<BraRepPlan, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const int v = (reduce_xy ? 1 : 0) + 2 * (reduce_z ? 1 : 0);
    const std::size_t idx = static_cast<std::size_t>((v * kPairLBase + la) * kPairLBase + lb);
    std::call_once(once[idx], [&] {
        cache[idx] = build_bra_rep_plan(la, lb, reduce_xy, reduce_z);
    });
    return cache[idx];
}

const KetRepPlan& get_ket_rep_plan(
    int lc, int ld, int cd_reduce_mode, bool reduce_z, bool ab_reduce_xy)
{
    constexpr int kCount = 12 * kPairLBase * kPairLBase;  // 972
    static std::array<KetRepPlan, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const int mode = std::clamp(cd_reduce_mode, 0, 2);
    const bool part_y = ab_reduce_xy && (mode != 0);
    const int v = mode + 3 * ((reduce_z ? 1 : 0) + 2 * (part_y ? 1 : 0));
    const std::size_t idx = static_cast<std::size_t>((v * kPairLBase + lc) * kPairLBase + ld);
    std::call_once(once[idx], [&] {
        cache[idx] = build_ket_rep_plan(lc, ld, mode, reduce_z, part_y);
    });
    return cache[idx];
}

// Stack-resident quartet representative view combining cached 2-shell BraRepPlan
// and KetRepPlan with pre-strided 1D ket offsets for the active frame mode.
struct QuartetRepView {
    const BraRepPlan& bra;
    const KetRepPlan& ket;
    unsigned short ket_x_off[kMaxPairCart];
    unsigned short ket_y_off[kMaxPairCart];
    unsigned short ket_z_off[kMaxPairCart];

    QuartetRepView(const BraRepPlan& b, const KetRepPlan& k, bool ph_frame, bool cd_zero_x) noexcept
        : bra(b), ket(k)
    {
        const auto ab_s = static_cast<unsigned short>((b.lb + 1) * (b.la + 1));
        const auto ph_s = static_cast<unsigned short>(b.mmax + 1);
        const int nRepCD = k.nRepCD;
        if (ph_frame) {
            const unsigned short* kx = cd_zero_x ? k.kx_sum.data() : k.kx_2d.data();
            const unsigned short* ky = k.ky_sum.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ph_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ph_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        } else {
            const unsigned short* kx = k.kx_2d.data();
            const unsigned short* ky = k.ky_2d.data();
            const unsigned short* kz = k.kz_2d.data();
            for (int r = 0; r < nRepCD; ++r) {
                ket_x_off[r] = static_cast<unsigned short>(kx[r] * ab_s);
                ket_y_off[r] = static_cast<unsigned short>(ky[r] * ab_s);
                ket_z_off[r] = static_cast<unsigned short>(kz[r] * ab_s);
            }
        }
    }
};

// Sparse CSR contraction table from 2-shell CYL representatives -> rotated solid harmonics.
struct PairCylEntry {
    int rep_idx;
    double coef;
};

struct PairCylTable {
    std::vector<PairCylEntry> entries;
    std::vector<int> row_ptr;
};

PairCylTable build_pair_cyl_csr_table(
    int l1, int l2, int nRep, const std::vector<int>& rep_of_pair)
{
    PairCylTable tbl;
    const int n1 = ncart(l1), n2 = ncart(l2);
    const int np1 = 2 * l1 + 1, np2 = 2 * l2 + 1;
    const int np12 = np1 * np2;
    tbl.row_ptr.assign(static_cast<std::size_t>(np12 + 1), 0);

    const auto& ftab = fused_transform_tables();
    const auto& csr1 = ftab.csr_std[static_cast<std::size_t>(l1)];
    const auto& csr2 = ftab.csr_std[static_cast<std::size_t>(l2)];

    std::vector<double> row_acc(static_cast<std::size_t>(nRep), 0.0);
    for (int m1 = 0; m1 < np1; ++m1) {
        for (int m2 = 0; m2 < np2; ++m2) {
            const int p12 = m1 * np2 + m2;
            std::fill(row_acc.begin(), row_acc.end(), 0.0);
            for (int i1 = 0; i1 < n1; ++i1) {
                const double c1 = csr1.at(m1, i1);
                if (c1 == 0.0) continue;
                for (int i2 = 0; i2 < n2; ++i2) {
                    const double c2 = csr2.at(m2, i2);
                    if (c2 == 0.0) continue;
                    const int rep = rep_of_pair[static_cast<std::size_t>(i1 * n2 + i2)];
                    row_acc[static_cast<std::size_t>(rep)] += c1 * c2;
                }
            }
            for (int r = 0; r < nRep; ++r) {
                const double v = row_acc[static_cast<std::size_t>(r)];
                if (std::abs(v) > 1.0e-15) tbl.entries.push_back({r, v});
            }
            tbl.row_ptr[static_cast<std::size_t>(p12 + 1)] = static_cast<int>(tbl.entries.size());
        }
    }
    return tbl;
}

const PairCylTable& get_bra_cyl_table(int la, int lb, bool reduce_ab_z)
{
    constexpr int kLBase = kMaxPureSo3L + 1;
    constexpr int kCount = 2 * kLBase * kLBase;
    static std::array<PairCylTable, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const std::size_t idx =
        static_cast<std::size_t>(((reduce_ab_z ? 1 : 0) * kLBase + la) * kLBase + lb);
    std::call_once(once[idx], [&] {
        const BraRepPlan& bp = get_bra_rep_plan(la, lb, /*reduce_xy=*/true, reduce_ab_z);
        cache[idx] = build_pair_cyl_csr_table(la, lb, bp.nRepAB, bp.rep_of_ab);
    });
    return cache[idx];
}

const PairCylTable& get_ket_cyl_table(int lc, int ld, int cd_reduce_mode, bool reduce_cd_z)
{
    constexpr int kLBase = kMaxPureSo3L + 1;
    constexpr int kModes = 2;  // cd_reduce_mode in {1, 2}
    constexpr int kCount = 2 * kModes * kLBase * kLBase;
    static std::array<PairCylTable, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const int m_idx = (cd_reduce_mode >= 2) ? 1 : 0;
    const std::size_t idx = static_cast<std::size_t>(
        (((reduce_cd_z ? 1 : 0) * kModes + m_idx) * kLBase + lc) * kLBase + ld);
    std::call_once(once[idx], [&] {
        const KetRepPlan& kp = get_ket_rep_plan(
            lc, ld, (cd_reduce_mode >= 2) ? 2 : 1, reduce_cd_z, /*ab_reduce_xy=*/true);
        cache[idx] = build_pair_cyl_csr_table(lc, ld, kp.nRepCD, kp.rep_of_cd);
    });
    return cache[idx];
}

// Project PH-CYL representative buffer directly into rotated solid harmonics
// and finish with Pinchon-Hoggan SO(3) Wigner-D rotation into the global frame.
void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    bool reduce_ab_z,
    int cd_reduce_mode,
    bool reduce_cd_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    DirectRysScratch& scr,
    double* __restrict__ global_acc,
    int batch_count = 1)
{
    if (batch_count <= 0) return;
    const int la = bplan.la, lb = bplan.lb, lc = kplan.lc, ld = kplan.ld;
    const int nc_c = kplan.nc;
    const int nCD = kplan.nCD;
    const int nRepAB = bplan.nRepAB;
    const int nRepAB_tot = batch_count * nRepAB;
    const int nRepCD = kplan.nRepCD;
    const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
    const int np_c = 2 * lc + 1, np_d = 2 * ld + 1;
    const int np_ab = np_a * np_b;
    const int np_cd = np_c * np_d;

    auto& k1 = scr.cyl_k1;
    auto& k2 = scr.cyl_k2;
    auto& rot_pure = scr.cyl_rot_pure;
    const auto ensure_d = [](std::vector<double>& v, std::size_t n) {
        if (v.size() < n) v.resize(n);
    };
    ensure_d(rot_pure, static_cast<std::size_t>(batch_count) * np_ab * np_cd);

    // 1. Project ket representatives -> ket rotated solid harmonics [nRepAB_tot x np_cd].
    const double* ket_ptr = rep_buf;
    if (!kplan.cd_y_partitioned && nRepCD == nCD) {
        if (lc == 0 && ld == 0) {
            ket_ptr = rep_buf;
        } else if (ld == 0) {
            ensure_d(k2, static_cast<std::size_t>(nRepAB_tot) * np_c);
            project_axis_sparse_cart2pure(lc, rep_buf, k2.data(), nRepAB_tot, 1);
            ket_ptr = k2.data();
        } else if (lc == 0) {
            ensure_d(k2, static_cast<std::size_t>(nRepAB_tot) * np_d);
            project_axis_sparse_cart2pure(ld, rep_buf, k2.data(), nRepAB_tot, 1);
            ket_ptr = k2.data();
        } else {
            ensure_d(k1, static_cast<std::size_t>(nRepAB_tot) * nc_c * np_d);
            ensure_d(k2, static_cast<std::size_t>(nRepAB_tot) * np_cd);
            project_axis_sparse_cart2pure(ld, rep_buf, k1.data(), nRepAB_tot * nc_c, 1);
            project_axis_sparse_cart2pure(lc, k1.data(), k2.data(), nRepAB_tot, np_d);
            ket_ptr = k2.data();
        }
    } else {
        ensure_d(k2, static_cast<std::size_t>(nRepAB_tot) * np_cd);
        const PairCylTable& ktab = get_ket_cyl_table(lc, ld, cd_reduce_mode, reduce_cd_z);
        const auto& sp_ket = ktab.entries;
        const auto& krptr = ktab.row_ptr;
        int rab = 0;
        for (; rab + 4 <= nRepAB_tot; rab += 4) {
            const double* __restrict__ s0 = rep_buf + static_cast<std::size_t>(rab + 0) * nRepCD;
            const double* __restrict__ s1 = rep_buf + static_cast<std::size_t>(rab + 1) * nRepCD;
            const double* __restrict__ s2 = rep_buf + static_cast<std::size_t>(rab + 2) * nRepCD;
            const double* __restrict__ s3 = rep_buf + static_cast<std::size_t>(rab + 3) * nRepCD;
            double* __restrict__ d0 = k2.data() + static_cast<std::size_t>(rab + 0) * np_cd;
            double* __restrict__ d1 = k2.data() + static_cast<std::size_t>(rab + 1) * np_cd;
            double* __restrict__ d2 = k2.data() + static_cast<std::size_t>(rab + 2) * np_cd;
            double* __restrict__ d3 = k2.data() + static_cast<std::size_t>(rab + 3) * np_cd;
            for (int pcd = 0; pcd < np_cd; ++pcd) {
                const int b0 = krptr[static_cast<std::size_t>(pcd)];
                const int b1 = krptr[static_cast<std::size_t>(pcd + 1)];
                Vec4d acc(0.0);
                for (int b = b0; b < b1; ++b) {
                    const auto& e = sp_ket[static_cast<std::size_t>(b)];
                    const int r = e.rep_idx;
                    acc = vec4_fmadd(Vec4d(e.coef), Vec4d::make(s0[r], s1[r], s2[r], s3[r]), acc);
                }
                alignas(32) double v[4];
                acc.store(v);
                d0[pcd] = v[0];
                d1[pcd] = v[1];
                d2[pcd] = v[2];
                d3[pcd] = v[3];
            }
        }
        for (; rab < nRepAB_tot; ++rab) {
            const double* __restrict__ srow = rep_buf + static_cast<std::size_t>(rab) * nRepCD;
            double* __restrict__ drow = k2.data() + static_cast<std::size_t>(rab) * np_cd;
            for (int pcd = 0; pcd < np_cd; ++pcd) {
                const int b0 = krptr[static_cast<std::size_t>(pcd)];
                const int b1 = krptr[static_cast<std::size_t>(pcd + 1)];
                double acc = 0.0;
                for (int b = b0; b < b1; ++b) {
                    const auto& e = sp_ket[static_cast<std::size_t>(b)];
                    acc += e.coef * srow[e.rep_idx];
                }
                drow[pcd] = acc;
            }
        }
        ket_ptr = k2.data();
    }

    // 2. CSR-grouped Bra CYL -> (m_a, m_b) contraction into rot_pure [batch_count x np_ab x np_cd].
    const PairCylTable& btab = get_bra_cyl_table(la, lb, reduce_ab_z);
    const auto& sp_bra = btab.entries;
    const auto& rptr = btab.row_ptr;
    for (int bi = 0; bi < batch_count; ++bi) {
        const double* __restrict__ ket_b =
            ket_ptr + static_cast<std::size_t>(bi) * nRepAB * np_cd;
        double* __restrict__ rot_b =
            rot_pure.data() + static_cast<std::size_t>(bi) * np_ab * np_cd;
        for (int pab = 0; pab < np_ab; ++pab) {
            double* __restrict__ drow = rot_b + static_cast<std::size_t>(pab) * np_cd;
            const int b0 = rptr[static_cast<std::size_t>(pab)];
            const int b1 = rptr[static_cast<std::size_t>(pab + 1)];
            if (b0 == b1) {
                std::memset(drow, 0, static_cast<std::size_t>(np_cd) * sizeof(double));
                continue;
            }
            int idx = 0;
            for (; idx + 16 <= np_cd; idx += 16) {
                const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
                const double* s0 = ket_b + static_cast<std::size_t>(e0.rep_idx) * np_cd + idx;
                const Vec4d c0(e0.coef);
                Vec4d a0 = c0 * Vec4d::loadu(s0);
                Vec4d a1 = c0 * Vec4d::loadu(s0 + 4);
                Vec4d a2 = c0 * Vec4d::loadu(s0 + 8);
                Vec4d a3 = c0 * Vec4d::loadu(s0 + 12);
                for (int b = b0 + 1; b < b1; ++b) {
                    const auto& e = sp_bra[static_cast<std::size_t>(b)];
                    const double* s = ket_b + static_cast<std::size_t>(e.rep_idx) * np_cd + idx;
                    const Vec4d cv(e.coef);
                    a0 = vec4_fmadd(cv, Vec4d::loadu(s), a0);
                    a1 = vec4_fmadd(cv, Vec4d::loadu(s + 4), a1);
                    a2 = vec4_fmadd(cv, Vec4d::loadu(s + 8), a2);
                    a3 = vec4_fmadd(cv, Vec4d::loadu(s + 12), a3);
                }
                a0.storeu(drow + idx);
                a1.storeu(drow + idx + 4);
                a2.storeu(drow + idx + 8);
                a3.storeu(drow + idx + 12);
            }
            for (; idx + 4 <= np_cd; idx += 4) {
                const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
                Vec4d a0 = Vec4d(e0.coef) *
                    Vec4d::loadu(ket_b + static_cast<std::size_t>(e0.rep_idx) * np_cd + idx);
                for (int b = b0 + 1; b < b1; ++b) {
                    const auto& e = sp_bra[static_cast<std::size_t>(b)];
                    a0 = vec4_fmadd(
                        Vec4d(e.coef),
                        Vec4d::loadu(ket_b + static_cast<std::size_t>(e.rep_idx) * np_cd + idx),
                        a0);
                }
                a0.storeu(drow + idx);
            }
            for (; idx < np_cd; ++idx) {
                double acc = 0.0;
                for (int b = b0; b < b1; ++b) {
                    const auto& e = sp_bra[static_cast<std::size_t>(b)];
                    acc += e.coef * ket_b[static_cast<std::size_t>(e.rep_idx) * np_cd + idx];
                }
                drow[idx] = acc;
            }
        }
    }

    // 3. Rotate solid harmonics [batch_count x np_a, np_b, np_c, np_d] in SO(3) via Wigner-D.
    rotate_pure_quartet_so3_batch(
        ph.rot, {la, lb, lc, ld}, modes, batch_count, prescale, rot_pure.data(), global_acc);
}

// PH-frame Y axis builder: AB_y == CD_y == 0, absorbing `seed` = v_root_pref.
template <typename VecT = Simd>
inline void build_direct_rys_axis_simd_ph_y_seeded(
    int la, int lb, int lc, int ld,
    const VecT& seed,
    const VecT& c00, const VecT& cp00,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    VecT* __restrict__ buf) noexcept
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int lsum, int jsum) noexcept {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 * seed + c00 * buf[IDX(0, 1)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                VecT(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

// Coplanar / 3-center PH-frame Y axis builder (`AB_y == CD_y == PQ_y == 0`):
// only `(lsum + jsum)` even entries are nonzero by `y -> -y` reflection parity.
template <typename VecT = Simd>
inline void build_direct_rys_axis_simd_ph_y_coplanar_seeded(
    int mmax, int nmax,
    const VecT& seed,
    const VecT& b10, const VecT& b00, const VecT& bp01,
    VecT* __restrict__ buf) noexcept
{
    auto IDX = [&](int lsum, int jsum) noexcept {
        return lsum * (mmax + 1) + jsum;
    };

    buf[IDX(0, 0)] = seed;
    for (int l = 2; l <= nmax; l += 2) {
        buf[IDX(l, 0)] = VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)];
    }
    for (int j = 2; j <= mmax; j += 2) {
        buf[IDX(0, j)] = VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)];
    }
    if (mmax >= 1 && nmax >= 1) {
        buf[IDX(1, 1)] = b00 * seed;
        for (int j = 3; j <= mmax; j += 2) {
            buf[IDX(1, j)] =
                VecT(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                b00 * buf[IDX(0, j - 1)];
        }
    }
    for (int j = 1; j <= mmax; ++j) {
        const VecT vj_b00 = VecT(static_cast<double>(j)) * b00;
        for (int l = 2 + (j & 1); l <= nmax; l += 2) {
            buf[IDX(l, j)] =
                VecT(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                vj_b00 * buf[IDX(l - 1, j - 1)];
        }
    }
}

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    for (int k = 0; k < 3; ++k) frame.rotate_origin[k] = A[k];
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

template <bool PhFrame, bool CoplanarY = false, typename VecT = Simd>
inline void accumulate_2d_rys_batches(
    const QuartetRepView& view,
    int nbatches,
    const VecT* __restrict__ ax_base, std::size_t ax_stride,
    const VecT* __restrict__ ay_base, std::size_t ay_stride,
    const VecT* __restrict__ az_base, std::size_t az_stride,
    double* __restrict__ rep_acc) noexcept
{
    if (nbatches <= 0) return;

    const auto& bplan = view.bra;
    const auto& kplan = view.ket;
    const int nRepAB = bplan.nRepAB;
    const int nRepCD = kplan.nRepCD;
    const int nRepCD_even = kplan.nRepCD_even_y;
    const unsigned char* __restrict__ b_yodd = bplan.bra_y_odd.data();
    const unsigned short* __restrict__ bx_arr =
        PhFrame ? bplan.bra_xsum.data() : bplan.bra_x.data();
    const unsigned short* __restrict__ by_arr =
        PhFrame ? bplan.bra_ysum.data() : bplan.bra_y.data();
    const unsigned short* __restrict__ bz_arr = bplan.bra_z.data();
    const unsigned short* __restrict__ kx_arr = view.ket_x_off;
    const unsigned short* __restrict__ ky_arr = view.ket_y_off;
    const unsigned short* __restrict__ kz_arr = view.ket_z_off;

    constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
    const VecT* ax_b[kMaxBatches];
    const VecT* ay_b[kMaxBatches];
    const VecT* az_b[kMaxBatches];

    for (int rab = 0; rab < nRepAB; ++rab) {
        int rcd_begin = 0;
        int rcd_end = nRepCD;
        if constexpr (PhFrame && CoplanarY) {
            if (b_yodd[rab] == 0u) rcd_end = nRepCD_even;
            else rcd_begin = nRepCD_even;
            if (rcd_begin >= rcd_end) continue;
        }

        const std::size_t bx = bx_arr[rab];
        const std::size_t by = by_arr[rab];
        const std::size_t bz = bz_arr[rab];
        for (int b = 0; b < nbatches; ++b) {
            ax_b[b] = ax_base + static_cast<std::size_t>(b) * ax_stride + bx;
            ay_b[b] = ay_base + static_cast<std::size_t>(b) * ay_stride + by;
            az_b[b] = az_base + static_cast<std::size_t>(b) * az_stride + bz;
        }
        double* __restrict__ dst_row = rep_acc + static_cast<std::size_t>(rab) * nRepCD;

        int rcd = rcd_begin;
        const VecT* ax0 = ax_b[0];
        const VecT* ay0 = ay_b[0];
        const VecT* az0 = az_b[0];
        if (nbatches == 1) {
            for (; rcd + 4 <= rcd_end; rcd += 4) {
                const VecT s0 = ax0[kx_arr[rcd + 0]] * ay0[ky_arr[rcd + 0]] * az0[kz_arr[rcd + 0]];
                const VecT s1 = ax0[kx_arr[rcd + 1]] * ay0[ky_arr[rcd + 1]] * az0[kz_arr[rcd + 1]];
                const VecT s2 = ax0[kx_arr[rcd + 2]] * ay0[ky_arr[rcd + 2]] * az0[kz_arr[rcd + 2]];
                const VecT s3 = ax0[kx_arr[rcd + 3]] * ay0[ky_arr[rcd + 3]] * az0[kz_arr[rcd + 3]];
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        } else {
            for (; rcd + 4 <= rcd_end; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                VecT s0 = ax0[k0x] * ay0[k0y] * az0[k0z];
                VecT s1 = ax0[k1x] * ay0[k1y] * az0[k1z];
                VecT s2 = ax0[k2x] * ay0[k2y] * az0[k2z];
                VecT s3 = ax0[k3x] * ay0[k3y] * az0[k3z];
                for (int b = 1; b < nbatches; ++b) {
                    const VecT* axb = ax_b[b];
                    const VecT* ayb = ay_b[b];
                    const VecT* azb = az_b[b];
                    s0 += axb[k0x] * ayb[k0y] * azb[k0z];
                    s1 += axb[k1x] * ayb[k1y] * azb[k1z];
                    s2 += axb[k2x] * ayb[k2y] * azb[k2z];
                    s3 += axb[k3x] * ayb[k3y] * azb[k3z];
                }
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        }
        for (; rcd < rcd_end; ++rcd) {
            const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
            VecT s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
            for (int b = 1; b < nbatches; ++b) {
                s += ax_b[b][kx] * ay_b[b][ky] * az_b[b][kz];
            }
            dst_row[rcd] += hsum(s);
        }
    }
}

template <bool PhFrame, bool CoplanarY = false, bool CdZeroX = false>
void accumulate_direct_compact_hybrid(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const QuartetRepView& view,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ rep_acc)
{
    const RysOpConfig op = RysOpConfig::from_rsh(full_scale, erf_scale, omega);
    if (op.rsh.is_zero()) return;

    const auto& bplan = view.bra;
    const auto& kplan = view.ket;
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const std::size_t full_axis_size =
        static_cast<std::size_t>(ld + 1) * (lc + 1) * (lb + 1) * (la + 1);
    const std::size_t ax_stride =
        PhFrame ? (CdZeroX ? static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1)
                           : static_cast<std::size_t>(ld + 1) * (lc + 1) * (bplan.mmax + 1))
                : full_axis_size;
    const std::size_t ay_stride =
        PhFrame ? static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1)
                : full_axis_size;
    const std::size_t az_stride = full_axis_size;

    const int max_ket_batches = (op.rsh.has_full ? nroots : 0) + (op.rsh.has_lr ? nroots : 0);
    const int max_root_batches = (max_ket_batches + 3) / 4;
    const bool use_ket8 = (n_ket_pairs >= 8);
    const int rem8 = n_ket_pairs % 8;
    const int max_batches4 = (rem8 >= kSimdW)
                                 ? std::max(max_ket_batches, max_root_batches)
                                 : ((rem8 > 0) ? max_root_batches : 0);

    auto& scr = direct_rys_scratch();
    if (use_ket8) {
        const std::size_t need_x8 = static_cast<std::size_t>(max_ket_batches) * ax_stride;
        const std::size_t need_y8 = static_cast<std::size_t>(max_ket_batches) * ay_stride;
        const std::size_t need_z8 = static_cast<std::size_t>(max_ket_batches) * az_stride;
        if (scr.axis_x8.size() < need_x8) scr.axis_x8.resize(need_x8);
        if (scr.axis_y8.size() < need_y8) scr.axis_y8.resize(need_y8);
        if (scr.axis_z8.size() < need_z8) scr.axis_z8.resize(need_z8);
    }
    if (max_batches4 > 0) {
        const std::size_t need_x = static_cast<std::size_t>(max_batches4) * ax_stride;
        const std::size_t need_y = static_cast<std::size_t>(max_batches4) * ay_stride;
        const std::size_t need_z = static_cast<std::size_t>(max_batches4) * az_stride;
        if (scr.axis_x.size() < need_x) scr.axis_x.resize(need_x);
        if (scr.axis_y.size() < need_y) scr.axis_y.resize(need_y);
        if (scr.axis_z.size() < need_z) scr.axis_z.resize(need_z);
    }

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];

        auto build_and_accumulate_batches = [&]<typename VecT>(
            VecT* ax_base, VecT* ay_base, VecT* az_base,
            int nbatches,
            const RysKetGroupParams<VecT>& gp,
            auto&& load_batch_tr_seed) noexcept {
            const VecT one_v(1.0);
            const VecT v_bp_half_inv(bp.half_inv);
            const VecT v_bp_m1[3] = {
                VecT(bp.minus_first[0]), VecT(bp.minus_first[1]), VecT(bp.minus_first[2])};
            const VecT v_bp_m2[3] = {
                VecT(bp.minus_second[0]), VecT(bp.minus_second[1]), VecT(bp.minus_second[2])};

            for (int b = 0; b < nbatches; ++b) {
                VecT v_tr, v_seed;
                load_batch_tr_seed(b, v_tr, v_seed);
                const VecT v_b00 = gp.ex41h * v_tr;
                const VecT v_b10 = rys_fnmadd_exact(gp.b10t, v_tr, gp.k_half_inv);
                const VecT v_bp01 = rys_fnmadd_exact(gp.bp01t, v_tr, v_bp_half_inv);

                VecT* ax_dst = ax_base + static_cast<std::size_t>(b) * ax_stride;
                VecT* ay_dst = ay_base + static_cast<std::size_t>(b) * ay_stride;
                VecT* az_dst = az_base + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    if constexpr (CdZeroX) {
                        build_direct_rys_axis_3idx_ket_vrr(
                            bplan.mmax, 0, kplan.nmax, one_v,
                            gp.c[0] * v_tr, gp.c[0] * v_tr,
                            rys_fnmadd_exact(gp.cp[0], v_tr, v_bp_m2[0]),
                            v_b10, v_b00, v_bp01, 0.0, ax_dst);
                    } else {
                        build_direct_rys_axis_3idx_ket_vrr(
                            bplan.mmax, lc, ld, one_v,
                            rys_fmadd_exact(gp.c[0], v_tr, gp.k_m1[0]),
                            rys_fmadd_exact(gp.c[0], v_tr, gp.k_m2[0]),
                            rys_fnmadd_exact(gp.cp[0], v_tr, v_bp_m2[0]),
                            v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    }
                    if constexpr (CoplanarY) {
                        build_direct_rys_axis_simd_ph_y_coplanar_seeded(
                            bplan.mmax, kplan.nmax, v_seed, v_b10, v_b00, v_bp01, ay_dst);
                    } else {
                        build_direct_rys_axis_simd_ph_y_seeded(
                            la, lb, lc, ld, v_seed,
                            rys_fmadd_exact(gp.c[1], v_tr, gp.k_m2[1]),
                            rys_fnmadd_exact(gp.cp[1], v_tr, v_bp_m2[1]),
                            v_b10, v_b00, v_bp01, ay_dst);
                    }
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one_v,
                        rys_fmadd_exact(gp.c[2], v_tr, gp.k_m1[2]),
                        rys_fmadd_exact(gp.c[2], v_tr, gp.k_m2[2]),
                        rys_fnmadd_exact(gp.cp[2], v_tr, v_bp_m1[2]),
                        rys_fnmadd_exact(gp.cp[2], v_tr, v_bp_m2[2]),
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    for (int ax = 0; ax < 3; ++ax) {
                        VecT* dst_ax = (ax == 0) ? ax_dst : ((ax == 1) ? ay_dst : az_dst);
                        build_direct_rys_axis_simd_seeded(
                            la, lb, lc, ld, (ax == 1) ? v_seed : one_v,
                            rys_fmadd_exact(gp.c[ax], v_tr, gp.k_m1[ax]),
                            rys_fmadd_exact(gp.c[ax], v_tr, gp.k_m2[ax]),
                            rys_fnmadd_exact(gp.cp[ax], v_tr, v_bp_m1[ax]),
                            rys_fnmadd_exact(gp.cp[ax], v_tr, v_bp_m2[ax]),
                            v_b10, v_b00, v_bp01, CD[ax], AB[ax], dst_ax);
                    }
                }
            }

            accumulate_2d_rys_batches<PhFrame, CoplanarY, VecT>(
                view, nbatches,
                ax_base, ax_stride, ay_base, ay_stride, az_base, az_stride, rep_acc);
        };

        int ikp0 = 0;
        for (; ikp0 + 8 <= n_ket_pairs; ikp0 += 8) {
            alignas(64) double t2_lane[8][2 * rys::N_RYS_MAX];
            alignas(64) double prefW_lane[8][2 * rys::N_RYS_MAX];
            RysKetGroupParams<Vec8d> gp8;
            prepare_rys_ket_group_n<false, 8>(
                bp, ket_pairs + ikp0, nroots, op, gp8, t2_lane, prefW_lane);

            build_and_accumulate_batches(
                scr.axis_x8.data(), scr.axis_y8.data(), scr.axis_z8.data(),
                max_ket_batches, gp8,
                [&](int b, Vec8d& v_tr, Vec8d& v_seed) noexcept {
                    v_tr = Vec8d::make(
                        t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b],
                        t2_lane[4][b], t2_lane[5][b], t2_lane[6][b], t2_lane[7][b]);
                    v_seed = Vec8d::make(
                        prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b],
                        prefW_lane[4][b], prefW_lane[5][b], prefW_lane[6][b], prefW_lane[7][b]);
                });
        }

        for (; ikp0 + kSimdW <= n_ket_pairs; ikp0 += kSimdW) {
            alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
            alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
            RysKetGroupParams<Simd> gp4;
            prepare_rys_ket_group_n<false, 4>(
                bp, ket_pairs + ikp0, nroots, op, gp4, t2_lane, prefW_lane);

            build_and_accumulate_batches(
                scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data(),
                max_ket_batches, gp4,
                [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                    v_tr = make_simd4(
                        t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                    v_seed = make_simd4(
                        prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
                });
        }

        for (int ikp = ikp0; ikp < n_ket_pairs; ++ikp) {
            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            RysKetGroupParams<Simd> gp1;
            const int nbatches = prepare_rys_ket_group1<false>(
                bp, ket_pairs[ikp], nroots, op, gp1, all_t2, all_prefW);

            build_and_accumulate_batches(
                scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data(),
                nbatches, gp1,
                [&](int b, Simd& v_tr, Simd& v_seed) noexcept {
                    v_tr = load_simd(all_t2 + 4 * b);
                    v_seed = load_simd(all_prefW + 4 * b);
                });
        }
    }
}

inline void expand_compact_rys_representatives(
    const BraRepPlan& bplan,
    const KetRepPlan& kplan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf) noexcept
{
    const bool cd_identity = (!kplan.cd_y_partitioned && kplan.nRepCD >= kplan.nCD);
    if (bplan.nRepAB >= bplan.nAB && cd_identity) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(bplan.nAB) * kplan.nCD * sizeof(double));
        }
        return;
    }
    if (cd_identity) {
        for (int ab = 0; ab < bplan.nAB; ++ab) {
            const int rab = bplan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * kplan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * kplan.nCD,
                static_cast<std::size_t>(kplan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < bplan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(bplan.rep_of_ab[static_cast<std::size_t>(ab)]) * kplan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * kplan.nCD;
        for (int cd = 0; cd < kplan.nCD; ++cd) {
            drow[cd] = srow[kplan.rep_of_cd[static_cast<std::size_t>(cd)]];
        }
    }
}

}  // namespace

void contract_rys_cart_from_pairs_full_direct(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ acc)
{
    if (la < 0 || la > kGeneralMaxL || lb < 0 || lb > kGeneralMaxL ||
        lc < 0 || lc > kGeneralMaxL || ld < 0 || ld > kGeneralMaxL ||
        ((la + lb + lc + ld) / 2 + 1) > rys::N_RYS_MAX) {
        throw am_limit_exceeded("libaoint: Direct Rys angular momentum out of supported range");
    }
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill_n(acc, n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_global(A, B, C, D);
    const bool ab_zero = (frame.AB[0] == 0.0 && frame.AB[1] == 0.0 && frame.AB[2] == 0.0);
    const bool cd_zero = (frame.CD[0] == 0.0 && frame.CD[1] == 0.0 && frame.CD[2] == 0.0);
    const BraRepPlan& bplan = get_bra_rep_plan(la, lb, ab_zero, ab_zero);
    const KetRepPlan& kplan = get_ket_rep_plan(lc, ld, cd_zero ? 2 : 0, cd_zero, ab_zero);
    const QuartetRepView view(bplan, kplan, /*ph_frame=*/false, /*cd_zero_x=*/false);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.AB, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.CD, scr.ket);

    const bool reduced =
        (bplan.nRepAB < bplan.nAB || kplan.nRepCD < kplan.nCD || kplan.cd_y_partitioned);
    const bool use_cart_scratch = (!reduced && n_out < n);
    double* rep_target = acc;
    if (reduced) {
        const std::size_t rep_sz = static_cast<std::size_t>(bplan.nRepAB) * kplan.nRepCD;
        if (scr.rep.size() < rep_sz) scr.rep.resize(rep_sz);
        std::memset(scr.rep.data(), 0, rep_sz * sizeof(double));
        rep_target = scr.rep.data();
    } else if (use_cart_scratch) {
        if (scr.rotated.size() < n) scr.rotated.resize(n);
        std::memset(scr.rotated.data(), 0, n * sizeof(double));
        rep_target = scr.rotated.data();
    } else {
        std::fill_n(acc, n, 0.0);
    }

    accumulate_direct_compact_hybrid<false>(
        la, lb, lc, ld, frame.AB, frame.CD,
        scr.bra.data(), n_bra_pairs,
        scr.ket.data(), n_ket_pairs,
        view, full_scale, erf_scale, omega, rep_target);

    const double* cart_src = rep_target;
    if (reduced) {
        if (n_out < n) {
            if (scr.rotated.size() < n) scr.rotated.resize(n);
            expand_compact_rys_representatives(bplan, kplan, rep_target, scr.rotated.data());
            cart_src = scr.rotated.data();
        } else {
            expand_compact_rys_representatives(bplan, kplan, rep_target, acc);
            cart_src = acc;
        }
    }
    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, cart_src, acc);
}

void contract_rys_cart_from_pairs_full_direct_ph_cyl(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    const RysPairWork* bra_pairs, int n_bra_pairs,
    const RysPairWork* ket_pairs, int n_ket_pairs,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ global_acc)
{
    if (la < 0 || la > kGeneralMaxL || lb < 0 || lb > kGeneralMaxL ||
        lc < 0 || lc > kGeneralMaxL || ld < 0 || ld > kGeneralMaxL ||
        ((la + lb + lc + ld) / 2 + 1) > rys::N_RYS_MAX) {
        throw am_limit_exceeded("libaoint: Direct Rys angular momentum out of supported range");
    }
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill_n(global_acc, n_out, 0.0);
        return;
    }

    DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_ab_z = std::abs(frame.AB[2]) <= 1.0e-12;
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    if (reduce_cd_y) frame.CD[1] = 0.0;
    if (reduce_cd_x) frame.CD[0] = 0.0;
    if (reduce_ab_z) frame.AB[2] = 0.0;
    if (reduce_cd_z) frame.CD[2] = 0.0;
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const bool cd_zero_x = (cd_reduce_mode == 2);

    const BraRepPlan& bplan = get_bra_rep_plan(la, lb, /*reduce_xy=*/true, reduce_ab_z);
    const KetRepPlan& kplan =
        get_ket_rep_plan(lc, ld, cd_reduce_mode, reduce_cd_z, /*ab_reduce_xy=*/true);
    const QuartetRepView view(bplan, kplan, /*ph_frame=*/true, cd_zero_x);

    const double b_ry = frame.ph.rot[1][0] * (B[0] - A[0]) +
                        frame.ph.rot[1][1] * (B[1] - A[1]) +
                        frame.ph.rot[1][2] * (B[2] - A[2]);
    const double d_ry = frame.ph.rot[1][0] * (D[0] - A[0]) +
                        frame.ph.rot[1][1] * (D[1] - A[1]) +
                        frame.ph.rot[1][2] * (D[2] - A[2]);
    const double y_scale = std::max(
        {1.0, std::abs(frame.ph.xyzik[0]), std::abs(frame.ph.xyzik[2]),
         std::abs(frame.ph.rij), std::abs(frame.ph.rkl)});
    const bool coplanar_y =
        reduce_cd_y &&
        (std::max({std::abs(b_ry), std::abs(frame.ph.xyzik[1]), std::abs(d_ry)}) <=
         1.0e-14 * y_scale);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.AB, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.CD, scr.ket);

    const std::size_t rep_sz = static_cast<std::size_t>(bplan.nRepAB) * kplan.nRepCD;
    if (scr.rep.size() < rep_sz) scr.rep.resize(rep_sz);
    std::memset(scr.rep.data(), 0, rep_sz * sizeof(double));
    if (coplanar_y) {
        if (cd_zero_x) {
            accumulate_direct_compact_hybrid<true, true, true>(
                la, lb, lc, ld, frame.AB, frame.CD,
                scr.bra.data(), n_bra_pairs, scr.ket.data(), n_ket_pairs,
                view, full_scale, erf_scale, omega, scr.rep.data());
        } else {
            accumulate_direct_compact_hybrid<true, true, false>(
                la, lb, lc, ld, frame.AB, frame.CD,
                scr.bra.data(), n_bra_pairs, scr.ket.data(), n_ket_pairs,
                view, full_scale, erf_scale, omega, scr.rep.data());
        }
    } else if (cd_zero_x) {
        accumulate_direct_compact_hybrid<true, false, true>(
            la, lb, lc, ld, frame.AB, frame.CD,
            scr.bra.data(), n_bra_pairs, scr.ket.data(), n_ket_pairs,
            view, full_scale, erf_scale, omega, scr.rep.data());
    } else {
        accumulate_direct_compact_hybrid<true, false, false>(
            la, lb, lc, ld, frame.AB, frame.CD,
            scr.bra.data(), n_bra_pairs, scr.ket.data(), n_ket_pairs,
            view, full_scale, erf_scale, omega, scr.rep.data());
    }

    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, bplan, kplan, reduce_ab_z, cd_reduce_mode, reduce_cd_z,
            modes, prescale, scr.rep.data(), scr, global_acc);
        return;
    }

    if (scr.rotated.size() < n) scr.rotated.resize(n);
    expand_compact_rys_representatives(bplan, kplan, scr.rep.data(), scr.rotated.data());
    apply_ph_transform_to_modes(
        frame.ph.rot, {la, lb, lc, ld}, modes, prescale, scr.rotated.data(), global_acc);
}

bool compute_df_3center_aux_batch_d0(
    const QuartetConfig& config,
    const md_eri::Shell* const* aux_shells,
    int n_aux,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* const* out_ptrs)
{
    if (n_aux < 2 || n_aux > 4 || config.kernel != nullptr || aux_shells == nullptr) {
        return false;
    }
    const int lP = aux_shells[0]->l;
    if (lP < 0 || lP > kGeneralMaxL ||
        s_obs1.l < 0 || s_obs1.l > kGeneralMaxL ||
        s_obs2.l < 0 || s_obs2.l > kGeneralMaxL) {
        return false;
    }
    const int qmax = std::max({lP, s_obs1.l, s_obs2.l});
    const int lsum = lP + s_obs1.l + s_obs2.l;
    if (qmax <= 3 && lsum <= 6) return false;

    const std::size_t max_ket_prims =
        s_obs1.primitives.size() * s_obs2.primitives.size();
    if (max_ket_prims > 4u && (n_aux < 4 || max_ket_prims >= 8u)) return false;

    const int nroots = lsum / 2 + 1;
    if (nroots <= 0 || nroots > rys::N_RYS_MAX) return false;

    const auto& p_center = aux_shells[0]->center;
    for (int m = 0; m < n_aux; ++m) {
        const md_eri::Shell* sh = aux_shells[m];
        if (sh == nullptr || sh->l != lP || sh->primitives.size() != 1u ||
            sh->center != p_center || out_ptrs[m] == nullptr) {
            return false;
        }
    }

    const int dimP = axis_output_dim(lP, mode_P);
    const int dim1 = axis_output_dim(s_obs1.l, mode_obs1);
    const int dim2 = axis_output_dim(s_obs2.l, mode_obs2);
    const std::size_t dim12 = static_cast<std::size_t>(dim1) * dim2;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dim12;

    const NormalizedRshOp rsh = NormalizedRshOp::from_config(config);
    const int total_roots = (rsh.has_full ? nroots : 0) + (rsh.has_lr ? nroots : 0);
    if (total_roots == 0) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }

    alignas(32) double alpha_P[4]{1.0, 1.0, 1.0, 1.0};
    alignas(32) double half_inv_P[4]{0.5, 0.5, 0.5, 0.5};
    alignas(32) double pref_P[4]{0.0, 0.0, 0.0, 0.0};
    bool any_aux = false;
    for (int m = 0; m < n_aux; ++m) {
        const md_eri::Shell& sh = *aux_shells[m];
        const auto& pr = sh.primitives[0];
        if (pr.exponent > 0.0 && std::abs(pr.coefficient) >= config.precision) {
            const double inv_z =
                (sh.single_prim_inv_exp > 0.0) ? sh.single_prim_inv_exp : (1.0 / pr.exponent);
            alpha_P[m] = pr.exponent;
            half_inv_P[m] = 0.5 * inv_z;
            pref_P[m] = pr.coefficient * inv_z;
            any_aux = true;
        }
    }
    if (!any_aux) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }
    for (int m = n_aux; m < 4; ++m) {
        alpha_P[m] = alpha_P[0];
        half_inv_P[m] = half_inv_P[0];
        pref_P[m] = 0.0;
    }

    const bool swap_cd = (s_obs2.l == 0 && s_obs1.l > 0);
    const md_eri::Shell& s3 = swap_cd ? s_obs2 : s_obs1;
    const md_eri::Shell& s4 = swap_cd ? s_obs1 : s_obs2;
    const ShellAxisMode mode3 = swap_cd ? mode_obs2 : mode_obs1;
    const ShellAxisMode mode4 = swap_cd ? mode_obs1 : mode_obs2;
    const int lc = s3.l, ld = s4.l;

    rys_pool_cache().begin();
    const std::span<const RysPairWork> ket_pairs = rys_pool(s3, s4, config.precision);
    if (ket_pairs.empty()) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }
    const int n_ket = static_cast<int>(ket_pairs.size());

    DirectRysFrame frame = prepare_direct_frame_ph(
        p_center.data(), p_center.data(), s3.center.data(), s4.center.data());
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = 0.0;
    if (reduce_cd_y) frame.CD[1] = 0.0;
    if (reduce_cd_x) frame.CD[0] = 0.0;
    if (reduce_cd_z) frame.CD[2] = 0.0;
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const bool cd_zero_x = (cd_reduce_mode == 2);

    const BraRepPlan& bplan = get_bra_rep_plan(0, lP, /*reduce_xy=*/true, /*reduce_z=*/true);
    const KetRepPlan& kplan =
        get_ket_rep_plan(lc, ld, cd_reduce_mode, reduce_cd_z, /*ab_reduce_xy=*/true);
    const QuartetRepView view(bplan, kplan, /*ph_frame=*/true, cd_zero_x);

    const double d_ry = frame.ph.rot[1][0] * (s4.center[0] - p_center[0]) +
                        frame.ph.rot[1][1] * (s4.center[1] - p_center[1]) +
                        frame.ph.rot[1][2] * (s4.center[2] - p_center[2]);
    const double y_scale = std::max(
        {1.0, std::abs(frame.ph.xyzik[0]), std::abs(frame.ph.xyzik[2]), std::abs(frame.ph.rkl)});
    const bool coplanar_y =
        reduce_cd_y &&
        (std::max(std::abs(frame.ph.xyzik[1]), std::abs(d_ry)) <= 1.0e-14 * y_scale);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, ket_pairs.data(), n_ket, frame.CD, scr.ket);

    const int nRepAB = bplan.nRepAB;
    const int nRepCD = kplan.nRepCD;
    const std::size_t rep_sz = static_cast<std::size_t>(nRepAB) * nRepCD;
    if (scr.rep_v.size() < rep_sz) scr.rep_v.resize(rep_sz);
    for (std::size_t idx = 0; idx < rep_sz; ++idx) scr.rep_v[idx] = Simd(0.0);

    const std::size_t full_axis_size =
        static_cast<std::size_t>(ld + 1) * (lc + 1) * (lP + 1);
    const std::size_t ax_stride =
        cd_zero_x ? static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1) : full_axis_size;
    const std::size_t ay_stride =
        static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1);
    const std::size_t az_stride = full_axis_size;

    const std::size_t need_x = static_cast<std::size_t>(total_roots) * ax_stride;
    const std::size_t need_y = static_cast<std::size_t>(total_roots) * ay_stride;
    const std::size_t need_z = static_cast<std::size_t>(total_roots) * az_stride;
    if (scr.axis_x.size() < need_x) scr.axis_x.resize(need_x);
    if (scr.axis_y.size() < need_y) scr.axis_y.resize(need_y);
    if (scr.axis_z.size() < need_z) scr.axis_z.resize(need_z);

    const Simd one(1.0);
    const Simd v_bp_half_inv = load_simd(half_inv_P);

    const unsigned char* __restrict__ b_yodd = bplan.bra_y_odd.data();
    const unsigned short* __restrict__ bx_arr = bplan.bra_xsum.data();
    const unsigned short* __restrict__ by_arr = bplan.bra_ysum.data();
    const unsigned short* __restrict__ bz_arr = bplan.bra_z.data();
    const unsigned short* __restrict__ kx_arr = view.ket_x_off;
    const unsigned short* __restrict__ ky_arr = view.ket_y_off;
    const unsigned short* __restrict__ kz_arr = view.ket_z_off;

    for (int ikp = 0; ikp < n_ket; ++ikp) {
        const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
        const double pqx = -kp.center[0];
        const double pqy = -kp.center[1];
        const double pqz = -kp.center[2];
        const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

        alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
        alignas(32) double ex41h_lane[4], b10t_lane[4], bp01t_lane[4];
        alignas(32) double cx_lane[4], cy_lane[4], cz_lane[4];
        alignas(32) double cpx_lane[4], cpy_lane[4], cpz_lane[4];

        for (int lane = 0; lane < 4; ++lane) {
            const double aP = alpha_P[lane];
            const double ex41 = 1.0 / (aP + kp.zeta);
            const double rho = aP * kp.zeta * ex41;
            const double base_pref =
                (lane < n_aux && pref_P[lane] != 0.0)
                    ? (kTwoPi52 * pref_P[lane] * kp.pref * std::sqrt(ex41))
                    : 0.0;
            fill_rys_rsh_roots(
                nroots, rho * d2, rho, base_pref, rsh, t2_lane[lane], prefW_lane[lane]);

            ex41h_lane[lane] = 0.5 * ex41;
            b10t_lane[lane] = aP * kp.half_inv * ex41;
            bp01t_lane[lane] = kp.zeta * half_inv_P[lane] * ex41;
            cx_lane[lane] = aP * pqx * ex41;
            cy_lane[lane] = aP * pqy * ex41;
            cz_lane[lane] = aP * pqz * ex41;
            cpx_lane[lane] = kp.zeta * pqx * ex41;
            cpy_lane[lane] = kp.zeta * pqy * ex41;
            cpz_lane[lane] = kp.zeta * pqz * ex41;
        }

        const Simd v_ex41h = load_simd(ex41h_lane);
        const Simd v_k_half_inv(kp.half_inv);
        const Simd v_b10t = load_simd(b10t_lane);
        const Simd v_bp01t = load_simd(bp01t_lane);
        const Simd v_cx = load_simd(cx_lane);
        const Simd v_cy = load_simd(cy_lane);
        const Simd v_cz = load_simd(cz_lane);
        const Simd v_mcpx = -load_simd(cpx_lane);
        const Simd v_mcpy = -load_simd(cpy_lane);
        const Simd v_mcpz = -load_simd(cpz_lane);
        const Simd v_k_m1x(kp.minus_first[0]);
        const Simd v_k_m2x(kp.minus_second[0]);
        const Simd v_k_m2y(kp.minus_second[1]);
        const Simd v_k_m1z(kp.minus_first[2]);
        const Simd v_k_m2z(kp.minus_second[2]);

        for (int r = 0; r < total_roots; ++r) {
            const Simd v_tr = make_simd4(
                t2_lane[0][r], t2_lane[1][r], t2_lane[2][r], t2_lane[3][r]);
            const Simd v_seed = make_simd4(
                prefW_lane[0][r], prefW_lane[1][r], prefW_lane[2][r], prefW_lane[3][r]);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = rys_fnmadd_exact(v_b10t, v_tr, v_k_half_inv);
            const Simd v_bp01 = rys_fnmadd_exact(v_bp01t, v_tr, v_bp_half_inv);

            Simd* ax_dst = scr.axis_x.data() + static_cast<std::size_t>(r) * ax_stride;
            Simd* ay_dst = scr.axis_y.data() + static_cast<std::size_t>(r) * ay_stride;
            Simd* az_dst = scr.axis_z.data() + static_cast<std::size_t>(r) * az_stride;

            if (cd_zero_x) {
                build_direct_rys_axis_3idx_ket_vrr(
                    bplan.mmax, 0, kplan.nmax, one,
                    v_cx * v_tr, v_cx * v_tr, v_mcpx * v_tr,
                    v_b10, v_b00, v_bp01, 0.0, ax_dst);
            } else {
                build_direct_rys_axis_3idx_ket_vrr(
                    bplan.mmax, lc, ld, one,
                    rys_fmadd_exact(v_cx, v_tr, v_k_m1x),
                    rys_fmadd_exact(v_cx, v_tr, v_k_m2x),
                    v_mcpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], ax_dst);
            }
            if (coplanar_y) {
                build_direct_rys_axis_simd_ph_y_coplanar_seeded(
                    bplan.mmax, kplan.nmax, v_seed, v_b10, v_b00, v_bp01, ay_dst);
            } else {
                build_direct_rys_axis_simd_ph_y_seeded(
                    0, lP, lc, ld, v_seed,
                    rys_fmadd_exact(v_cy, v_tr, v_k_m2y),
                    v_mcpy * v_tr,
                    v_b10, v_b00, v_bp01, ay_dst);
            }
            build_direct_rys_axis_3idx_ket_vrr(
                lP, lc, ld, one,
                rys_fmadd_exact(v_cz, v_tr, v_k_m1z),
                rys_fmadd_exact(v_cz, v_tr, v_k_m2z),
                v_mcpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], az_dst);
        }

        constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
        const Simd* ax_b[kMaxBatches];
        const Simd* ay_b[kMaxBatches];
        const Simd* az_b[kMaxBatches];
        for (int rab = 0; rab < nRepAB; ++rab) {
            int rcd_begin = 0;
            int rcd_end = nRepCD;
            if (coplanar_y) {
                if (b_yodd[rab] == 0u) rcd_end = kplan.nRepCD_even_y;
                else rcd_begin = kplan.nRepCD_even_y;
                if (rcd_begin >= rcd_end) continue;
            }
            const std::size_t bx = bx_arr[rab];
            const std::size_t by = by_arr[rab];
            const std::size_t bz = bz_arr[rab];
            for (int r = 0; r < total_roots; ++r) {
                ax_b[r] = scr.axis_x.data() + static_cast<std::size_t>(r) * ax_stride + bx;
                ay_b[r] = scr.axis_y.data() + static_cast<std::size_t>(r) * ay_stride + by;
                az_b[r] = scr.axis_z.data() + static_cast<std::size_t>(r) * az_stride + bz;
            }
            Simd* __restrict__ vrow = scr.rep_v.data() + static_cast<std::size_t>(rab) * nRepCD;
            for (int rcd = rcd_begin; rcd < rcd_end; ++rcd) {
                const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
                Simd s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
                for (int r = 1; r < total_roots; ++r) {
                    s += ax_b[r][kx] * ay_b[r][ky] * az_b[r][kz];
                }
                vrow[rcd] += s;
            }
        }
    }

    if (scr.rep.size() < static_cast<std::size_t>(n_aux) * rep_sz) {
        scr.rep.resize(static_cast<std::size_t>(n_aux) * rep_sz);
    }
    for (std::size_t idx = 0; idx < rep_sz; ++idx) {
        alignas(32) double lanes[4];
        scr.rep_v[idx].store(lanes);
        for (int m = 0; m < n_aux; ++m) {
            scr.rep[static_cast<std::size_t>(m) * rep_sz + idx] = lanes[m];
        }
    }

    const std::array<ShellAxisMode, 4> modes{
        ShellAxisMode::uniform_cartesian, mode_P, mode3, mode4};
    bool contiguous_bra_out = p_on_bra;
    if (contiguous_bra_out) {
        for (int m = 1; m < n_aux; ++m) {
            if (out_ptrs[m] != out_ptrs[0] + static_cast<std::size_t>(m) * out_size) {
                contiguous_bra_out = false;
                break;
            }
        }
    }

    double* batch_target = nullptr;
    if (contiguous_bra_out) {
        batch_target = out_ptrs[0];
    } else {
        const std::size_t tot_out = static_cast<std::size_t>(n_aux) * out_size;
        if (scr.batch_out.size() < tot_out) scr.batch_out.resize(tot_out);
        batch_target = scr.batch_out.data();
    }

    if (modes_all_pure_so3(0, lP, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, bplan, kplan, /*reduce_ab_z=*/true, cd_reduce_mode, reduce_cd_z,
            modes, config.prescale, scr.rep.data(), scr, batch_target, n_aux);
    } else {
        const std::size_t n_cart =
            static_cast<std::size_t>(bplan.nAB) * static_cast<std::size_t>(kplan.nCD);
        if (scr.rotated.size() < static_cast<std::size_t>(n_aux) * n_cart) {
            scr.rotated.resize(static_cast<std::size_t>(n_aux) * n_cart);
        }
        for (int m = 0; m < n_aux; ++m) {
            expand_compact_rys_representatives(
                bplan, kplan,
                scr.rep.data() + static_cast<std::size_t>(m) * rep_sz,
                scr.rotated.data() + static_cast<std::size_t>(m) * n_cart);
        }
        apply_ph_transform_batch_to_modes(
            frame.ph.rot, {0, lP, lc, ld}, modes, n_aux, config.prescale,
            scr.rotated.data(), batch_target);
    }

    if (contiguous_bra_out) return true;

    for (int m = 0; m < n_aux; ++m) {
        const double* __restrict__ src_m =
            batch_target + static_cast<std::size_t>(m) * out_size;
        double* __restrict__ dst_m = out_ptrs[m];
        if (p_on_bra) {
            std::memcpy(dst_m, src_m, out_size * sizeof(double));
        } else {
            for (std::size_t ij = 0; ij < dim12; ++ij) {
                double* __restrict__ drow = dst_m + ij * static_cast<std::size_t>(dimP);
                for (int rp = 0; rp < dimP; ++rp) {
                    drow[rp] = src_m[static_cast<std::size_t>(rp) * dim12 + ij];
                }
            }
        }
    }
    return true;
}

}  // namespace libaoint::engine
