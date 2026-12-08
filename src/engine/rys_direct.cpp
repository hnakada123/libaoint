// SPDX-License-Identifier: Apache-2.0
//
// Direct Rys quadrature backend for undifferentiated ERIs:
//   - Global Direct Rys (with compact 2D representative reduction)
//   - Pople-Hehre Cylindrical Direct Rys + sparse CYL->pure projection + SO(3) Wigner-D

#include "rys_direct.hpp"
#include "rys_direct_internal.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"
#include "wigner_so3.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <mutex>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace detail {

DirectRysScratch& direct_rys_scratch()
{
    static thread_local DirectRysScratch s;
    return s;
}

}  // namespace detail

namespace {

using detail::DirectRysFrame;
using detail::DirectRysPreparedPair;
using detail::DirectRysScratch;
using detail::build_direct_rys_axis_simd_seeded;
using detail::cart_component;
using detail::direct_rys_scratch;
using detail::fill_rys_rsh_root_batches;
using detail::fill_rys_rsh_roots;
using detail::hadd4_vec4_add;
using detail::prepare_direct_frame_global;
using detail::prepare_direct_pairs_in_frame;

constexpr int kQuartetLBase = md_eri::kMaxAngularMomentum + 1;
constexpr int kQuartetTypeCount =
    kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase;

inline int quartet_l_index(int la, int lb, int lc, int ld) noexcept
{
    return ((la * kQuartetLBase + lb) * kQuartetLBase + lc) * kQuartetLBase + ld;
}

// Compact 2D (r_ab, r_cd) representative plan (~2-4 KB total, L1D-cache resident).
struct CompactDirectRysPlan {
    int la = 0, lb = 0, lc = 0, ld = 0;
    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    int mmax = 0, nmax = 0;
    int nRepAB = 0;
    int nRepCD = 0;
    std::vector<int> rep_of_ab;            // size nAB -> r_ab in [0, nRepAB)
    std::vector<int> rep_of_cd;            // size nCD -> r_cd in [0, nRepCD)
    std::vector<unsigned short> bra_x;     // global X: cb.lx * (la + 1) + ca.lx
    std::vector<unsigned short> bra_xsum;  // PH X:     ca.lx + cb.lx
    std::vector<unsigned short> bra_y;     // global Y: cb.ly * (la + 1) + ca.ly
    std::vector<unsigned short> bra_ysum;  // PH Y:     ca.ly + cb.ly
    std::vector<unsigned short> bra_z;     // Z:        cb.lz * (la + 1) + ca.lz
    std::vector<unsigned short> ket_x;     // global X: (cd.lx * (lc + 1) + cc.lx) * ab_stride
    std::vector<unsigned short> ket_ph_x;  // PH X:     (cd.lx * (lc + 1) + cc.lx) * (mmax + 1)
    std::vector<unsigned short> ket_y;     // global Y: (cd.ly * (lc + 1) + cc.ly) * ab_stride
    std::vector<unsigned short> ket_ph_y;  // PH Y:     (cc.ly + cd.ly) * (mmax + 1)
    std::vector<unsigned short> ket_z;     // Z:        (cd.lz * (lc + 1) + cc.lz) * ab_stride
};

CompactDirectRysPlan build_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    CompactDirectRysPlan plan;
    plan.la = la;
    plan.lb = lb;
    plan.lc = lc;
    plan.ld = ld;
    plan.na = ncart(la);
    plan.nb = ncart(lb);
    plan.nc = ncart(lc);
    plan.nd = ncart(ld);
    plan.nAB = plan.na * plan.nb;
    plan.nCD = plan.nc * plan.nd;
    plan.mmax = la + lb;
    plan.nmax = lc + ld;
    plan.rep_of_ab.resize(static_cast<std::size_t>(plan.nAB));
    plan.rep_of_cd.resize(static_cast<std::size_t>(plan.nCD));

    auto pack_key = [](std::initializer_list<int> vals) {
        unsigned long long key = 0;
        for (int v : vals) key = key * 16ull + static_cast<unsigned long long>(v);
        return key;
    };
    auto find_or_add_rep_idx = [](std::vector<unsigned long long>& keys, unsigned long long key) {
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == key) return static_cast<int>(i);
        }
        const int idx = static_cast<int>(keys.size());
        keys.push_back(key);
        return idx;
    };

    std::vector<int> rep_ab_list;
    if (ab_reduce_xy || ab_reduce_z) {
        std::vector<unsigned long long> ab_keys;
        ab_keys.reserve(static_cast<std::size_t>(plan.nAB));
        for (int ia = 0; ia < plan.na; ++ia) {
            for (int ib = 0; ib < plan.nb; ++ib) {
                const int ab = ia * plan.nb + ib;
                const auto& ca = cart_component(la, ia);
                const auto& cb = cart_component(lb, ib);
                const int x0 = ab_reduce_xy ? (ca.lx + cb.lx) : ca.lx;
                const int x1 = ab_reduce_xy ? 0 : cb.lx;
                const int y0 = ab_reduce_xy ? (ca.ly + cb.ly) : ca.ly;
                const int y1 = ab_reduce_xy ? 0 : cb.ly;
                const int z0 = ab_reduce_z ? (ca.lz + cb.lz) : ca.lz;
                const int z1 = ab_reduce_z ? 0 : cb.lz;
                const int r_idx = find_or_add_rep_idx(ab_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepAB) {
                    rep_ab_list.push_back(ab);
                    ++plan.nRepAB;
                }
                plan.rep_of_ab[static_cast<std::size_t>(ab)] = r_idx;
            }
        }
    } else {
        plan.nRepAB = plan.nAB;
        rep_ab_list.resize(static_cast<std::size_t>(plan.nAB));
        for (int ab = 0; ab < plan.nAB; ++ab) {
            plan.rep_of_ab[static_cast<std::size_t>(ab)] = ab;
            rep_ab_list[static_cast<std::size_t>(ab)] = ab;
        }
    }

    std::vector<int> rep_cd_list;
    if (cd_reduce_mode != 0 || cd_reduce_z) {
        std::vector<unsigned long long> cd_keys;
        cd_keys.reserve(static_cast<std::size_t>(plan.nCD));
        for (int ic = 0; ic < plan.nc; ++ic) {
            for (int id = 0; id < plan.nd; ++id) {
                const int cd = ic * plan.nd + id;
                const auto& cc = cart_component(lc, ic);
                const auto& cdv = cart_component(ld, id);
                const int x0 = (cd_reduce_mode == 2) ? (cc.lx + cdv.lx) : cc.lx;
                const int x1 = (cd_reduce_mode == 2) ? 0 : cdv.lx;
                const int y0 = (cd_reduce_mode != 0) ? (cc.ly + cdv.ly) : cc.ly;
                const int y1 = (cd_reduce_mode != 0) ? 0 : cdv.ly;
                const int z0 = cd_reduce_z ? (cc.lz + cdv.lz) : cc.lz;
                const int z1 = cd_reduce_z ? 0 : cdv.lz;
                const int r_idx = find_or_add_rep_idx(cd_keys, pack_key({x0, x1, y0, y1, z0, z1}));
                if (r_idx == plan.nRepCD) {
                    rep_cd_list.push_back(cd);
                    ++plan.nRepCD;
                }
                plan.rep_of_cd[static_cast<std::size_t>(cd)] = r_idx;
            }
        }
    } else {
        plan.nRepCD = plan.nCD;
        rep_cd_list.resize(static_cast<std::size_t>(plan.nCD));
        for (int cd = 0; cd < plan.nCD; ++cd) {
            plan.rep_of_cd[static_cast<std::size_t>(cd)] = cd;
            rep_cd_list[static_cast<std::size_t>(cd)] = cd;
        }
    }

    const int ab_stride = (plan.mmax + 1) * (la + 1);
    const int ph_stride = (plan.mmax + 1);

    plan.bra_x.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_xsum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_y.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_ysum.resize(static_cast<std::size_t>(plan.nRepAB));
    plan.bra_z.resize(static_cast<std::size_t>(plan.nRepAB));
    for (int r = 0; r < plan.nRepAB; ++r) {
        const int ab = rep_ab_list[static_cast<std::size_t>(r)];
        const auto& ca = cart_component(la, ab / plan.nb);
        const auto& cb = cart_component(lb, ab % plan.nb);
        const auto rs = static_cast<std::size_t>(r);
        plan.bra_x[rs] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
        plan.bra_xsum[rs] = static_cast<unsigned short>(ca.lx + cb.lx);
        plan.bra_y[rs] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
        plan.bra_ysum[rs] = static_cast<unsigned short>(ca.ly + cb.ly);
        plan.bra_z[rs] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
    }

    plan.ket_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_x.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_ph_y.resize(static_cast<std::size_t>(plan.nRepCD));
    plan.ket_z.resize(static_cast<std::size_t>(plan.nRepCD));
    for (int rcd = 0; rcd < plan.nRepCD; ++rcd) {
        const int cd = rep_cd_list[static_cast<std::size_t>(rcd)];
        const auto& cc = cart_component(lc, cd / plan.nd);
        const auto& cdv = cart_component(ld, cd % plan.nd);
        const auto rcds = static_cast<std::size_t>(rcd);
        const int kx = cdv.lx * (lc + 1) + cc.lx;
        const int ky = cdv.ly * (lc + 1) + cc.ly;
        const int kz = cdv.lz * (lc + 1) + cc.lz;
        plan.ket_x[rcds] = static_cast<unsigned short>(kx * ab_stride);
        plan.ket_ph_x[rcds] = static_cast<unsigned short>(kx * ph_stride);
        plan.ket_y[rcds] = static_cast<unsigned short>(ky * ab_stride);
        plan.ket_ph_y[rcds] = static_cast<unsigned short>((cc.ly + cdv.ly) * ph_stride);
        plan.ket_z[rcds] = static_cast<unsigned short>(kz * ab_stride);
    }
    return plan;
}

const CompactDirectRysPlan& get_compact_direct_rys_plan(
    int la, int lb, int lc, int ld,
    bool ab_reduce_xy,
    int cd_reduce_mode,
    bool ab_reduce_z,
    bool cd_reduce_z)
{
    constexpr int kVariants = 2 * 3 * 2 * 2;
    constexpr std::size_t kSlots =
        static_cast<std::size_t>(kVariants) * kQuartetTypeCount;
    struct CompactPlanCache {
        std::array<std::atomic<const CompactDirectRysPlan*>, kSlots> ptrs{};
        std::mutex mu;
        std::deque<CompactDirectRysPlan> storage;
    };
    static CompactPlanCache cache;

    if (cd_reduce_mode < 0) cd_reduce_mode = 0;
    if (cd_reduce_mode > 2) cd_reduce_mode = 2;
    const int variant =
        (ab_reduce_xy ? 1 : 0) +
        2 * (cd_reduce_mode + 3 * ((ab_reduce_z ? 1 : 0) + 2 * (cd_reduce_z ? 1 : 0)));
    const std::size_t pos =
        static_cast<std::size_t>(variant * kQuartetTypeCount + quartet_l_index(la, lb, lc, ld));

    const CompactDirectRysPlan* p = cache.ptrs[pos].load(std::memory_order_acquire);
    if (p != nullptr) [[likely]] return *p;

    std::lock_guard<std::mutex> lock(cache.mu);
    p = cache.ptrs[pos].load(std::memory_order_relaxed);
    if (p == nullptr) {
        cache.storage.push_back(build_compact_direct_rys_plan(
            la, lb, lc, ld, ab_reduce_xy, cd_reduce_mode, ab_reduce_z, cd_reduce_z));
        p = &cache.storage.back();
        cache.ptrs[pos].store(p, std::memory_order_release);
    }
    return *p;
}

// Sparse CSR contraction table from Bra CYL representatives -> rotated solid harmonics.
struct BraCylEntry {
    int rep_ab;
    double coef;
};

struct BraCylTable {
    int np_ab = 0;
    int n_rep_ab = 0;
    std::vector<BraCylEntry> entries;
    std::vector<int> row_ptr;
};

const BraCylTable& get_bra_cyl_table(int la, int lb, bool reduce_ab_z)
{
    constexpr int kLBase = kMaxPureSo3L + 1;
    constexpr int kCount = 2 * kLBase * kLBase;
    static std::array<BraCylTable, kCount> cache{};
    static std::array<std::once_flag, kCount> once{};
    const std::size_t idx =
        static_cast<std::size_t>(((reduce_ab_z ? 1 : 0) * kLBase + la) * kLBase + lb);
    std::call_once(once[idx], [&] {
        BraCylTable tbl;
        const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
            la, lb, 0, 0, /*ab_reduce_xy=*/true, /*cd_reduce_mode=*/0, reduce_ab_z, false);
        const int na = ncart(la), nb = ncart(lb);
        const int np_a = 2 * la + 1, np_b = 2 * lb + 1;
        const int np_ab = np_a * np_b;
        const int nRep = plan.nRepAB;
        tbl.np_ab = np_ab;
        tbl.n_rep_ab = nRep;
        tbl.row_ptr.assign(static_cast<std::size_t>(np_ab + 1), 0);

        static const double kOne = 1.0;
        const auto& ftab = fused_transform_tables();
        const double* Ca =
            (la == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(la)].data();
        const double* Cb =
            (lb == 0) ? &kOne : ftab.dense_std[static_cast<std::size_t>(lb)].data();

        std::vector<double> row_acc(static_cast<std::size_t>(nRep), 0.0);
        for (int ma = 0; ma < np_a; ++ma) {
            for (int mb = 0; mb < np_b; ++mb) {
                const int pab = ma * np_b + mb;
                std::fill(row_acc.begin(), row_acc.end(), 0.0);
                for (int ia = 0; ia < na; ++ia) {
                    const double ca = Ca[static_cast<std::size_t>(ma * na + ia)];
                    if (ca == 0.0) continue;
                    for (int ib = 0; ib < nb; ++ib) {
                        const double cb = Cb[static_cast<std::size_t>(mb * nb + ib)];
                        if (cb == 0.0) continue;
                        const int rep = plan.rep_of_ab[static_cast<std::size_t>(ia * nb + ib)];
                        row_acc[static_cast<std::size_t>(rep)] += ca * cb;
                    }
                }
                for (int r = 0; r < nRep; ++r) {
                    const double v = row_acc[static_cast<std::size_t>(r)];
                    if (std::abs(v) > 1.0e-15) {
                        tbl.entries.push_back({r, v});
                    }
                }
                tbl.row_ptr[static_cast<std::size_t>(pab + 1)] =
                    static_cast<int>(tbl.entries.size());
            }
        }
        cache[idx] = std::move(tbl);
    });
    return cache[idx];
}

// Project PH-CYL representative buffer directly into rotated solid harmonics
// and finish with Pinchon-Hoggan SO(3) Wigner-D rotation into the global frame.
void finalize_cyl_via_so3_wigner(
    const PhRotation& ph,
    const CompactDirectRysPlan& plan,
    bool reduce_ab_z,
    const std::array<ShellAxisMode, 4>& modes,
    double prescale,
    const double* __restrict__ rep_buf,
    DirectRysScratch& scr,
    double* __restrict__ global_acc)
{
    const int la = plan.la, lb = plan.lb, lc = plan.lc, ld = plan.ld;
    const int nc_c = plan.nc;
    const int nCD = plan.nCD;
    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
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
    ensure_d(rot_pure, static_cast<std::size_t>(np_ab) * np_cd);

    // 1. Project ket representatives -> ket rotated solid harmonics [nRepAB x np_cd].
    const double* ket_ptr = rep_buf;
    if (nRepCD == nCD) {
        if (lc == 0 && ld == 0) {
            ket_ptr = rep_buf;
        } else if (ld == 0) {
            ensure_d(k2, static_cast<std::size_t>(nRepAB) * np_c);
            project_axis_sparse_cart2pure(lc, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else if (lc == 0) {
            ensure_d(k2, static_cast<std::size_t>(nRepAB) * np_d);
            project_axis_sparse_cart2pure(ld, rep_buf, k2.data(), nRepAB, 1);
            ket_ptr = k2.data();
        } else {
            ensure_d(k1, static_cast<std::size_t>(nRepAB) * nc_c * np_d);
            ensure_d(k2, static_cast<std::size_t>(nRepAB) * np_cd);
            project_axis_sparse_cart2pure(ld, rep_buf, k1.data(), nRepAB * nc_c, 1);
            project_axis_sparse_cart2pure(lc, k1.data(), k2.data(), nRepAB, np_d);
            ket_ptr = k2.data();
        }
    } else {
        ensure_d(k2, static_cast<std::size_t>(nRepAB) * np_cd);
        double cd_cart[28 * 28];
        double cd_tmp[28 * 13];
        for (int rab = 0; rab < nRepAB; ++rab) {
            const double* srow = rep_buf + static_cast<std::size_t>(rab) * nRepCD;
            for (int cd = 0; cd < nCD; ++cd) {
                cd_cart[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
            }
            double* drow = k2.data() + static_cast<std::size_t>(rab) * np_cd;
            if (lc == 0 && ld == 0) {
                drow[0] = cd_cart[0];
            } else if (ld == 0) {
                project_axis_sparse_cart2pure(lc, cd_cart, drow, 1, 1);
            } else if (lc == 0) {
                project_axis_sparse_cart2pure(ld, cd_cart, drow, 1, 1);
            } else {
                project_axis_sparse_cart2pure(ld, cd_cart, cd_tmp, nc_c, 1);
                project_axis_sparse_cart2pure(lc, cd_tmp, drow, 1, np_d);
            }
        }
        ket_ptr = k2.data();
    }

    // 2. CSR-grouped Bra CYL -> (m_a, m_b) contraction into rot_pure [np_ab x np_cd].
    const BraCylTable& btab = get_bra_cyl_table(la, lb, reduce_ab_z);
    const auto& sp_bra = btab.entries;
    const auto& rptr = btab.row_ptr;
    for (int pab = 0; pab < np_ab; ++pab) {
        double* __restrict__ drow = rot_pure.data() + static_cast<std::size_t>(pab) * np_cd;
        const int b0 = rptr[static_cast<std::size_t>(pab)];
        const int b1 = rptr[static_cast<std::size_t>(pab + 1)];
        if (b0 == b1) {
            std::memset(drow, 0, static_cast<std::size_t>(np_cd) * sizeof(double));
            continue;
        }
        int idx = 0;
        for (; idx + 16 <= np_cd; idx += 16) {
            const auto& e0 = sp_bra[static_cast<std::size_t>(b0)];
            const double* s0 = ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx;
            const Vec4d c0(e0.coef);
            Vec4d a0 = c0 * Vec4d::loadu(s0);
            Vec4d a1 = c0 * Vec4d::loadu(s0 + 4);
            Vec4d a2 = c0 * Vec4d::loadu(s0 + 8);
            Vec4d a3 = c0 * Vec4d::loadu(s0 + 12);
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                const double* s = ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx;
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
                Vec4d::loadu(ket_ptr + static_cast<std::size_t>(e0.rep_ab) * np_cd + idx);
            for (int b = b0 + 1; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                a0 = vec4_fmadd(
                    Vec4d(e.coef),
                    Vec4d::loadu(ket_ptr + static_cast<std::size_t>(e.rep_ab) * np_cd + idx),
                    a0);
            }
            a0.storeu(drow + idx);
        }
        for (; idx < np_cd; ++idx) {
            double acc = 0.0;
            for (int b = b0; b < b1; ++b) {
                const auto& e = sp_bra[static_cast<std::size_t>(b)];
                acc += e.coef * ket_ptr[static_cast<std::size_t>(e.rep_ab) * np_cd + idx];
            }
            drow[idx] = acc;
        }
    }

    // 3. Rotate solid harmonics [np_a, np_b, np_c, np_d] in SO(3) via Wigner-D.
    rotate_pure_quartet_so3(
        ph.rot, {la, lb, lc, ld}, modes, prescale, rot_pure.data(), global_acc);
}

// PH-frame X axis builder: AB_x == 0 always, so I(l,k,j,i) = I(l,k,j+i,0),
// shrinking the table (la + 1)x and skipping the `i = 1..la` transfer loop.
inline void build_direct_rys_axis_simd_ph_x(
    int la, int lb, int lc, int ld,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double cd_x,
    Simd* __restrict__ buf) noexcept
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    const int stride = mmax + 1;
    auto IDX = [&](int l, int k, int j) noexcept {
        return (l * (lc + 1) + k) * stride + j;
    };

    buf[IDX(0, 0, 0)] = Simd(1.0);
    if (nmax >= 1) {
        buf[IDX(1, 0, 0)] = c00;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1)] = cp00;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2)] +
                cp00 * buf[IDX(0, 0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1)] = b00 + c00 * cp00;
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2)] +
                    b00 * buf[IDX(0, 0, j - 1)] +
                    cp00 * buf[IDX(1, 0, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1)] +
                c00 * buf[IDX(l - 1, 0, j)];
        }
    }

    if (cd_x == 0.0) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] = buf[IDX(l + 1, k - 1, j)];
                }
            }
        }
    } else {
        const Simd v_cdx(cd_x);
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            for (int l = 0; l <= lmax; ++l) {
                for (int j = 0; j <= mmax; ++j) {
                    buf[IDX(l, k, j)] =
                        buf[IDX(l + 1, k - 1, j)] - v_cdx * buf[IDX(l, k - 1, j)];
                }
            }
        }
    }
}

// PH-frame Y axis builder: AB_y == CD_y == 0, absorbing `seed` = v_root_pref.
inline void build_direct_rys_axis_simd_ph_y_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    Simd* __restrict__ buf) noexcept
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
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0)] +
                c00 * buf[IDX(l - 1, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 1)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, j)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, j - 2)] +
                cp00 * buf[IDX(0, j - 1)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 1)] = b00 * seed + c00 * buf[IDX(0, 1)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, j)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, j - 2)] +
                    b00 * buf[IDX(0, j - 1)] +
                    cp00 * buf[IDX(1, j - 1)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, j)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, j)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, j - 1)] +
                c00 * buf[IDX(l - 1, j)];
        }
    }
}

inline DirectRysFrame prepare_direct_frame_ph(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    frame.rotate_points = true;
    frame.needs_rotate_back = true;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
    }
    compute_ph_rotation(A, B, C, D, frame.ph);
    frame.bra_second[0] = 0.0;
    frame.bra_second[1] = 0.0;
    frame.bra_second[2] = frame.ph.rij;
    frame.ket_second[0] = frame.ph.xyzik[0] + frame.ph.xzkl[0];
    frame.ket_second[1] = frame.ph.xyzik[1];
    frame.ket_second[2] = frame.ph.xyzik[2] + frame.ph.xzkl[1];
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = -frame.ph.rij;
    frame.CD[0] = -frame.ph.xzkl[0];
    frame.CD[1] = 0.0;
    frame.CD[2] = -frame.ph.xzkl[1];
    return frame;
}

template <bool PhFrame>
inline void accumulate_2d_rys_batches(
    const CompactDirectRysPlan& plan,
    int nbatches,
    const Simd* __restrict__ ax_base, std::size_t ax_stride,
    const Simd* __restrict__ ay_base, std::size_t ay_stride,
    const Simd* __restrict__ az_base, std::size_t az_stride,
    double* __restrict__ rep_acc) noexcept
{
    if (nbatches <= 0) return;

    const int nRepAB = plan.nRepAB;
    const int nRepCD = plan.nRepCD;
    const unsigned short* __restrict__ bx_arr =
        PhFrame ? plan.bra_xsum.data() : plan.bra_x.data();
    const unsigned short* __restrict__ by_arr =
        PhFrame ? plan.bra_ysum.data() : plan.bra_y.data();
    const unsigned short* __restrict__ bz_arr = plan.bra_z.data();
    const unsigned short* __restrict__ kx_arr =
        PhFrame ? plan.ket_ph_x.data() : plan.ket_x.data();
    const unsigned short* __restrict__ ky_arr =
        PhFrame ? plan.ket_ph_y.data() : plan.ket_y.data();
    const unsigned short* __restrict__ kz_arr = plan.ket_z.data();

    constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
    const Simd* ax_b[kMaxBatches];
    const Simd* ay_b[kMaxBatches];
    const Simd* az_b[kMaxBatches];

    for (int rab = 0; rab < nRepAB; ++rab) {
        const std::size_t bx = bx_arr[rab];
        const std::size_t by = by_arr[rab];
        const std::size_t bz = bz_arr[rab];
        for (int b = 0; b < nbatches; ++b) {
            ax_b[b] = ax_base + static_cast<std::size_t>(b) * ax_stride + bx;
            ay_b[b] = ay_base + static_cast<std::size_t>(b) * ay_stride + by;
            az_b[b] = az_base + static_cast<std::size_t>(b) * az_stride + bz;
        }
        double* __restrict__ dst_row =
            rep_acc + static_cast<std::size_t>(rab) * nRepCD;

        int rcd = 0;
        const Simd* ax0 = ax_b[0];
        const Simd* ay0 = ay_b[0];
        const Simd* az0 = az_b[0];
        if (nbatches == 1) {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const Simd s0 = ax0[kx_arr[rcd + 0]] * ay0[ky_arr[rcd + 0]] * az0[kz_arr[rcd + 0]];
                const Simd s1 = ax0[kx_arr[rcd + 1]] * ay0[ky_arr[rcd + 1]] * az0[kz_arr[rcd + 1]];
                const Simd s2 = ax0[kx_arr[rcd + 2]] * ay0[ky_arr[rcd + 2]] * az0[kz_arr[rcd + 2]];
                const Simd s3 = ax0[kx_arr[rcd + 3]] * ay0[ky_arr[rcd + 3]] * az0[kz_arr[rcd + 3]];
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        } else if (nbatches == 2) {
            const Simd* ax1 = ax_b[1];
            const Simd* ay1 = ay_b[1];
            const Simd* az1 = az_b[1];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] + ax1[k0x] * ay1[k0y] * az1[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] + ax1[k1x] * ay1[k1y] * az1[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] + ax1[k2x] * ay1[k2y] * az1[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] + ax1[k3x] * ay1[k3y] * az1[k3z];
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        } else if (nbatches == 3) {
            const Simd* ax1 = ax_b[1]; const Simd* ay1 = ay_b[1]; const Simd* az1 = az_b[1];
            const Simd* ax2 = ax_b[2]; const Simd* ay2 = ay_b[2]; const Simd* az2 = az_b[2];
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                const Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z] +
                                ax1[k0x] * ay1[k0y] * az1[k0z] +
                                ax2[k0x] * ay2[k0y] * az2[k0z];
                const Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z] +
                                ax1[k1x] * ay1[k1y] * az1[k1z] +
                                ax2[k1x] * ay2[k1y] * az2[k1z];
                const Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z] +
                                ax1[k2x] * ay1[k2y] * az1[k2z] +
                                ax2[k2x] * ay2[k2y] * az2[k2z];
                const Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z] +
                                ax1[k3x] * ay1[k3y] * az1[k3z] +
                                ax2[k3x] * ay2[k3y] * az2[k3z];
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        } else {
            for (; rcd + 4 <= nRepCD; rcd += 4) {
                const auto k0x = kx_arr[rcd + 0], k0y = ky_arr[rcd + 0], k0z = kz_arr[rcd + 0];
                const auto k1x = kx_arr[rcd + 1], k1y = ky_arr[rcd + 1], k1z = kz_arr[rcd + 1];
                const auto k2x = kx_arr[rcd + 2], k2y = ky_arr[rcd + 2], k2z = kz_arr[rcd + 2];
                const auto k3x = kx_arr[rcd + 3], k3y = ky_arr[rcd + 3], k3z = kz_arr[rcd + 3];
                Simd s0 = ax0[k0x] * ay0[k0y] * az0[k0z];
                Simd s1 = ax0[k1x] * ay0[k1y] * az0[k1z];
                Simd s2 = ax0[k2x] * ay0[k2y] * az0[k2z];
                Simd s3 = ax0[k3x] * ay0[k3y] * az0[k3z];
                for (int b = 1; b < nbatches; ++b) {
                    const Simd* axb = ax_b[b];
                    const Simd* ayb = ay_b[b];
                    const Simd* azb = az_b[b];
                    s0 += axb[k0x] * ayb[k0y] * azb[k0z];
                    s1 += axb[k1x] * ayb[k1y] * azb[k1z];
                    s2 += axb[k2x] * ayb[k2y] * azb[k2z];
                    s3 += axb[k3x] * ayb[k3y] * azb[k3z];
                }
                hadd4_vec4_add(s0, s1, s2, s3, dst_row + rcd);
            }
        }
        for (; rcd < nRepCD; ++rcd) {
            const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
            Simd s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
            for (int b = 1; b < nbatches; ++b) {
                s += ax_b[b][kx] * ay_b[b][ky] * az_b[b][kz];
            }
            dst_row[rcd] += hsum(s);
        }
    }
}

template <bool PhFrame>
void accumulate_direct_compact_hybrid(
    int la, int lb, int lc, int ld,
    const double AB[3], const double CD[3],
    const DirectRysPreparedPair* bra_pairs, int n_bra_pairs,
    const DirectRysPreparedPair* ket_pairs, int n_ket_pairs,
    const CompactDirectRysPlan& plan,
    double full_scale, double erf_scale, double omega,
    double* __restrict__ rep_acc)
{
    const bool has_full = (full_scale != 0.0);
    const bool has_lr = (erf_scale != 0.0 && omega > 0.0);
    if (!has_full && !has_lr) return;

    const double omega2 = omega * omega;
    const int nroots = (la + lb + lc + ld) / 2 + 1;
    const std::size_t full_axis_size =
        static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1) * (la + 1);
    const std::size_t ax_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (lc + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t ay_stride =
        PhFrame ? static_cast<std::size_t>(plan.nmax + 1) * (plan.mmax + 1)
                : full_axis_size;
    const std::size_t az_stride = full_axis_size;

    const int max_ket_batches = (has_full ? nroots : 0) + (has_lr ? nroots : 0);
    const int max_root_batches = (max_ket_batches + 3) / 4;
    const int max_batches = (n_ket_pairs >= kSimdW)
                                ? std::max(max_ket_batches, max_root_batches)
                                : max_root_batches;

    auto& scr = direct_rys_scratch();
    const std::size_t need_x = static_cast<std::size_t>(max_batches) * ax_stride;
    const std::size_t need_y = static_cast<std::size_t>(max_batches) * ay_stride;
    const std::size_t need_z = static_cast<std::size_t>(max_batches) * az_stride;
    if (scr.axis_x.size() < need_x) scr.axis_x.resize(need_x);
    if (scr.axis_y.size() < need_y) scr.axis_y.resize(need_y);
    if (scr.axis_z.size() < need_z) scr.axis_z.resize(need_z);

    const Simd one(1.0);
    const int n_ket_vec = (n_ket_pairs / kSimdW) * kSimdW;

    for (int ibp = 0; ibp < n_bra_pairs; ++ibp) {
        const auto& bp = bra_pairs[ibp];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp0 = 0; ikp0 < n_ket_vec; ikp0 += kSimdW) {
            const auto& k0 = ket_pairs[ikp0 + 0];
            const auto& k1 = ket_pairs[ikp0 + 1];
            const auto& k2 = ket_pairs[ikp0 + 2];
            const auto& k3 = ket_pairs[ikp0 + 3];

            const Simd v_k_half_inv =
                make_simd4(k0.half_inv, k1.half_inv, k2.half_inv, k3.half_inv);
            const Simd v_k_m2x =
                make_simd4(k0.minus_second[0], k1.minus_second[0], k2.minus_second[0], k3.minus_second[0]);
            const Simd v_k_m2y =
                make_simd4(k0.minus_second[1], k1.minus_second[1], k2.minus_second[1], k3.minus_second[1]);
            const Simd v_k_m2z =
                make_simd4(k0.minus_second[2], k1.minus_second[2], k2.minus_second[2], k3.minus_second[2]);

            alignas(64) double t2_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double prefW_lane[kSimdW][2 * rys::N_RYS_MAX];
            alignas(64) double ex41_lane[kSimdW];
            alignas(64) double b10t_lane[kSimdW];
            alignas(64) double bp01t_lane[kSimdW];
            alignas(64) double cx_lane[kSimdW], cy_lane[kSimdW], cz_lane[kSimdW];
            alignas(64) double cpx_lane[kSimdW], cpy_lane[kSimdW], cpz_lane[kSimdW];

            const DirectRysPreparedPair* kblock[kSimdW] = {&k0, &k1, &k2, &k3};
            for (int lane = 0; lane < kSimdW; ++lane) {
                const auto& kp = *kblock[lane];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                fill_rys_rsh_roots(
                    nroots, T, rho, base_pref,
                    has_full, full_scale, has_lr, erf_scale, omega2,
                    t2_lane[lane], prefW_lane[lane]);

                ex41_lane[lane] = ex41;
                b10t_lane[lane] = bp.zeta * kp.half_inv * ex41;
                bp01t_lane[lane] = kp.zeta * bp.half_inv * ex41;
                cx_lane[lane] = bp.zeta * pqx * ex41;
                cy_lane[lane] = bp.zeta * pqy * ex41;
                cz_lane[lane] = bp.zeta * pqz * ex41;
                cpx_lane[lane] = kp.zeta * pqx * ex41;
                cpy_lane[lane] = kp.zeta * pqy * ex41;
                cpz_lane[lane] = kp.zeta * pqz * ex41;
            }

            const Simd v_ex41h = make_simd4(
                0.5 * ex41_lane[0], 0.5 * ex41_lane[1],
                0.5 * ex41_lane[2], 0.5 * ex41_lane[3]);
            const Simd v_b10t = load_simd(b10t_lane);
            const Simd v_bp01t = load_simd(bp01t_lane);
            const Simd v_cx = load_simd(cx_lane);
            const Simd v_cy = load_simd(cy_lane);
            const Simd v_cz = load_simd(cz_lane);
            const Simd v_cpx = load_simd(cpx_lane);
            const Simd v_cpy = load_simd(cpy_lane);
            const Simd v_cpz = load_simd(cpz_lane);

            for (int b = 0; b < max_ket_batches; ++b) {
                const Simd v_tr = make_simd4(
                    t2_lane[0][b], t2_lane[1][b], t2_lane[2][b], t2_lane[3][b]);
                const Simd v_seed = make_simd4(
                    prefW_lane[0][b], prefW_lane[1][b], prefW_lane[2][b], prefW_lane[3][b]);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = scr.axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = scr.axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = scr.axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, max_ket_batches,
                scr.axis_x.data(), ax_stride,
                scr.axis_y.data(), ay_stride,
                scr.axis_z.data(), az_stride,
                rep_acc);
        }

        for (int ikp = n_ket_vec; ikp < n_ket_pairs; ++ikp) {
            const auto& kp = ket_pairs[ikp];
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            const int nbatches = fill_rys_rsh_root_batches(
                nroots, T, rho, base_pref,
                has_full, full_scale, has_lr, erf_scale, omega2,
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

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                Simd* ax_dst = scr.axis_x.data() + static_cast<std::size_t>(b) * ax_stride;
                Simd* ay_dst = scr.axis_y.data() + static_cast<std::size_t>(b) * ay_stride;
                Simd* az_dst = scr.axis_z.data() + static_cast<std::size_t>(b) * az_stride;
                if constexpr (PhFrame) {
                    build_direct_rys_axis_simd_ph_x(
                        la, lb, lc, ld,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], ax_dst);
                    build_direct_rys_axis_simd_ph_y_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                } else {
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                        v_b10, v_b00, v_bp01, CD[0], AB[0], ax_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, v_seed,
                        v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                        v_b10, v_b00, v_bp01, CD[1], AB[1], ay_dst);
                    build_direct_rys_axis_simd_seeded(
                        la, lb, lc, ld, one,
                        v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                        v_b10, v_b00, v_bp01, CD[2], AB[2], az_dst);
                }
            }

            accumulate_2d_rys_batches<PhFrame>(
                plan, nbatches,
                scr.axis_x.data(), ax_stride,
                scr.axis_y.data(), ay_stride,
                scr.axis_z.data(), az_stride,
                rep_acc);
        }
    }
}

inline void expand_compact_rys_representatives(
    const CompactDirectRysPlan& plan,
    const double* __restrict__ rep_buf,
    double* __restrict__ full_buf) noexcept
{
    if (plan.nRepAB >= plan.nAB && plan.nRepCD >= plan.nCD) {
        if (rep_buf != full_buf) {
            std::memcpy(full_buf, rep_buf,
                        static_cast<std::size_t>(plan.nAB) * plan.nCD * sizeof(double));
        }
        return;
    }
    if (plan.nRepCD >= plan.nCD) {
        for (int ab = 0; ab < plan.nAB; ++ab) {
            const int rab = plan.rep_of_ab[static_cast<std::size_t>(ab)];
            std::memcpy(
                full_buf + static_cast<std::size_t>(ab) * plan.nCD,
                rep_buf + static_cast<std::size_t>(rab) * plan.nCD,
                static_cast<std::size_t>(plan.nCD) * sizeof(double));
        }
        return;
    }
    for (int ab = 0; ab < plan.nAB; ++ab) {
        const double* __restrict__ srow =
            rep_buf + static_cast<std::size_t>(plan.rep_of_ab[static_cast<std::size_t>(ab)]) * plan.nRepCD;
        double* __restrict__ drow = full_buf + static_cast<std::size_t>(ab) * plan.nCD;
        for (int cd = 0; cd < plan.nCD; ++cd) {
            drow[cd] = srow[plan.rep_of_cd[static_cast<std::size_t>(cd)]];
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
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(acc, acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_global(A, B, C, D);
    const bool ab_zero = (frame.AB[0] == 0.0 && frame.AB[1] == 0.0 && frame.AB[2] == 0.0);
    const bool cd_zero = (frame.CD[0] == 0.0 && frame.CD[1] == 0.0 && frame.CD[2] == 0.0);
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, ab_zero, cd_zero ? 2 : 0, ab_zero, cd_zero);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, scr.ket);

    const bool reduced = (plan.nRepAB < plan.nAB || plan.nRepCD < plan.nCD);
    double* rep_target = acc;
    if (reduced) {
        const std::size_t rep_sz = static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD;
        if (scr.rep.size() < rep_sz) scr.rep.resize(rep_sz);
        std::memset(scr.rep.data(), 0, rep_sz * sizeof(double));
        rep_target = scr.rep.data();
    } else {
        std::fill(acc, acc + n, 0.0);
    }

    accumulate_direct_compact_hybrid<false>(
        la, lb, lc, ld, frame.AB, frame.CD,
        scr.bra.data(), n_bra_pairs,
        scr.ket.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, rep_target);

    if (reduced) {
        expand_compact_rys_representatives(plan, rep_target, acc);
    }
    apply_global_xl_transform_to_modes({la, lb, lc, ld}, modes, prescale, acc, acc);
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
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    const std::size_t n = static_cast<std::size_t>(na) * nb * nc * nd;
    const std::size_t n_out =
        static_cast<std::size_t>(axis_output_dim(la, modes[0])) *
        axis_output_dim(lb, modes[1]) * axis_output_dim(lc, modes[2]) *
        axis_output_dim(ld, modes[3]);
    if (n_bra_pairs == 0 || n_ket_pairs == 0) {
        std::fill(global_acc, global_acc + n_out, 0.0);
        return;
    }

    const DirectRysFrame frame = prepare_direct_frame_ph(A, B, C, D);
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_ab_z = std::abs(frame.AB[2]) <= 1.0e-12;
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const CompactDirectRysPlan& plan = get_compact_direct_rys_plan(
        la, lb, lc, ld, /*ab_reduce_xy=*/true, cd_reduce_mode, reduce_ab_z, reduce_cd_z);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, bra_pairs, n_bra_pairs, frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(frame, ket_pairs, n_ket_pairs, frame.ket_second, scr.ket);

    const std::size_t rep_sz = static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD;
    if (scr.rep.size() < rep_sz) scr.rep.resize(rep_sz);
    std::memset(scr.rep.data(), 0, rep_sz * sizeof(double));
    accumulate_direct_compact_hybrid<true>(
        la, lb, lc, ld, frame.AB, frame.CD,
        scr.bra.data(), n_bra_pairs,
        scr.ket.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, scr.rep.data());

    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, plan, reduce_ab_z, modes, prescale, scr.rep.data(), scr, global_acc);
        return;
    }

    if (scr.rotated.size() < n) scr.rotated.resize(n);
    expand_compact_rys_representatives(plan, scr.rep.data(), scr.rotated.data());
    apply_ph_transform_to_modes(
        frame.ph.rot, {la, lb, lc, ld}, modes, prescale, scr.rotated.data(), global_acc);
}

}  // namespace libaoint::engine
