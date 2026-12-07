// SPDX-License-Identifier: Apache-2.0

#include "rys_direct.hpp"

#include "axis_transform.hpp"
#include "boys_eval.hpp"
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

namespace gtoint::engine {

namespace {

using Lxyz = md_eri::AngularIndex;
constexpr Lxyz kCartComps[20] = {
    {0,0,0},                                                               // s (offset 0)
    {1,0,0}, {0,1,0}, {0,0,1},                                             // p (offset 1)
    {2,0,0}, {1,1,0}, {1,0,1}, {0,2,0}, {0,1,1}, {0,0,2},                  // d (offset 4)
    {3,0,0}, {2,1,0}, {2,0,1}, {1,2,0}, {1,1,1}, {1,0,2},                  // f (offset 10)
    {0,3,0}, {0,2,1}, {0,1,2}, {0,0,3}
};
constexpr int kCartOffset[4] = {0, 1, 4, 10};

constexpr int kQuartetLBase = md_eri::kMaxAngularMomentum + 1;
constexpr int kQuartetTypeCount =
    kQuartetLBase * kQuartetLBase * kQuartetLBase * kQuartetLBase;

inline int quartet_l_index(int la, int lb, int lc, int ld) noexcept
{
    return ((la * kQuartetLBase + lb) * kQuartetLBase + lc) * kQuartetLBase + ld;
}

inline const Lxyz& cart_component(int l, int idx)
{
    if (l <= 3) {
        return kCartComps[kCartOffset[l] + idx];
    }
    return md_eri::cartesian_components(l)[static_cast<std::size_t>(idx)];
}

inline int cyl_class_count(int la, int lb) noexcept
{
    return (la + 1) * (lb + 1) * (la + lb + 2) / 2;
}

inline bool same_center3(const double P[3], const double Q[3]) noexcept
{
    return P[0] == Q[0] && P[1] == Q[1] && P[2] == Q[2];
}

inline double rys_ket_simd_pairs(int kb, int kk) noexcept
{
    return static_cast<double>(kb) *
           (0.74 * static_cast<double>(kk & ~3) + static_cast<double>(kk & 3));
}

inline int direct_rys_axis_index(int lc, int mmax, int la,
                                 int l, int k, int j, int i) noexcept
{
    return (((l * (lc + 1) + k) * (mmax + 1) + j) * (la + 1) + i);
}

inline void hadd4_vec4_add(
    Vec4d s0, Vec4d s1, Vec4d s2, Vec4d s3, double* __restrict__ dst) noexcept
{
    (Vec4d::loadu(dst) + hsum4(s0, s1, s2, s3)).storeu(dst);
}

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

inline void rotate_point_to_ph(
    const PhRotation& ph,
    const double origin[3],
    const double point[3],
    double out[3]) noexcept
{
    const double dx = point[0] - origin[0];
    const double dy = point[1] - origin[1];
    const double dz = point[2] - origin[2];
    out[0] = ph.rot[0][0] * dx + ph.rot[0][1] * dy + ph.rot[0][2] * dz;
    out[1] = ph.rot[1][0] * dx + ph.rot[1][1] * dy + ph.rot[1][2] * dz;
    out[2] = ph.rot[2][0] * dx + ph.rot[2][1] * dy + ph.rot[2][2] * dz;
}

template <bool ZeroXYZKL, bool ZeroXYZIJ>
inline void build_direct_rys_axis_simd_seeded_impl(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf) noexcept
{
    const int mmax = la + lb;
    const int nmax = lc + ld;
    auto IDX = [&](int l, int k, int j, int i) noexcept {
        return direct_rys_axis_index(lc, mmax, la, l, k, j, i);
    };

    const Simd v_xyzkl(ZeroXYZKL ? 0.0 : xyzkl);
    const Simd v_xyzij(ZeroXYZIJ ? 0.0 : xyzij);

    buf[IDX(0, 0, 0, 0)] = seed;
    if (nmax >= 1) {
        buf[IDX(1, 0, 0, 0)] = c00 * seed;
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, 0, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, 0, 0)] +
                c00 * buf[IDX(l - 1, 0, 0, 0)];
        }
    }

    if (mmax >= 1) {
        buf[IDX(0, 0, 1, 0)] = cp00 * seed;
        for (int j = 2; j <= mmax; ++j) {
            buf[IDX(0, 0, j, 0)] =
                Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(0, 0, j - 2, 0)] +
                cp00 * buf[IDX(0, 0, j - 1, 0)];
        }
        if (nmax >= 1) {
            buf[IDX(1, 0, 1, 0)] = b00 * seed + c00 * buf[IDX(0, 0, 1, 0)];
            for (int j = 2; j <= mmax; ++j) {
                buf[IDX(1, 0, j, 0)] =
                    Simd(static_cast<double>(j - 1)) * bp01 * buf[IDX(1, 0, j - 2, 0)] +
                    b00 * buf[IDX(0, 0, j - 1, 0)] +
                    cp00 * buf[IDX(1, 0, j - 1, 0)];
            }
        }
    }

    for (int j = 1; j <= mmax; ++j) {
        for (int l = 2; l <= nmax; ++l) {
            buf[IDX(l, 0, j, 0)] =
                Simd(static_cast<double>(l - 1)) * b10 * buf[IDX(l - 2, 0, j, 0)] +
                Simd(static_cast<double>(j)) * b00 * buf[IDX(l - 1, 0, j - 1, 0)] +
                c00 * buf[IDX(l - 1, 0, j, 0)];
        }
    }

    for (int j = 0; j <= mmax; ++j) {
        for (int k = 1; k <= lc; ++k) {
            const int lmax = nmax - k;
            if constexpr (ZeroXYZKL) {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] = buf[IDX(l + 1, k - 1, j, 0)];
                }
            } else {
                for (int l = 0; l <= lmax; ++l) {
                    buf[IDX(l, k, j, 0)] =
                        buf[IDX(l + 1, k - 1, j, 0)] -
                        v_xyzkl * buf[IDX(l, k - 1, j, 0)];
                }
            }
        }
    }

    for (int i = 1; i <= la; ++i) {
        for (int j = 0; j <= mmax - i; ++j) {
            for (int k = 0; k <= lc; ++k) {
                const int lmax = nmax - k;
                if constexpr (ZeroXYZIJ) {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] = buf[IDX(l, k, j + 1, i - 1)];
                    }
                } else {
                    for (int l = 0; l <= lmax; ++l) {
                        buf[IDX(l, k, j, i)] =
                            buf[IDX(l, k, j + 1, i - 1)] -
                            v_xyzij * buf[IDX(l, k, j, i - 1)];
                    }
                }
            }
        }
    }
}

inline void build_direct_rys_axis_simd_seeded(
    int la, int lb, int lc, int ld,
    const Simd& seed,
    const Simd& c00, const Simd& cp00,
    const Simd& b10, const Simd& b00, const Simd& bp01,
    double xyzkl, double xyzij,
    Simd* __restrict__ buf) noexcept
{
    const bool zero_xyzkl = (xyzkl == 0.0);
    const bool zero_xyzij = (xyzij == 0.0);
    if (zero_xyzkl) {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<true, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<true, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    } else {
        if (zero_xyzij) {
            build_direct_rys_axis_simd_seeded_impl<false, true>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        } else {
            build_direct_rys_axis_simd_seeded_impl<false, false>(
                la, lb, lc, ld, seed, c00, cp00, b10, b00, bp01, xyzkl, xyzij, buf);
        }
    }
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

struct DirectRysPreparedPair {
    double center[3]{};
    double minus_second[3]{};
    double zeta = 0.0;
    double half_inv = 0.0;
    double pref = 0.0;
    double ex1 = 0.0;
    double ex2 = 0.0;
};

struct DirectRysFrame {
    double rotate_origin[3]{};
    double bra_second[3]{};
    double ket_second[3]{};
    double AB[3]{};
    double CD[3]{};
    bool rotate_points = false;
    bool needs_rotate_back = false;
    PhRotation ph{};
};

inline DirectRysFrame prepare_direct_frame_global(
    const double A[3], const double B[3],
    const double C[3], const double D[3]) noexcept
{
    DirectRysFrame frame;
    for (int k = 0; k < 3; ++k) {
        frame.rotate_origin[k] = A[k];
        frame.bra_second[k] = B[k];
        frame.ket_second[k] = D[k];
        frame.AB[k] = A[k] - B[k];
        frame.CD[k] = C[k] - D[k];
    }
    return frame;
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

struct DirectRysScratch {
    std::vector<DirectRysPreparedPair> bra;
    std::vector<DirectRysPreparedPair> ket;
    std::vector<Simd> axis_x;
    std::vector<Simd> axis_y;
    std::vector<Simd> axis_z;
    std::vector<double> rep;
    std::vector<double> rotated;
};

inline DirectRysScratch& direct_rys_scratch()
{
    static thread_local DirectRysScratch s;
    return s;
}

inline void prepare_direct_pairs_in_frame(
    const DirectRysFrame& frame,
    const RysPairWork* src_pairs,
    int n_src_pairs,
    const double second[3],
    std::vector<DirectRysPreparedPair>& dst_pairs)
{
    dst_pairs.resize(static_cast<std::size_t>(n_src_pairs));
    for (int ip = 0; ip < n_src_pairs; ++ip) {
        const auto& src = src_pairs[ip];
        auto& dst = dst_pairs[static_cast<std::size_t>(ip)];
        dst.zeta = src.pair.zeta;
        dst.half_inv = 0.5 / src.pair.zeta;
        dst.pref = src.coef * src.pair.exp_scale / src.pair.zeta;
        dst.ex1 = src.ex1;
        dst.ex2 = src.ex2;
        if (frame.rotate_points) {
            rotate_point_to_ph(frame.ph, frame.rotate_origin, src.pair.center, dst.center);
        } else {
            for (int k = 0; k < 3; ++k) dst.center[k] = src.pair.center[k];
        }
        for (int k = 0; k < 3; ++k) dst.minus_second[k] = dst.center[k] - second[k];
    }
}

// Shared Rys root/weight + range-separated Coulomb (full + erf) builder.
inline int fill_rys_rsh_roots(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ t2_out,
    double* __restrict__ prefW_out) noexcept
{
    int total = 0;
    if (has_full) {
        rys::roots_weights(nroots, T, t2_out + total, prefW_out + total);
        const double fp = full_scale * base_pref;
        for (int r = 0; r < nroots; ++r) prefW_out[total + r] *= fp;
        total += nroots;
    }
    if (has_lr) {
        const double theta2 = omega2 / (omega2 + rho);
        rys::roots_weights(nroots, theta2 * T, t2_out + total, prefW_out + total);
        const double lp = erf_scale * std::sqrt(theta2) * base_pref;
        for (int r = 0; r < nroots; ++r) {
            t2_out[total + r] *= theta2;
            prefW_out[total + r] *= lp;
        }
        total += nroots;
    }
    return total;
}

// Same as above, zero-padding to a multiple of 4 roots and returning `nbatches`.
inline int fill_rys_rsh_root_batches(
    int nroots, double T, double rho, double base_pref,
    bool has_full, double full_scale,
    bool has_lr, double erf_scale, double omega2,
    double* __restrict__ all_t2,
    double* __restrict__ all_prefW) noexcept
{
    const int total = fill_rys_rsh_roots(
        nroots, T, rho, base_pref, has_full, full_scale, has_lr, erf_scale, omega2,
        all_t2, all_prefW);
    const int nbatches = (total + 3) / 4;
    for (int r = total; r < nbatches * 4; ++r) {
        all_t2[r] = 0.0;
        all_prefW[r] = 0.0;
    }
    return nbatches;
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
    scr.axis_x.resize(static_cast<std::size_t>(max_batches) * ax_stride);
    scr.axis_y.resize(static_cast<std::size_t>(max_batches) * ay_stride);
    scr.axis_z.resize(static_cast<std::size_t>(max_batches) * az_stride);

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

// Shared index tables for 1-pass SIMD Direct Rys 1st/2nd derivatives.
struct RysDerivBaseTables {
    static constexpr int kRysDim = rys::L_MAX + 1;
    static constexpr int kMax1D = kRysDim * kRysDim * kRysDim * kRysDim;
    static constexpr int kMaxPairCart = rys::ncart(rys::L_MAX) * rys::ncart(rys::L_MAX);

    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    std::size_t n_cart = 0;
    std::size_t ext_axis_size = 0;
    int ext_step[4]{};
    int n1d = 0;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    unsigned short ab_ax[3][kMaxPairCart];
    unsigned short cd_ax[3][kMaxPairCart];
};

void build_rys_deriv_base_tables(
    const std::array<int, 4>& l_arr,
    const std::array<int, 4>& l_ext,
    RysDerivBaseTables& tbl)
{
    const int la = l_arr[0], lb = l_arr[1], lc = l_arr[2], ld = l_arr[3];
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;

    tbl.na = ncart(la);
    tbl.nb = ncart(lb);
    tbl.nc = ncart(lc);
    tbl.nd = ncart(ld);
    tbl.nAB = tbl.na * tbl.nb;
    tbl.nCD = tbl.nc * tbl.nd;
    tbl.n_cart = static_cast<std::size_t>(tbl.nAB) * tbl.nCD;
    tbl.ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[0] = 1;
    tbl.ext_step[1] = la_e + 1;
    tbl.ext_step[2] = (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[3] = (lc_e + 1) * (mmax_e + 1) * (la_e + 1);

    const int ab_stride = (lb + 1) * (la + 1);
    tbl.n1d = (ld + 1) * (lc + 1) * ab_stride;
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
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
            tbl.ab_ax[0][ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            tbl.ab_ax[1][ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            tbl.ab_ax[2][ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    for (int ic = 0; ic < tbl.nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < tbl.nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * tbl.nd + id;
            tbl.cd_ax[0][cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            tbl.cd_ax[1][cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            tbl.cd_ax[2][cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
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
    int act_centers[4]{};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 1;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int ai = 0; ai < nact; ++ai) {
            const int c = act_centers[ai];
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
        }
        return true;
    }

    static thread_local RysDerivBaseTables tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, scr.ket);

    scr.axis_x.resize(tbl.ext_axis_size);
    scr.axis_y.resize(tbl.ext_axis_size);
    scr.axis_z.resize(tbl.ext_axis_size);

    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(3 + 3 * nact) * n1d);
    Simd* B_slice[3] = {
        slice_buf.data() + 0 * n1d,
        slice_buf.data() + 1 * n1d,
        slice_buf.data() + 2 * n1d,
    };
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] =
                slice_buf.data() + static_cast<std::size_t>(3 + 3 * ai + ax) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(3 * nact) * n_cart, 0.0);

    const int nroots = (lsum + 1) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(scr.bra.size());
    const int n_ket = static_cast<int>(scr.ket.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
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
                has_full, config.full_scale, has_lr, config.erf_scale, omega2,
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

                const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[tbl.ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = tbl.ext_step[c];
                        const double two_a = 2.0 * alpha[c];
                        const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = tbl.ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up - static_cast<double>(p) * ie[e - step]) : up;
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int bx_off = tbl.ab_ax[0][ab];
                    const int by_off = tbl.ab_ax[1][ab];
                    const int bz_off = tbl.ab_ax[2][ab];
                    const Simd* __restrict__ bx_p = B_slice[0] + bx_off;
                    const Simd* __restrict__ by_p = B_slice[1] + by_off;
                    const Simd* __restrict__ bz_p = B_slice[2] + bz_off;
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        const auto kx0 = tbl.cd_ax[0][cd + 0], ky0 = tbl.cd_ax[1][cd + 0], kz0 = tbl.cd_ax[2][cd + 0];
                        const auto kx1 = tbl.cd_ax[0][cd + 1], ky1 = tbl.cd_ax[1][cd + 1], kz1 = tbl.cd_ax[2][cd + 1];
                        const auto kx2 = tbl.cd_ax[0][cd + 2], ky2 = tbl.cd_ax[1][cd + 2], kz2 = tbl.cd_ax[2][cd + 2];
                        const auto kx3 = tbl.cd_ax[0][cd + 3], ky3 = tbl.cd_ax[1][cd + 3], kz3 = tbl.cd_ax[2][cd + 3];

                        const Simd yz0 = by_p[ky0] * bz_p[kz0];
                        const Simd yz1 = by_p[ky1] * bz_p[kz1];
                        const Simd yz2 = by_p[ky2] * bz_p[kz2];
                        const Simd yz3 = by_p[ky3] * bz_p[kz3];

                        const Simd xz0 = bx_p[kx0] * bz_p[kz0];
                        const Simd xz1 = bx_p[kx1] * bz_p[kz1];
                        const Simd xz2 = bx_p[kx2] * bz_p[kz2];
                        const Simd xz3 = bx_p[kx3] * bz_p[kz3];

                        const Simd xy0 = bx_p[kx0] * by_p[ky0];
                        const Simd xy1 = bx_p[kx1] * by_p[ky1];
                        const Simd xy2 = bx_p[kx2] * by_p[ky2];
                        const Simd xy3 = bx_p[kx3] * by_p[ky3];

                        for (int ai = 0; ai < nact; ++ai) {
                            const Simd* __restrict__ d1x = D1_slice[ai][0] + bx_off;
                            const Simd* __restrict__ d1y = D1_slice[ai][1] + by_off;
                            const Simd* __restrict__ d1z = D1_slice[ai][2] + bz_off;
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            hadd4_vec4_add(
                                d1x[kx0] * yz0, d1x[kx1] * yz1, d1x[kx2] * yz2, d1x[kx3] * yz3,
                                dst_base);
                            hadd4_vec4_add(
                                d1y[ky0] * xz0, d1y[ky1] * xz1, d1y[ky2] * xz2, d1y[ky3] * xz3,
                                dst_base + n_cart);
                            hadd4_vec4_add(
                                d1z[kz0] * xy0, d1z[kz1] * xy1, d1z[kz2] * xy2, d1z[kz3] * xy3,
                                dst_base + 2 * n_cart);
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const auto kx = tbl.cd_ax[0][cd], ky = tbl.cd_ax[1][cd], kz = tbl.cd_ax[2][cd];
                        const Simd yz = by_p[ky] * bz_p[kz];
                        const Simd xz = bx_p[kx] * bz_p[kz];
                        const Simd xy = bx_p[kx] * by_p[ky];
                        for (int ai = 0; ai < nact; ++ai) {
                            double* __restrict__ dst_base =
                                cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            dst_base[0] += hsum(D1_slice[ai][0][bx_off + kx] * yz);
                            dst_base[n_cart] += hsum(D1_slice[ai][1][by_off + ky] * xz);
                            dst_base[2 * n_cart] += hsum(D1_slice[ai][2][bz_off + kz] * xy);
                        }
                    }
                }
            }
        }
    }

    for (int ai = 0; ai < nact; ++ai) {
        const int c = act_centers[ai];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * c + ax)];
            if (dst == nullptr) continue;
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                cart_acc.data() + static_cast<std::size_t>(3 * ai + ax) * n_cart, dst);
        }
    }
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

    struct BlockSpec {
        int ai;
        int ax_i;
        int aj;
        int ax_j;
        int pair_slot;
        double* out_ptr;
    };
    int pair_slot_table[4][4]{};
    int npair = 0;
    for (int a = 0; a < nact; ++a) {
        for (int b = a + 1; b < nact; ++b) {
            pair_slot_table[a][b] = npair++;
        }
    }
    BlockSpec blocks[78]{};
    int nblocks = 0;
    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            const int ai = ai_of_center[X];
            const int aj = ai_of_center[Y];
            const int ps = same ? -1 : pair_slot_table[ai][aj];
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* p = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (p == nullptr) continue;
                    blocks[nblocks++] = {ai, i, aj, j, ps, p};
                }
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(blocks[b].out_ptr, blocks[b].out_ptr + out_size, 0.0);
        }
        return true;
    }

    static thread_local RysDerivBaseTables tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, scr.ket);

    scr.axis_x.resize(tbl.ext_axis_size);
    scr.axis_y.resize(tbl.ext_axis_size);
    scr.axis_z.resize(tbl.ext_axis_size);

    const int n_slices = 3 + 3 * nact + 3 * nact + 3 * npair;
    static thread_local std::vector<Simd> slice_buf;
    slice_buf.resize(static_cast<std::size_t>(n_slices) * n1d);
    int sl_cur = 0;
    Simd* B_slice[3]{};
    for (int ax = 0; ax < 3; ++ax) B_slice[ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_same_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_same_slice[ai][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_pair_slice[6][3]{};
    for (int ps = 0; ps < npair; ++ps) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_pair_slice[ps][ax] = slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }

    static thread_local std::vector<double> cart_acc;
    cart_acc.assign(static_cast<std::size_t>(nblocks) * n_cart, 0.0);

    const int nroots = (lsum + 2) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(scr.bra.size());
    const int n_ket = static_cast<int>(scr.ket.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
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
                has_full, config.full_scale, has_lr, config.erf_scale, omega2,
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

                const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[tbl.ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = tbl.ext_step[c];
                        const double a_c = alpha[c];
                        const double two_a = 2.0 * a_c;
                        const double four_a2 = 4.0 * a_c * a_c;
                        const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        Simd* __restrict__ d2 = D2_same_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = tbl.ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up1 = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up1 - static_cast<double>(p) * ie[e - step]) : up1;
                            Simd v2 = four_a2 * ie[e + 2 * step] -
                                      (two_a * static_cast<double>(2 * p + 1)) * ie[e];
                            if (p >= 2) {
                                v2 += static_cast<double>(p * (p - 1)) * ie[e - 2 * step];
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
                            const double two_aX = 2.0 * alpha[cX];
                            const double two_aY = 2.0 * alpha[cY];
                            const double four_aXY = two_aX * two_aY;
                            const unsigned char* __restrict__ pwX = tbl.pow_of_base[cX];
                            const unsigned char* __restrict__ pwY = tbl.pow_of_base[cY];
                            Simd* __restrict__ d2p = D2_pair_slice[ps][ax];
                            for (int idx = 0; idx < n1d; ++idx) {
                                const int e = tbl.ext_of_base[idx];
                                const int pX = pwX[idx];
                                const int pY = pwY[idx];
                                Simd v = four_aXY * ie[e + sX + sY];
                                if (pY > 0) v -= (two_aX * static_cast<double>(pY)) * ie[e + sX - sY];
                                if (pX > 0) v -= (two_aY * static_cast<double>(pX)) * ie[e - sX + sY];
                                if (pX > 0 && pY > 0) {
                                    v += static_cast<double>(pX * pY) * ie[e - sX - sY];
                                }
                                d2p[idx] = v;
                            }
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
                    const Simd* __restrict__ bx_p = B_slice[0] + b_off[0];
                    const Simd* __restrict__ by_p = B_slice[1] + b_off[1];
                    const Simd* __restrict__ bz_p = B_slice[2] + b_off[2];
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        unsigned short k_off[3][4];
                        for (int ax = 0; ax < 3; ++ax) {
                            for (int u = 0; u < 4; ++u) k_off[ax][u] = tbl.cd_ax[ax][cd + u];
                        }
                        const Simd bv[3][4] = {
                            {bx_p[k_off[0][0]], bx_p[k_off[0][1]], bx_p[k_off[0][2]], bx_p[k_off[0][3]]},
                            {by_p[k_off[1][0]], by_p[k_off[1][1]], by_p[k_off[1][2]], by_p[k_off[1][3]]},
                            {bz_p[k_off[2][0]], bz_p[k_off[2][1]], bz_p[k_off[2][2]], bz_p[k_off[2][3]]},
                        };
                        const Simd pair_b[3][4] = {
                            {bv[1][0] * bv[2][0], bv[1][1] * bv[2][1], bv[1][2] * bv[2][2], bv[1][3] * bv[2][3]},
                            {bv[0][0] * bv[2][0], bv[0][1] * bv[2][1], bv[0][2] * bv[2][2], bv[0][3] * bv[2][3]},
                            {bv[0][0] * bv[1][0], bv[0][1] * bv[1][1], bv[0][2] * bv[1][2], bv[0][3] * bv[1][3]},
                        };

                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                hadd4_vec4_add(
                                    d2[k_off[mu][0]] * pair_b[mu][0],
                                    d2[k_off[mu][1]] * pair_b[mu][1],
                                    d2[k_off[mu][2]] * pair_b[mu][2],
                                    d2[k_off[mu][3]] * pair_b[mu][3], dst);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                const Simd* __restrict__ d1i = D1_slice[sp.ai][ax_i] + b_off[ax_i];
                                const Simd* __restrict__ d1j = D1_slice[sp.aj][ax_j] + b_off[ax_j];
                                hadd4_vec4_add(
                                    (d1i[k_off[ax_i][0]] * d1j[k_off[ax_j][0]]) * bv[ax_o][0],
                                    (d1i[k_off[ax_i][1]] * d1j[k_off[ax_j][1]]) * bv[ax_o][1],
                                    (d1i[k_off[ax_i][2]] * d1j[k_off[ax_j][2]]) * bv[ax_o][2],
                                    (d1i[k_off[ax_i][3]] * d1j[k_off[ax_j][3]]) * bv[ax_o][3], dst);
                            }
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const unsigned short k_off[3] = {tbl.cd_ax[0][cd], tbl.cd_ax[1][cd], tbl.cd_ax[2][cd]};
                        const Simd bv[3] = {bx_p[k_off[0]], by_p[k_off[1]], bz_p[k_off[2]]};
                        const Simd pair_b[3] = {bv[1] * bv[2], bv[0] * bv[2], bv[0] * bv[1]};
                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                *dst += hsum(d2[k_off[mu]] * pair_b[mu]);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                *dst += hsum(
                                    (D1_slice[sp.ai][ax_i][b_off[ax_i] + k_off[ax_i]] *
                                     D1_slice[sp.aj][ax_j][b_off[ax_j] + k_off[ax_j]]) * bv[ax_o]);
                            }
                        }
                    }
                }
            }
        }
    }

    for (int blk = 0; blk < nblocks; ++blk) {
        apply_global_xl_transform_to_modes(
            l_arr, config.axis_modes, config.prescale,
            cart_acc.data() + static_cast<std::size_t>(blk) * n_cart,
            blocks[blk].out_ptr);
    }
    return true;
}

}  // namespace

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

RysDirectCostChoice evaluate_rys_direct_cost_envelope(
    int la, int lb, int lc, int ld,
    const double A[3], const double B[3],
    const double C[3], const double D[3],
    int k_bra, int k_ket,
    const std::array<ShellAxisMode, 4>& modes,
    int n_op_passes) noexcept
{
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    const int lsum = la + lb + lc + ld;
    const int nroots_tot = ((lsum / 2) + 1) * std::max(1, n_op_passes);

    const bool same_ab = same_center3(A, B);
    const bool same_cd = same_center3(C, D);
    const int nAB = ncart(la) * ncart(lb);
    const int nCD = ncart(lc) * ncart(ld);
    const int n_cart4 = nAB * nCD;

    const int rep_ab_glob = same_ab ? ncart(la + lb) : nAB;
    const int rep_cd_glob = same_cd ? ncart(lc + ld) : nCD;
    const int t_glob = rep_ab_glob * rep_cd_glob;

    const double c_glob =
        240.0 + 1.45 * static_cast<double>(n_cart4) +
        (135.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_glob)) *
            rys_ket_simd_pairs(k_bra, k_ket);

    RysDirectCostChoice res{false, false, c_glob};
    if (!use_ph_direct_rys(la, lb, lc, ld)) return res;

    const int rep_ab_no = same_ab ? ncart(la + lb) : cyl_class_count(la, lb);
    const int rep_cd_no = same_cd ? ncart(lc + ld)
                                  : (same_ab ? cyl_class_count(lc, ld) : nCD);
    const int t_ph_no = rep_ab_no * rep_cd_no;

    const int rep_ab_sw = same_cd ? ncart(lc + ld) : cyl_class_count(lc, ld);
    const int rep_cd_sw = same_ab ? ncart(la + lb)
                                  : (same_cd ? cyl_class_count(la, lb) : nAB);
    const int t_ph_sw = rep_ab_sw * rep_cd_sw;

    if (std::min(t_ph_no, t_ph_sw) >= t_glob) return res;

    double rot_no = 0.0;
    double rot_sw = 0.0;
    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        const double n_pure4 = static_cast<double>(2 * la + 1) * (2 * lb + 1) *
                               (2 * lc + 1) * (2 * ld + 1);
        rot_no = 400.0 + 0.35 * static_cast<double>(t_ph_no) + 0.70 * n_pure4;
        rot_sw = 440.0 + 0.35 * static_cast<double>(t_ph_sw) + 0.82 * n_pure4;
    } else {
        const double rot_fixed =
            (lmax <= 3) ? (540.0 + 1.65 * static_cast<double>(n_cart4))
                        : (820.0 + 1.85 * static_cast<double>(n_cart4));
        rot_no = rot_fixed;
        rot_sw = rot_fixed + 40.0 + 0.18 * static_cast<double>(n_cart4);
    }

    const double c_ph_no =
        rot_no +
        (115.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_ph_no)) *
            rys_ket_simd_pairs(k_bra, k_ket);
    const double c_ph_sw =
        rot_sw +
        (115.0 + 0.52 * static_cast<double>(nroots_tot) * static_cast<double>(t_ph_sw)) *
            rys_ket_simd_pairs(k_ket, k_bra);

    if (c_ph_sw < c_ph_no && c_ph_sw < c_glob && t_ph_sw < t_glob) {
        return {true, true, c_ph_sw};
    }
    if (c_ph_no < c_glob && t_ph_no < t_glob) {
        return {true, false, c_ph_no};
    }
    return res;
}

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
        scr.rep.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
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

    scr.rep.assign(static_cast<std::size_t>(plan.nRepAB) * plan.nRepCD, 0.0);
    accumulate_direct_compact_hybrid<true>(
        la, lb, lc, ld, frame.AB, frame.CD,
        scr.bra.data(), n_bra_pairs,
        scr.ket.data(), n_ket_pairs,
        plan, full_scale, erf_scale, omega, scr.rep.data());

    if (modes_all_pure_so3(la, lb, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, plan, reduce_ab_z, modes, prescale, scr.rep.data(), global_acc);
        return;
    }

    scr.rotated.resize(n);
    expand_compact_rys_representatives(plan, scr.rep.data(), scr.rotated.data());
    apply_ph_transform_to_modes(
        frame.ph, {la, lb, lc, ld}, modes, prescale, scr.rotated.data(), global_acc);
}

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
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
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

    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(12 * out_size);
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
    const bool swap_ab =
        (l_ext[0] > l_ext[1]) || (l_ext[0] == l_ext[1] && shells[0]->l > shells[1]->l);
    const bool swap_cd =
        (l_ext[2] > l_ext[3]) || (l_ext[2] == l_ext[3] && shells[2]->l > shells[3]->l);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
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
    static thread_local std::vector<double> ord_buf;
    ord_buf.resize(78 * out_size);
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

}  // namespace gtoint::engine
