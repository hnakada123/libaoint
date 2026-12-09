// SPDX-License-Identifier: Apache-2.0

#pragma once

// Pople-Hehre (PH) rotated-frame geometry, quartet canonicalization, coplanarity
// test, and canonical-to-input tensor reordering shared across the PH+MD and
// Direct Rys backends.

#include "engine_types.hpp"
#include "md_eri_simd.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>

namespace libaoint::engine {

// Populate explicit PhmdCoreParams carried inside PhRotation::core (no TLS).
inline PhmdCoreParams make_phmd_core_params(const QuartetConfig& config) noexcept
{
    PhmdCoreParams p{};
    if (config.kernel != nullptr) {
        p.has_custom = true;
        p.kernel = config.kernel;
    } else {
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const double omega2 = normalize_rsh_scales(full_scale, erf_scale, omega);
        if (erf_scale != 0.0 || full_scale != 1.0) {
            p.has_custom = true;
            p.full_scale = full_scale;
            p.erf_scale = erf_scale;
            p.omega2 = omega2;
        }
    }
    return p;
}

// ========================================================================
// Pople-Hehre (PH) coordinate rotation setup.
//
// For a shell quartet (i,j|k,l) the bra IJ axis is chosen as the rotated
// z-axis, and y is placed perpendicular to both IJ and KL so that KL lies
// in the xz-plane. After rotation:
//   - I at (0,0,0), J at (0,0,rij)  (both on z-axis)
//   - K at xyzik (general; y-component nonzero)
//   - L at xyzik + (xzkl[0], 0, xzkl[1])  (in the same y-plane as K)
// and hence P (midpoint of I,J weighted by exponents) lies on the z-axis,
// so PA_x = PA_y = PB_x = PB_y = 0; QC_y = QD_y = 0 (since K,L share a y).
//
// Clean-room implementation from the geometric definition (Ishimura & Nagase,
// Theor Chem Acc 120:185, 2008). out.rot is stored as the global->rotated
// matrix (its rows are the new x, y, z axes), so
//   v_rotated[a] = sum_b out.rot[a][b] * v_global[b].
// ========================================================================
template <class T>
inline void compute_ph_rotation(
    const T& xyz_i, const T& xyz_j,
    const T& xyz_k, const T& xyz_l,
    PhRotation& out) noexcept
{
    out.core = {};

    double ij[3], kl[3], ik[3];
    for (int a = 0; a < 3; ++a) {
        ij[a] = xyz_j[a] - xyz_i[a];
        kl[a] = xyz_l[a] - xyz_k[a];
        ik[a] = xyz_k[a] - xyz_i[a];
    }

    const double len_ij2 = ij[0] * ij[0] + ij[1] * ij[1] + ij[2] * ij[2];
    const double len_kl2 = kl[0] * kl[0] + kl[1] * kl[1] + kl[2] * kl[2];
    const double len_ik2 = ik[0] * ik[0] + ik[1] * ik[1] + ik[2] * ik[2];

    // Re-orthogonalize candidate unit y against unit z = (zx, zy, zz) via one
    // Gram-Schmidt step so |y . z| <= O(eps_mach) even when y came from a
    // nearly-collinear cross product (where 1/sin(phi) amplifies rounding).
    auto gs_reorth = [](double zx, double zy, double zz,
                        double& yx, double& yy, double& yz) noexcept -> bool {
        const double d = yx * zx + yy * zy + yz * zz;
        yx -= d * zx;
        yy -= d * zy;
        yz -= d * zz;
        const double yn2 = yx * yx + yy * yy + yz * yz;
        if (!(yn2 > 0.25)) return false;
        const double inv_yn = 1.0 / std::sqrt(yn2);
        yx *= inv_yn;
        yy *= inv_yn;
        yz *= inv_yn;
        return true;
    };

    auto perp_fallback = [&](double zx, double zy, double zz,
                             double& yx, double& yy, double& yz) noexcept {
        if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx * zx);
            yx = 0.0;      yy = zz * inv;   yz = -zy * inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz * zz);
            yx = zy * inv; yy = -zx * inv;  yz = 0.0;
        }
        (void)gs_reorth(zx, zy, zz, yx, yy, yz);
    };

    auto try_unit_cross = [&](double zx, double zy, double zz,
                              const double v[3], double len_v2,
                              double& yx, double& yy, double& yz) noexcept -> bool {
        yx = zy * v[2] - zz * v[1];
        yy = zz * v[0] - zx * v[2];
        yz = zx * v[1] - zy * v[0];
        const double cross_len2 = yx * yx + yy * yy + yz * yz;
        if (!(cross_len2 > 1.0e-30 * len_v2 && cross_len2 > 1.0e-300)) {
            return false;
        }
        const double inv_y = 1.0 / std::sqrt(cross_len2);
        yx *= inv_y;
        yy *= inv_y;
        yz *= inv_y;
        return gs_reorth(zx, zy, zz, yx, yy, yz);
    };

    // Pick unit y perpendicular to z=(zx,zy,zz) with ik lying in xz-plane (ik.y = 0).
    auto align_y_with_ik = [&](double zx, double zy, double zz,
                               double& yx, double& yy, double& yz) noexcept {
        if (!try_unit_cross(zx, zy, zz, ik, len_ik2, yx, yy, yz)) {
            perp_fallback(zx, zy, zz, yx, yy, yz);
        }
    };

    auto store_frame = [&](double xx, double xhy, double xhz,
                           double yx, double yy, double yz,
                           double zx, double zy, double zz,
                           double xzkl0, double xzkl1,
                           double rij, double rkl) noexcept {
        out.xyzik[0] = ik[0] * xx  + ik[1] * xhy + ik[2] * xhz;
        out.xyzik[1] = ik[0] * yx  + ik[1] * yy  + ik[2] * yz;
        out.xyzik[2] = ik[0] * zx  + ik[1] * zy  + ik[2] * zz;
        out.xzkl[0] = xzkl0;
        out.xzkl[1] = xzkl1;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = rij;
        out.rkl = rkl;
    };

    if (len_ij2 == 0.0 && len_kl2 > 0.0) {
        const double rkl = std::sqrt(len_kl2);
        const double inv_kl = 1.0 / rkl;
        const double zx = kl[0] * inv_kl, zy = kl[1] * inv_kl, zz = kl[2] * inv_kl;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;
        store_frame(xx, xhy, xhz, yx, yy, yz, zx, zy, zz, 0.0, rkl, 0.0, rkl);
        return;
    }

    if (len_ij2 > 0.0 && len_kl2 == 0.0) {
        // Concentric ket: KL == 0 so azimuth around z = unit(IJ) is free; align y = unit(z x IK).
        const double rij = std::sqrt(len_ij2);
        const double inv_ij = 1.0 / rij;
        const double zx = ij[0] * inv_ij, zy = ij[1] * inv_ij, zz = ij[2] * inv_ij;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;
        store_frame(xx, xhy, xhz, yx, yy, yz, zx, zy, zz, 0.0, 0.0, rij, 0.0);
        return;
    }

    if (len_ij2 == 0.0 && len_kl2 == 0.0) {
        // 1-centre (AA|AA) or 2-centre concentric (AA|CC)
        if (ik[1] == 0.0 || !(len_ik2 > 1.0e-300)) {
            out.xyzik[0] = ik[0]; out.xyzik[1] = ik[1]; out.xyzik[2] = ik[2];
            out.xzkl[0] = 0.0; out.xzkl[1] = 0.0;
            out.rot[0][0] = 1.0; out.rot[0][1] = 0.0; out.rot[0][2] = 0.0;
            out.rot[1][0] = 0.0; out.rot[1][1] = 1.0; out.rot[1][2] = 0.0;
            out.rot[2][0] = 0.0; out.rot[2][1] = 0.0; out.rot[2][2] = 1.0;
            out.rij = 0.0; out.rkl = 0.0;
            return;
        }
        const double rik = std::sqrt(len_ik2);
        const double inv_ik = 1.0 / rik;
        const double zx = ik[0] * inv_ik, zy = ik[1] * inv_ik, zz = ik[2] * inv_ik;
        double yx, yy, yz;
        perp_fallback(zx, zy, zz, yx, yy, yz);
        const double xx  = yy * zz - yz * zy;
        const double xhy = yz * zx - yx * zz;
        const double xhz = yx * zy - yy * zx;
        out.xyzik[0] = 0.0;
        out.xyzik[1] = 0.0;
        out.xyzik[2] = rik;
        out.xzkl[0] = 0.0;
        out.xzkl[1] = 0.0;
        out.rot[0][0] = xx;  out.rot[0][1] = xhy; out.rot[0][2] = xhz;
        out.rot[1][0] = yx;  out.rot[1][1] = yy;  out.rot[1][2] = yz;
        out.rot[2][0] = zx;  out.rot[2][1] = zy;  out.rot[2][2] = zz;
        out.rij = 0.0;
        out.rkl = 0.0;
        return;
    }

    const double rij = std::sqrt(len_ij2);
    const double inv_ij = 1.0 / rij;
    const double zx = ij[0] * inv_ij, zy = ij[1] * inv_ij, zz = ij[2] * inv_ij;

    const double rkl = std::sqrt(len_kl2);

    double yx, yy, yz;
    if (!try_unit_cross(zx, zy, zz, kl, len_kl2, yx, yy, yz)) {
        // KL is (anti)parallel to IJ to machine precision: align y = unit(z x IK)
        // so IK lies in the xz-plane.
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
    }

    const double xx  = yy * zz - yz * zy;
    const double xhy = yz * zx - yx * zz;
    const double xhz = yx * zy - yy * zx;
    const double xzkl0 = kl[0] * xx + kl[1] * xhy + kl[2] * xhz;
    const double xzkl1 = kl[0] * zx + kl[1] * zy  + kl[2] * zz;
    store_frame(xx, xhy, xhz, yx, yy, yz, zx, zy, zz, xzkl0, xzkl1, rij, rkl);
}

inline bool ph_rotation_is_identity(const double rot[3][3]) noexcept
{
    return rotation_is_identity(rot);
}

inline bool centers_are_coplanar(
    const std::array<double, 3>& A, const std::array<double, 3>& B,
    const std::array<double, 3>& C, const std::array<double, 3>& D) noexcept
{
    const double ux = B[0] - A[0], uy = B[1] - A[1], uz = B[2] - A[2];
    const double vx = D[0] - C[0], vy = D[1] - C[1], vz = D[2] - C[2];
    const double wx = C[0] - A[0], wy = C[1] - A[1], wz = C[2] - A[2];
    const double cx = uy * vz - uz * vy;
    const double cy = uz * vx - ux * vz;
    const double cz = ux * vy - uy * vx;
    const double c2 = cx * cx + cy * cy + cz * cz;
    const double u2 = ux * ux + uy * uy + uz * uz;
    const double v2 = vx * vx + vy * vy + vz * vz;
    if (c2 <= 1.0e-24 * u2 * v2) return true;
    const double w2 = wx * wx + wy * wy + wz * wz;
    const double det = cx * wx + cy * wy + cz * wz;
    return (det * det) <= 1.0e-28 * c2 * (u2 + v2 + w2);
}

// Canonical PH+MD ordering: la >= lb, lc >= ld, (la+lb) >= (lc+ld),
// ties broken by la >= lc.
struct PhmdCanon {
    bool swap_ab = false;
    bool swap_cd = false;
    bool swap_bk = false;
    std::array<int, 4> pos{0, 1, 2, 3};  // input position at canonical slot k
    std::array<int, 4> l{};              // canonical angular momenta
};

inline PhmdCanon canonicalize_phmd(const std::array<int, 4>& l) noexcept
{
    PhmdCanon c;
    c.swap_ab = l[0] < l[1];
    c.swap_cd = l[2] < l[3];
    int A = c.swap_ab ? 1 : 0, B = c.swap_ab ? 0 : 1;
    int C = c.swap_cd ? 3 : 2, D = c.swap_cd ? 2 : 3;
    const auto L = [&](int i) noexcept { return l[static_cast<std::size_t>(i)]; };
    c.swap_bk = (L(A) + L(B)) < (L(C) + L(D)) ||
                ((L(A) + L(B)) == (L(C) + L(D)) && L(A) < L(C));
    if (c.swap_bk) {
        std::swap(A, C);
        std::swap(B, D);
    }
    c.pos = {A, B, C, D};
    c.l = {L(A), L(B), L(C), L(D)};
    return c;
}

inline void reorder_from_pos_dims(
    const std::array<int, 4>& pos,
    const std::array<int, 4>& dims_in,
    const std::array<int, 4>& dims_can,
    const double* __restrict__ can,
    double* __restrict__ out) noexcept
{
    const int na = dims_in[0], nb = dims_in[1], nc = dims_in[2], nd = dims_in[3];
    const std::size_t c_strides[4] = {
        static_cast<std::size_t>(dims_can[1]) * dims_can[2] * dims_can[3],
        static_cast<std::size_t>(dims_can[2]) * dims_can[3],
        static_cast<std::size_t>(dims_can[3]),
        1u,
    };
    std::size_t in_stride[4]{};
    for (int k = 0; k < 4; ++k) {
        in_stride[static_cast<std::size_t>(pos[static_cast<std::size_t>(k)])] = c_strides[k];
    }
    const std::size_t sa = in_stride[0], sb = in_stride[1], sc = in_stride[2], sd = in_stride[3];

    const std::size_t ncd = static_cast<std::size_t>(nc) * nd;
    const std::size_t nbcd = static_cast<std::size_t>(nb) * ncd;
    if ((na <= 1 || sa == nbcd) && (nb <= 1 || sb == ncd) &&
        (nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        std::memcpy(out, can, static_cast<std::size_t>(na) * nbcd * sizeof(double));
        return;
    }
    if (pos[0] == 2 && pos[1] == 3 && pos[2] == 0 && pos[3] == 1) {
        const std::size_t nab = static_cast<std::size_t>(na) * nb;
        for (std::size_t ab = 0; ab < nab; ++ab) {
            double* __restrict__ drow = out + ab * ncd;
            for (std::size_t cd = 0; cd < ncd; ++cd) {
                drow[cd] = can[cd * nab + ab];
            }
        }
        return;
    }
    if ((nc <= 1 || sc == static_cast<std::size_t>(nd)) && (nd <= 1 || sd == 1u)) {
        double* __restrict__ dst = out;
        for (int ia = 0; ia < na; ++ia) {
            const std::size_t oa = static_cast<std::size_t>(ia) * sa;
            for (int ib = 0; ib < nb; ++ib) {
                std::memcpy(dst, can + oa + static_cast<std::size_t>(ib) * sb, ncd * sizeof(double));
                dst += ncd;
            }
        }
        return;
    }

    double* __restrict__ dst = out;
    for (int ia = 0; ia < na; ++ia) {
        const std::size_t oa = static_cast<std::size_t>(ia) * sa;
        for (int ib = 0; ib < nb; ++ib) {
            const std::size_t oab = oa + static_cast<std::size_t>(ib) * sb;
            for (int ic = 0; ic < nc; ++ic) {
                const double* __restrict__ src = can + oab + static_cast<std::size_t>(ic) * sc;
                if (sd == 1u) {
                    std::memcpy(dst, src, static_cast<std::size_t>(nd) * sizeof(double));
                } else {
                    for (int id = 0; id < nd; ++id) {
                        dst[id] = src[static_cast<std::size_t>(id) * sd];
                    }
                }
                dst += nd;
            }
        }
    }
}

inline void reorder_from_canonical_dims(
    bool swap_ab, bool swap_cd, bool swap_bk,
    const std::array<int, 4>& dims_in,
    const std::array<int, 4>& dims_can,
    const double* __restrict__ can,
    double* __restrict__ out) noexcept
{
    int A = swap_ab ? 1 : 0, B = swap_ab ? 0 : 1;
    int C = swap_cd ? 3 : 2, D = swap_cd ? 2 : 3;
    if (swap_bk) {
        std::swap(A, C);
        std::swap(B, D);
    }
    reorder_from_pos_dims({A, B, C, D}, dims_in, dims_can, can, out);
}

}  // namespace libaoint::engine
