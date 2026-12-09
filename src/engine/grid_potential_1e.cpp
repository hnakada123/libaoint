// SPDX-License-Identifier: Apache-2.0
//
// Arbitrary-grid electrostatic potential engine (`int1e_grids` equivalent):
// SIMD-batched Hermite Coulomb kernel + `ShellAxisMode` / `prescale` pair driver.

#include "grid_potential_1e.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "md_1e_internal.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

using md_1e::Attenuation;
using md_1e::PointCharge;
using md_1e::detail::HermiteTables;
using md_1e::detail::PrimitivePair;
using md_1e::detail::apply_component_normalization;
using md_1e::detail::build_1d_shell_deriv_e;
using md_1e::detail::compute_e_coefficients;
using md_1e::detail::compute_r_integrals_simd;
using md_1e::detail::for_each_primitive_pair;
using md_1e::detail::hermite_tables;
using md_1e::detail::kMaxAngularMomentum;
using md_1e::detail::kMaxESize;
using md_1e::detail::kMaxHermite;
using md_1e::detail::kMaxLTotal;
using md_1e::detail::validate_shell;

struct GridPotentialScratch {
    std::array<std::array<double, kMaxESize>, 3> e;
    std::array<std::array<double, kMaxESize>, 3> de1;
    std::array<std::array<double, kMaxESize>, 3> de2;
    std::array<Simd, kMaxHermite> r_a;
    std::array<Simd, kMaxHermite> r_b;
    std::array<Vec8d, kMaxHermite> r8_a;
    std::array<Vec8d, kMaxHermite> r8_b;
    std::vector<double> cart;
};

GridPotentialScratch& grid_potential_scratch()
{
    return engine_scratch_slot<ScratchSlot::GridPotential, GridPotentialScratch>();
}

void require_grid_shiftable(int l, int deriv_order)
{
    if (l < 0 || l > kMaxAngularMomentum) {
        throw std::invalid_argument(
            "one-electron angular momentum " + std::to_string(l) +
            " is outside [0, " + std::to_string(kMaxAngularMomentum) + "]");
    }
    if (l + deriv_order > kMaxAngularMomentum) {
        throw std::length_error(
            "one-electron derivative of order " + std::to_string(deriv_order) +
            " of angular momentum " + std::to_string(l) +
            " requires shells beyond the integral engine limit " +
            std::to_string(kMaxAngularMomentum));
    }
}

template <class Value>
inline Value contract_hermite(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Value* R,
    const HermiteTables& H)
{
    Value sum(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* index = H.index[t][u];
            Value inner(0.0);
            for (int v = 0; v <= vmax; ++v) {
                inner += Value(ez[v]) * R[index[v]];
            }
            sum += Value(etu) * inner;
        }
    }
    return sum;
}

inline void contract_hermite_3shift(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Simd* R,
    const HermiteTables& H,
    Simd out3[3])
{
    Simd s0(0.0), s1(0.0), s2(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* base_idx = H.index[t][u];
            Simd in0(0.0), in1(0.0), in2(0.0);
            for (int v = 0; v <= vmax; ++v) {
                const Simd ezv(ez[v]);
                const auto h = static_cast<std::size_t>(base_idx[v]);
                in0 += ezv * R[H.shift1[0][h]];
                in1 += ezv * R[H.shift1[1][h]];
                in2 += ezv * R[H.shift1[2][h]];
            }
            const Simd vetu(etu);
            s0 += vetu * in0;
            s1 += vetu * in1;
            s2 += vetu * in2;
        }
    }
    out3[0] = s0;
    out3[1] = s1;
    out3[2] = s2;
}

inline void contract_hermite_6shift(
    const double* ex, int tmax,
    const double* ey, int umax,
    const double* ez, int vmax,
    const Simd* R,
    const HermiteTables& H,
    Simd out6[6])
{
    Simd s0(0.0), s1(0.0), s2(0.0), s3(0.0), s4(0.0), s5(0.0);
    for (int t = 0; t <= tmax; ++t) {
        const double et = ex[t];
        if (et == 0.0) continue;
        for (int u = 0; u <= umax; ++u) {
            const double etu = et * ey[u];
            if (etu == 0.0) continue;
            const short* base_idx = H.index[t][u];
            Simd in0(0.0), in1(0.0), in2(0.0), in3(0.0), in4(0.0), in5(0.0);
            for (int v = 0; v <= vmax; ++v) {
                const Simd ezv(ez[v]);
                const auto h = static_cast<std::size_t>(base_idx[v]);
                in0 += ezv * R[H.shift2[0][h]];
                in1 += ezv * R[H.shift2[1][h]];
                in2 += ezv * R[H.shift2[2][h]];
                in3 += ezv * R[H.shift2[3][h]];
                in4 += ezv * R[H.shift2[4][h]];
                in5 += ezv * R[H.shift2[5][h]];
            }
            const Simd vetu(etu);
            s0 += vetu * in0; s1 += vetu * in1; s2 += vetu * in2;
            s3 += vetu * in3; s4 += vetu * in4; s5 += vetu * in5;
        }
    }
    out6[0] = s0; out6[1] = s1; out6[2] = s2;
    out6[3] = s3; out6[4] = s4; out6[5] = s5;
}

}  // namespace

std::size_t grid_potential_deriv_set_count(int deriv_order)
{
    switch (deriv_order) {
    case 0: return 1;
    case 1: return 9;
    case 2: return 45;
    default:
        throw std::invalid_argument("grid potential derivative order must be 0, 1 or 2");
    }
}

namespace {

void compute_grid_potential_cartesian(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    int deriv_order,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const Attenuation& v,
    double* out)
{
    validate_shell(a);
    validate_shell(b);
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::invalid_argument("md_1e: grid potential deriv_order must be 0, 1 or 2");
    }
    if (a.l + b.l + deriv_order > kMaxLTotal ||
        std::min(a.l, b.l) + deriv_order > kMaxAngularMomentum) {
        throw std::length_error(
            "md_1e: grid potential derivative exceeds supported angular momentum");
    }
    if (ngrids > 0 && grids == nullptr) {
        throw std::invalid_argument("md_1e: grids pointer must not be null when ngrids > 0");
    }
    for (std::size_t g = 0; g < ngrids; ++g) {
        if (!std::isfinite(grids[g][0]) || !std::isfinite(grids[g][1]) ||
            !std::isfinite(grids[g][2])) {
            throw std::invalid_argument("md_1e: grid coordinates must be finite");
        }
    }
    if (ngrids == 0) return;

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t nsets = deriv_order == 0 ? 1u : (deriv_order == 1 ? 9u : 45u);
    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    GridPotentialScratch& scr = grid_potential_scratch();

    auto grid_slot = [&](std::size_t d, std::size_t g) -> double* {
        return out + (d * ngrids + g) * set;
    };
    auto hess_slot = [&](int P, int Q, std::size_t g) -> double* {
        const int p = std::min(P, Q);
        const int q = std::max(P, Q);
        return grid_slot(static_cast<std::size_t>(tri_index(9, p, q)), g);
    };

    const int X = (a.l <= b.l) ? 0 : 1;
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? deriv_order : 0);
    const int jmax = b.l + (X == 1 ? deriv_order : 0);
    const int L_ext = a.l + b.l + deriv_order;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;

    constexpr std::size_t kGridChunk = 64;
    for (std::size_t g_chunk = 0; g_chunk < ngrids; g_chunk += kGridChunk) {
        const std::size_t chunk_n = std::min(kGridChunk, ngrids - g_chunk);
        for (std::size_t d = 0; d < nsets; ++d) {
            std::fill_n(grid_slot(d, g_chunk), chunk_n * set, 0.0);
        }

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
            for (int ax = 0; ax < 3; ++ax) {
                const auto axs = static_cast<std::size_t>(ax);
                compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs],
                                       scr.e[axs].data());
                if (deriv_order >= 1) {
                    build_1d_shell_deriv_e(
                        a.l, b.l, X, deriv_order, alpha_X, stride_i, stride_j,
                        scr.e[axs].data(), scr.de1[axs].data(),
                        deriv_order >= 2 ? scr.de2[axs].data() : nullptr);
                }
            }

            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            const double neg_pref = -prefactor;
            const double* const e_ax[3] = {scr.e[0].data(), scr.e[1].data(), scr.e[2].data()};
            const double* const de1_ax[3] = {scr.de1[0].data(), scr.de1[1].data(), scr.de1[2].data()};
            const double* const de2_ax[3] = {scr.de2[0].data(), scr.de2[1].data(), scr.de2[2].data()};

            std::size_t g0 = 0;
            if (deriv_order == 0) {
                for (; g0 + 8 <= chunk_n; g0 += 8) {
                    PointCharge batch8[8];
                    for (int lane = 0; lane < 8; ++lane) {
                        batch8[lane] = {-1.0, grids[g_chunk + g0 + static_cast<std::size_t>(lane)], 0.0};
                    }
                    const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                        L_ext, pair.zeta, pair.center, batch8, 8, v,
                        scr.r8_a.data(), scr.r8_b.data());
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const Vec8d val = contract_hermite<Vec8d>(
                                e_ax[0] + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                                e_ax[1] + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                                e_ax[2] + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                                R8, H);
                            alignas(64) double lanes[8];
                            val.store(lanes);
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            for (int lane = 0; lane < 8; ++lane) {
                                grid_slot(0, g_chunk + g0 + static_cast<std::size_t>(lane))[elem] +=
                                    prefactor * lanes[lane];
                            }
                        }
                    }
                }
            }
            for (; g0 < chunk_n; g0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, chunk_n - g0));
                PointCharge batch[kSimdW];
                for (int lane = 0; lane < nvalid; ++lane) {
                    batch[lane] = {-1.0, grids[g_chunk + g0 + static_cast<std::size_t>(lane)], 0.0};
                }
                const Simd* R = compute_r_integrals_simd<Simd>(
                    L_ext, pair.zeta, pair.center, batch, nvalid, v,
                    scr.r_a.data(), scr.r_b.data());

                if (deriv_order == 0) {
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const Simd val = contract_hermite<Simd>(
                                e_ax[0] + ca.lx * stride_i + cb.lx * stride_j, ca.lx + cb.lx,
                                e_ax[1] + ca.ly * stride_i + cb.ly * stride_j, ca.ly + cb.ly,
                                e_ax[2] + ca.lz * stride_i + cb.lz * stride_j, ca.lz + cb.lz,
                                R, H);
                            alignas(32) double lanes[kSimdW];
                            val.store(lanes);
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            for (int lane = 0; lane < nvalid; ++lane) {
                                grid_slot(0, g_chunk + g0 + static_cast<std::size_t>(lane))[elem] +=
                                    prefactor * lanes[lane];
                            }
                        }
                    }
                } else if (deriv_order == 1) {
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int ox = ca.lx * stride_i + cb.lx * stride_j;
                            const int oy = ca.ly * stride_i + cb.ly * stride_j;
                            const int oz = ca.lz * stride_i + cb.lz * stride_j;
                            const int tx = ca.lx + cb.lx, ty = ca.ly + cb.ly, tz = ca.lz + cb.lz;
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                            Simd dg3[3];
                            contract_hermite_3shift(
                                e_ax[0] + ox, tx, e_ax[1] + oy, ty, e_ax[2] + oz, tz, R, H, dg3);
                            Simd dx3[3];
                            dx3[0] = contract_hermite<Simd>(
                                de1_ax[0] + ox, tx + 1, e_ax[1] + oy, ty, e_ax[2] + oz, tz, R, H);
                            dx3[1] = contract_hermite<Simd>(
                                e_ax[0] + ox, tx, de1_ax[1] + oy, ty + 1, e_ax[2] + oz, tz, R, H);
                            dx3[2] = contract_hermite<Simd>(
                                e_ax[0] + ox, tx, e_ax[1] + oy, ty, de1_ax[2] + oz, tz + 1, R, H);

                            for (int ax = 0; ax < 3; ++ax) {
                                alignas(32) double gl[kSimdW], xl[kSimdW];
                                dg3[ax].store(gl);
                                dx3[ax].store(xl);
                                for (int lane = 0; lane < nvalid; ++lane) {
                                    const std::size_t gg =
                                        g_chunk + g0 + static_cast<std::size_t>(lane);
                                    grid_slot(static_cast<std::size_t>(6 + ax), gg)[elem] +=
                                        neg_pref * gl[lane];
                                    grid_slot(static_cast<std::size_t>(3 * X + ax), gg)[elem] +=
                                        prefactor * xl[lane];
                                }
                            }
                        }
                    }
                } else {
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int off[3] = {
                                ca.lx * stride_i + cb.lx * stride_j,
                                ca.ly * stride_i + cb.ly * stride_j,
                                ca.lz * stride_i + cb.lz * stride_j,
                            };
                            const int tmax[3] = {ca.lx + cb.lx, ca.ly + cb.ly, ca.lz + cb.lz};
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;

                            Simd gg6[6];
                            contract_hermite_6shift(
                                e_ax[0] + off[0], tmax[0],
                                e_ax[1] + off[1], tmax[1],
                                e_ax[2] + off[2], tmax[2],
                                R, H, gg6);
                            int uv = 0;
                            for (int i = 0; i < 3; ++i) {
                                for (int j = i; j < 3; ++j, ++uv) {
                                    alignas(32) double lanes[kSimdW];
                                    gg6[uv].store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(6 + i, 6 + j, gg)[elem] +=
                                            prefactor * lanes[lane];
                                    }
                                }
                            }

                            for (int i = 0; i < 3; ++i) {
                                Simd xg3[3];
                                contract_hermite_3shift(
                                    (i == 0 ? de1_ax[0] : e_ax[0]) + off[0],
                                    tmax[0] + (i == 0 ? 1 : 0),
                                    (i == 1 ? de1_ax[1] : e_ax[1]) + off[1],
                                    tmax[1] + (i == 1 ? 1 : 0),
                                    (i == 2 ? de1_ax[2] : e_ax[2]) + off[2],
                                    tmax[2] + (i == 2 ? 1 : 0),
                                    R, H, xg3);
                                for (int j = 0; j < 3; ++j) {
                                    alignas(32) double lanes[kSimdW];
                                    xg3[j].store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(3 * X + i, 6 + j, gg)[elem] +=
                                            neg_pref * lanes[lane];
                                    }
                                }
                            }

                            for (int i = 0; i < 3; ++i) {
                                for (int j = i; j < 3; ++j) {
                                    const double* ex_use = e_ax[0] + off[0];
                                    const double* ey_use = e_ax[1] + off[1];
                                    const double* ez_use = e_ax[2] + off[2];
                                    int tx = tmax[0], ty = tmax[1], tz = tmax[2];
                                    if (i == j) {
                                        if (i == 0) { ex_use = de2_ax[0] + off[0]; tx += 2; }
                                        if (i == 1) { ey_use = de2_ax[1] + off[1]; ty += 2; }
                                        if (i == 2) { ez_use = de2_ax[2] + off[2]; tz += 2; }
                                    } else {
                                        if (i == 0 || j == 0) { ex_use = de1_ax[0] + off[0]; tx += 1; }
                                        if (i == 1 || j == 1) { ey_use = de1_ax[1] + off[1]; ty += 1; }
                                        if (i == 2 || j == 2) { ez_use = de1_ax[2] + off[2]; tz += 1; }
                                    }
                                    const Simd xxv = contract_hermite<Simd>(
                                        ex_use, tx, ey_use, ty, ez_use, tz, R, H);
                                    alignas(32) double lanes[kSimdW];
                                    xxv.store(lanes);
                                    for (int lane = 0; lane < nvalid; ++lane) {
                                        const std::size_t gg =
                                            g_chunk + g0 + static_cast<std::size_t>(lane);
                                        hess_slot(3 * X + i, 3 * X + j, gg)[elem] +=
                                            prefactor * lanes[lane];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });

        for (std::size_t g0 = 0; g0 < chunk_n; ++g0) {
            const std::size_t g = g_chunk + g0;
            if (deriv_order == 0) {
                apply_component_normalization(a.l, b.l, grid_slot(0, g));
            } else if (deriv_order == 1) {
                for (int ax = 0; ax < 3; ++ax) {
                    apply_component_normalization(a.l, b.l, grid_slot(static_cast<std::size_t>(3 * X + ax), g));
                    apply_component_normalization(a.l, b.l, grid_slot(static_cast<std::size_t>(6 + ax), g));
                    const double* dx = grid_slot(static_cast<std::size_t>(3 * X + ax), g);
                    const double* dg = grid_slot(static_cast<std::size_t>(6 + ax), g);
                    double* dy = grid_slot(static_cast<std::size_t>(3 * Y + ax), g);
                    for (std::size_t k = 0; k < set; ++k) dy[k] = -(dx[k] + dg[k]);
                }
            } else {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        apply_component_normalization(a.l, b.l, hess_slot(6 + i, 6 + j, g));
                        apply_component_normalization(a.l, b.l, hess_slot(3 * X + i, 3 * X + j, g));
                    }
                    for (int j = 0; j < 3; ++j) {
                        apply_component_normalization(a.l, b.l, hess_slot(3 * X + i, 6 + j, g));
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const double* xg = hess_slot(3 * X + i, 6 + j, g);
                        const double* gg = hess_slot(6 + i, 6 + j, g);
                        double* yg = hess_slot(3 * Y + i, 6 + j, g);
                        for (std::size_t k = 0; k < set; ++k) yg[k] = -xg[k] - gg[k];
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const double* xx = hess_slot(3 * X + i, 3 * X + j, g);
                        const double* xg = hess_slot(3 * X + i, 6 + j, g);
                        double* xy = hess_slot(3 * X + i, 3 * Y + j, g);
                        for (std::size_t k = 0; k < set; ++k) xy[k] = -xx[k] - xg[k];
                    }
                }
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const double* xy_ji = hess_slot(3 * X + j, 3 * Y + i, g);
                        const double* yg = hess_slot(3 * Y + i, 6 + j, g);
                        double* yy = hess_slot(3 * Y + i, 3 * Y + j, g);
                        for (std::size_t k = 0; k < set; ++k) yy[k] = -xy_ji[k] - yg[k];
                    }
                }
            }
        }
    }
}

}  // namespace

void compute_grid_potential_pair(
    int deriv_order,
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const GridPotentialParams& params,
    double* out)
{
    const std::size_t nsets = grid_potential_deriv_set_count(deriv_order);
    require_grid_shiftable(a.l, deriv_order);
    require_grid_shiftable(b.l, deriv_order);
    if (ngrids == 0) return;

    const bool direct_out =
        params.axis_modes[0] == ShellAxisMode::uniform_cartesian &&
        params.axis_modes[1] == ShellAxisMode::uniform_cartesian &&
        params.prescale == 1.0;

    if (direct_out) {
        compute_grid_potential_cartesian(a, b, deriv_order, grids, ngrids, params.potential, out);
        return;
    }

    const std::size_t cart_size =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));
    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));

    GridPotentialScratch& scr = grid_potential_scratch();
    constexpr std::size_t kChunk = 64;
    for (std::size_t g0 = 0; g0 < ngrids; g0 += kChunk) {
        const std::size_t chunk_n = std::min(kChunk, ngrids - g0);
        scr.cart.resize(nsets * chunk_n * cart_size);
        compute_grid_potential_cartesian(
            a, b, deriv_order, grids + g0, chunk_n, params.potential, scr.cart.data());
        for (std::size_t d = 0; d < nsets; ++d) {
            const double* src = scr.cart.data() + d * chunk_n * cart_size;
            double* dst = out + (d * ngrids + g0) * out_size;
            transform_uniform_cart_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1],
                static_cast<int>(chunk_n), params.prescale, src, dst);
        }
    }
}

}  // namespace libaoint::engine
