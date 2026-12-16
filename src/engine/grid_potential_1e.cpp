// SPDX-License-Identifier: Apache-2.0
//
// Arbitrary-grid electrostatic potential engine (`int1e_grids` equivalent):
// thin driver over the unified Hermite Coulomb 1e core in `md_1e_coulomb_internal.hpp`.

#include "grid_potential_1e.hpp"

#include "axis_transform.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "md_1e_coulomb_internal.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::engine {

namespace {

using md_1e::Attenuation;
using md_1e::detail::ChargeBatchPack;
using md_1e::detail::HermitePair1ePool;
using md_1e::detail::HermiteTables;
using md_1e::detail::choose_1e_deriv_center;
using md_1e::detail::contract_coulomb_1e_d0;
using md_1e::detail::contract_coulomb_1e_d1;
using md_1e::detail::contract_coulomb_1e_d2;
using md_1e::detail::eval_coulomb_1e_batch_r;
using md_1e::detail::hermite_tables;
using md_1e::detail::kMaxAngularMomentum;
using md_1e::detail::kMaxHermite;
using md_1e::detail::kMaxLTotal;
using md_1e::detail::validate_shell;

struct GridPotentialScratch {
    HermitePair1ePool pool;
    std::array<Vec4d, kMaxHermite> r4_a{};
    std::array<Vec4d, kMaxHermite> r4_b{};
    std::array<Vec8d, kMaxHermite> r8_a{};
    std::array<Vec8d, kMaxHermite> r8_b{};
    std::vector<Vec8d> t1_8;
    std::vector<Vec4d> t1_4;
    std::vector<Vec8d> acc8;
    std::vector<Vec4d> acc4;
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
        throw am_limit_exceeded(
            "one-electron derivative of order " + std::to_string(deriv_order) +
            " of angular momentum " + std::to_string(l) +
            " requires shells beyond the integral engine limit " +
            std::to_string(kMaxAngularMomentum));
    }
}

inline std::size_t grid_hess_idx(int P, int Q) noexcept
{
    return static_cast<std::size_t>(tri_index(9, std::min(P, Q), std::max(P, Q)));
}

void build_grid_active_set_map(int deriv_order, int X, std::size_t map_out[21]) noexcept
{
    if (deriv_order == 0) {
        map_out[0] = 0;
        return;
    }
    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            map_out[ax] = static_cast<std::size_t>(6 + ax);
            map_out[3 + ax] = static_cast<std::size_t>(3 * X + ax);
        }
        return;
    }
    int uv = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j, ++uv) {
            map_out[uv] = grid_hess_idx(6 + i, 6 + j);
            map_out[15 + uv] = grid_hess_idx(3 * X + i, 3 * X + j);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            map_out[6 + 3 * i + j] = grid_hess_idx(3 * X + i, 6 + j);
        }
    }
}

void fill_grid_translational_invariance(
    int deriv_order,
    int X,
    std::size_t g0,
    std::size_t chunk_n,
    std::size_t ngrids,
    std::size_t out_size,
    double* out) noexcept
{
    if (deriv_order == 0) return;
    const int Y = 1 - X;
    const std::size_t len = chunk_n * out_size;
    auto slot = [&](std::size_t d) -> double* {
        return out + (d * ngrids + g0) * out_size;
    };

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            const double* __restrict__ dx = slot(static_cast<std::size_t>(3 * X + ax));
            const double* __restrict__ dg = slot(static_cast<std::size_t>(6 + ax));
            double* __restrict__ dy = slot(static_cast<std::size_t>(3 * Y + ax));
            for (std::size_t k = 0; k < len; ++k) dy[k] = -(dx[k] + dg[k]);
        }
        return;
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double* __restrict__ xg = slot(grid_hess_idx(3 * X + i, 6 + j));
            const double* __restrict__ gg = slot(grid_hess_idx(6 + i, 6 + j));
            const double* __restrict__ xx = slot(grid_hess_idx(3 * X + i, 3 * X + j));
            double* __restrict__ yg = slot(grid_hess_idx(3 * Y + i, 6 + j));
            double* __restrict__ xy = slot(grid_hess_idx(3 * X + i, 3 * Y + j));
            for (std::size_t k = 0; k < len; ++k) {
                const double xgv = xg[k];
                yg[k] = -(xgv + gg[k]);
                xy[k] = -(xx[k] + xgv);
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            const double* __restrict__ xy_ji = slot(grid_hess_idx(3 * X + j, 3 * Y + i));
            const double* __restrict__ yg = slot(grid_hess_idx(3 * Y + i, 6 + j));
            double* __restrict__ yy = slot(grid_hess_idx(3 * Y + i, 3 * Y + j));
            for (std::size_t k = 0; k < len; ++k) yy[k] = -(xy_ji[k] + yg[k]);
        }
    }
}

void compute_grid_potential_active_cartesian(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    int deriv_order,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const Attenuation& v,
    bool apply_norm,
    double* active_out,
    std::size_t out_grid_stride,
    const std::size_t* active_set_map,
    int& out_X)
{
    validate_shell(a);
    validate_shell(b);
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::invalid_argument("md_1e: grid potential deriv_order must be 0, 1 or 2");
    }
    if (a.l + b.l + deriv_order > kMaxLTotal ||
        std::min(a.l, b.l) + deriv_order > kMaxAngularMomentum) {
        throw am_limit_exceeded(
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

    const int la = a.l;
    const int lb = b.l;
    const int X = choose_1e_deriv_center(a, b, deriv_order);
    out_X = X;
    if (ngrids == 0) return;

    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t n_active = (deriv_order == 0) ? 1u : (deriv_order == 1 ? 6u : 21u);
    auto active_slot = [&](std::size_t a_idx, std::size_t g) -> double* {
        const std::size_t s_idx = (active_set_map != nullptr) ? active_set_map[a_idx] : a_idx;
        return active_out + (s_idx * out_grid_stride + g) * set;
    };

    const NormalizedRshOp rsh = NormalizedRshOp::from_scales(v.full, v.erf, v.omega);
    GridPotentialScratch& scr = grid_potential_scratch();
    scr.pool.build(a, b, X, deriv_order);
    const std::size_t npairs = scr.pool.size();
    if (npairs == 0 || rsh.is_zero()) {
        for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
            std::fill_n(active_slot(a_idx, 0), ngrids * set, 0.0);
        }
        return;
    }

    const int L_ext = la + lb + deriv_order;
    const int u_stride = L_ext + 1;
    const std::size_t t1_sz =
        (la == 0 && lb == 0)
            ? 0u
            : static_cast<std::size_t>(la + 1) * (lb + 1) *
                  static_cast<std::size_t>(u_stride * u_stride);
    const std::size_t n_t1 = (deriv_order == 0) ? 1u : (deriv_order == 1 ? 3u : 6u);

    if (ngrids >= 8) {
        if (scr.t1_8.size() < n_t1 * t1_sz) scr.t1_8.resize(n_t1 * t1_sz);
        if (scr.acc8.size() < n_active * set) scr.acc8.resize(n_active * set);
    }
    if ((ngrids & 7u) != 0u) {
        if (scr.t1_4.size() < n_t1 * t1_sz) scr.t1_4.resize(n_t1 * t1_sz);
        if (scr.acc4.size() < n_active * set) scr.acc4.resize(n_active * set);
    }

    const HermiteTables& H = hermite_tables();
    const bool need_corr = apply_norm && (la >= 2 || lb >= 2);
    const double* const shape_a = need_corr ? cartesian_component_corrections(la) : nullptr;
    const double* const shape_b = need_corr ? cartesian_component_corrections(lb) : nullptr;

    auto eval_batch = [&]<SimdReal Val>(
                          std::size_t g0, int nvalid,
                          Val* __restrict__ t1_buf,
                          Val* __restrict__ acc_buf,
                          Val* __restrict__ ra_buf,
                          Val* __restrict__ rb_buf) {
        constexpr int Lanes = simd_width_v<Val>;
        const auto pack = ChargeBatchPack<Val>::from_grids(a.center, b.center, grids + g0, nvalid);
        std::fill_n(acc_buf, n_active * set, Val(0.0));

        for (std::size_t p = 0; p < npairs; ++p) {
            const Val* R = eval_coulomb_1e_batch_r<Val>(
                L_ext, scr.pool.zeta[p], scr.pool.wa[p], scr.pool.wb[p],
                pack, rsh, H, ra_buf, rb_buf);
            if (deriv_order == 0) {
                contract_coulomb_1e_d0<Val>(la, lb, scr.pool, p, R, H, t1_buf, acc_buf);
            } else if (deriv_order == 1) {
                contract_coulomb_1e_d1<Val, true, true>(
                    la, lb, scr.pool, p, R, H, t1_buf, t1_sz, acc_buf, acc_buf + 3 * set);
            } else {
                contract_coulomb_1e_d2<Val, true, true>(
                    la, lb, scr.pool, p, R, H, t1_buf, t1_sz,
                    acc_buf, acc_buf + 6 * set, acc_buf + 15 * set);
            }
        }

        for (int ia = 0; ia < na; ++ia) {
            const double ca_corr = need_corr ? shape_a[ia] : 1.0;
            for (int ib = 0; ib < nb; ++ib) {
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                const Val c_ab(need_corr ? (ca_corr * shape_b[ib]) : 1.0);
                for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
                    Val val = acc_buf[a_idx * set + elem];
                    if (need_corr) val *= c_ab;
                    alignas(64) double lanes[Lanes];
                    simd_store(lanes, val);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        active_slot(a_idx, g0 + static_cast<std::size_t>(lane))[elem] = lanes[lane];
                    }
                }
            }
        }
    };

    std::size_t g0 = 0;
    for (; g0 + 8 <= ngrids; g0 += 8) {
        eval_batch.template operator()<Vec8d>(
            g0, 8, scr.t1_8.data(), scr.acc8.data(), scr.r8_a.data(), scr.r8_b.data());
    }
    for (; g0 < ngrids; g0 += 4) {
        const int nvalid = static_cast<int>(std::min<std::size_t>(4u, ngrids - g0));
        eval_batch.template operator()<Vec4d>(
            g0, nvalid, scr.t1_4.data(), scr.acc4.data(), scr.r4_a.data(), scr.r4_b.data());
    }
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
    if (grids == nullptr || out == nullptr) {
        throw std::invalid_argument(
            "compute_grid_potential_pair: grids and out must not be null when ngrids > 0");
    }

    const bool a_id =
        a.l == 0 || params.axis_modes[0] == ShellAxisMode::uniform_cartesian ||
        (a.l == 1 && params.axis_modes[0] == ShellAxisMode::xl_cartesian);
    const bool b_id =
        b.l == 0 || params.axis_modes[1] == ShellAxisMode::uniform_cartesian ||
        (b.l == 1 && params.axis_modes[1] == ShellAxisMode::xl_cartesian);
    const bool direct_out = a_id && b_id && params.prescale == 1.0;

    const int X_dir = choose_1e_deriv_center(a, b, deriv_order);
    std::size_t active_map[21];
    build_grid_active_set_map(deriv_order, X_dir, active_map);

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    if (out_size != 0 &&
        (ngrids > kMaxSz / out_size || nsets > kMaxSz / (ngrids * out_size))) {
        throw std::overflow_error("compute_grid_potential_pair: output buffer size overflow");
    }

    if (direct_out) {
        int out_X = X_dir;
        compute_grid_potential_active_cartesian(
            a, b, deriv_order, grids, ngrids, params.potential, /*apply_norm=*/true,
            out, ngrids, active_map, out_X);
        fill_grid_translational_invariance(deriv_order, out_X, 0, ngrids, ngrids, out_size, out);
        return;
    }

    const std::size_t n_active = (deriv_order == 0) ? 1u : (deriv_order == 1 ? 6u : 21u);
    const std::size_t cart_size =
        static_cast<std::size_t>(ncart(a.l)) * static_cast<std::size_t>(ncart(b.l));

    GridPotentialScratch& scr = grid_potential_scratch();
    constexpr std::size_t kChunk = 128;
    for (std::size_t g0 = 0; g0 < ngrids; g0 += kChunk) {
        const std::size_t chunk_n = std::min(kChunk, ngrids - g0);
        if (scr.cart.size() < n_active * chunk_n * cart_size) {
            scr.cart.resize(n_active * chunk_n * cart_size);
        }
        int out_X = X_dir;
        compute_grid_potential_active_cartesian(
            a, b, deriv_order, grids + g0, chunk_n, params.potential, /*apply_norm=*/false,
            scr.cart.data(), chunk_n, nullptr, out_X);
        for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
            const double* src = scr.cart.data() + a_idx * chunk_n * cart_size;
            double* dst = out + (active_map[a_idx] * ngrids + g0) * out_size;
            apply_global_xl_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1],
                static_cast<int>(chunk_n), 1, params.prescale, src, dst);
        }
        fill_grid_translational_invariance(
            deriv_order, out_X, g0, chunk_n, ngrids, out_size, out);
    }
}

}  // namespace libaoint::engine
