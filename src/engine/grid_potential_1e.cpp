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
using md_1e::detail::HermiteTables;
using md_1e::detail::PrimitivePair;
using md_1e::detail::apply_component_normalization;
using md_1e::detail::build_1d_shell_deriv_e;
using md_1e::detail::compute_e_coefficients;
using md_1e::detail::for_each_primitive_pair;
using md_1e::detail::hermite_tables;
using md_1e::detail::kMaxAngularMomentum;
using md_1e::detail::kMaxESize;
using md_1e::detail::kMaxHermite;
using md_1e::detail::kMaxLTotal;
using md_1e::detail::validate_shell;

struct GridPotentialScratch {
    std::array<double, kMaxESize> e_tmp;
    std::array<double, kMaxESize> de1_tmp;
    std::array<double, kMaxESize> de2_tmp;
    std::vector<double> pair_zeta;
    std::vector<double> pair_pref;
    std::vector<std::array<double, 3>> pair_center;
    std::vector<double> e_pool;
    std::vector<double> de1_pool;
    std::vector<double> de2_pool;
    std::array<Simd, kMaxHermite> r_a;
    std::array<Simd, kMaxHermite> r_b;
    std::array<Vec8d, kMaxHermite> r8_a;
    std::array<Vec8d, kMaxHermite> r8_b;
    std::array<std::vector<Vec8d>, 6> t1_8;
    std::array<std::vector<Simd>, 6> t1_4;
    std::vector<Vec8d> acc8;
    std::vector<Simd> acc4;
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
inline void build_grid_t1_z(
    int la, int lb,
    int dv_extra,
    int r_vshift,
    int tu_extra,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1) noexcept
{
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    for (int iz = 0; iz <= la; ++iz) {
        for (int jz = 0; jz <= lb; ++jz) {
            const double* __restrict__ ez = ez_table + iz * stride_i + jz * stride_j;
            const int vmax = iz + jz + dv_extra;
            const int l_xy = (la - iz) + (lb - jz) + tu_extra;
            Value* __restrict__ dst_tu =
                T1 + static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ dst_u = dst_tu + t * u_stride;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u] + r_vshift;
                    Value acc = Value(ez[0]) * R[idx_v[0]];
                    for (int v = 1; v <= vmax; ++v) {
                        acc = simd_fmadd(Value(ez[v]), R[idx_v[v]], acc);
                    }
                    dst_u[u] = acc;
                }
            }
        }
    }
}

template <class Value>
inline void build_grid_t1_z_d1(
    int la, int lb,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const double* __restrict__ dez_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1_0,
    Value* __restrict__ T1_1,
    Value* __restrict__ T1_2) noexcept
{
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    for (int iz = 0; iz <= la; ++iz) {
        for (int jz = 0; jz <= lb; ++jz) {
            const int off_ij = iz * stride_i + jz * stride_j;
            const double* __restrict__ ez = ez_table + off_ij;
            const double* __restrict__ dez = dez_table + off_ij;
            const int vmax = iz + jz;
            const int l_xy = (la - iz) + (lb - jz);
            const std::size_t base_tu =
                static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            Value* __restrict__ dst0_tu = T1_0 + base_tu;
            Value* __restrict__ dst1_tu = T1_1 + base_tu;
            Value* __restrict__ dst2_tu = T1_2 + base_tu;

            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ d1 = dst1_tu + t * u_stride;
                Value* __restrict__ d2 = dst2_tu + t * u_stride;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u];
                    Value rv_curr = R[idx_v[0]];
                    Value rv_next = R[idx_v[1]];
                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv_curr;
                    Value acc1 = ez0 * rv_next;
                    Value acc2 = simd_fmadd(Value(dez[1]), rv_next, Value(dez[0]) * rv_curr);
                    for (int v = 1; v <= vmax; ++v) {
                        rv_curr = rv_next;
                        rv_next = R[idx_v[v + 1]];
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv_curr, acc0);
                        acc1 = simd_fmadd(ezv, rv_next, acc1);
                        acc2 = simd_fmadd(Value(dez[v + 1]), rv_next, acc2);
                    }
                    d0[u] = acc0;
                    d1[u] = acc1;
                    d2[u] = acc2;
                }
                const int u_hi = u_lim + 1;
                const short* __restrict__ idx_hi = H.index[t][u_hi];
                Value acc0 = Value(ez[0]) * R[idx_hi[0]];
                for (int v = 1; v <= vmax; ++v) {
                    acc0 = simd_fmadd(Value(ez[v]), R[idx_hi[v]], acc0);
                }
                d0[u_hi] = acc0;
            }
            {
                const int t_hi = l_xy + 1;
                const short* __restrict__ idx_hi = H.index[t_hi][0];
                Value acc0 = Value(ez[0]) * R[idx_hi[0]];
                for (int v = 1; v <= vmax; ++v) {
                    acc0 = simd_fmadd(Value(ez[v]), R[idx_hi[v]], acc0);
                }
                (dst0_tu + t_hi * u_stride)[0] = acc0;
            }
        }
    }
}

template <class Value>
inline void build_grid_t1_z_d2(
    int la, int lb,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const double* __restrict__ dez_table,
    const double* __restrict__ de2z_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1_0,
    Value* __restrict__ T1_1,
    Value* __restrict__ T1_2,
    Value* __restrict__ T1_3,
    Value* __restrict__ T1_4,
    Value* __restrict__ T1_5) noexcept
{
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    for (int iz = 0; iz <= la; ++iz) {
        for (int jz = 0; jz <= lb; ++jz) {
            const int off_ij = iz * stride_i + jz * stride_j;
            const double* __restrict__ ez = ez_table + off_ij;
            const double* __restrict__ dez = dez_table + off_ij;
            const double* __restrict__ de2z = de2z_table + off_ij;
            const int vmax = iz + jz;
            const int l_xy = (la - iz) + (lb - jz);
            const std::size_t base_tu =
                static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            Value* __restrict__ dst0_tu = T1_0 + base_tu;
            Value* __restrict__ dst1_tu = T1_1 + base_tu;
            Value* __restrict__ dst2_tu = T1_2 + base_tu;
            Value* __restrict__ dst3_tu = T1_3 + base_tu;
            Value* __restrict__ dst4_tu = T1_4 + base_tu;
            Value* __restrict__ dst5_tu = T1_5 + base_tu;

            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ d1 = dst1_tu + t * u_stride;
                Value* __restrict__ d2 = dst2_tu + t * u_stride;
                Value* __restrict__ d3 = dst3_tu + t * u_stride;
                Value* __restrict__ d4 = dst4_tu + t * u_stride;
                Value* __restrict__ d5 = dst5_tu + t * u_stride;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u];
                    Value rv[kMaxLTotal + 1];
                    for (int v = 0; v <= vmax + 2; ++v) rv[v] = R[idx_v[v]];

                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv[0];
                    Value acc1 = ez0 * rv[1];
                    Value acc2 = ez0 * rv[2];
                    for (int v = 1; v <= vmax; ++v) {
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv[v], acc0);
                        acc1 = simd_fmadd(ezv, rv[v + 1], acc1);
                        acc2 = simd_fmadd(ezv, rv[v + 2], acc2);
                    }

                    const Value dez0(dez[0]);
                    Value acc3 = dez0 * rv[0];
                    Value acc4 = dez0 * rv[1];
                    for (int v = 1; v <= vmax + 1; ++v) {
                        const Value dezv(dez[v]);
                        acc3 = simd_fmadd(dezv, rv[v], acc3);
                        acc4 = simd_fmadd(dezv, rv[v + 1], acc4);
                    }

                    Value acc5 = Value(de2z[0]) * rv[0];
                    for (int v = 1; v <= vmax + 2; ++v) {
                        acc5 = simd_fmadd(Value(de2z[v]), rv[v], acc5);
                    }

                    d0[u] = acc0;
                    d1[u] = acc1;
                    d2[u] = acc2;
                    d3[u] = acc3;
                    d4[u] = acc4;
                    d5[u] = acc5;
                }
                {
                    const int u1 = u_lim + 1;
                    const short* __restrict__ idx_1 = H.index[t][u1];
                    Value rv_curr = R[idx_1[0]];
                    Value rv_next = R[idx_1[1]];
                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv_curr;
                    Value acc1 = ez0 * rv_next;
                    Value acc3 = simd_fmadd(Value(dez[1]), rv_next, Value(dez[0]) * rv_curr);
                    for (int v = 1; v <= vmax; ++v) {
                        rv_curr = rv_next;
                        rv_next = R[idx_1[v + 1]];
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv_curr, acc0);
                        acc1 = simd_fmadd(ezv, rv_next, acc1);
                        acc3 = simd_fmadd(Value(dez[v + 1]), rv_next, acc3);
                    }
                    d0[u1] = acc0;
                    d1[u1] = acc1;
                    d3[u1] = acc3;
                }
                {
                    const int u2 = u_lim + 2;
                    const short* __restrict__ idx_2 = H.index[t][u2];
                    Value acc0 = Value(ez[0]) * R[idx_2[0]];
                    for (int v = 1; v <= vmax; ++v) {
                        acc0 = simd_fmadd(Value(ez[v]), R[idx_2[v]], acc0);
                    }
                    d0[u2] = acc0;
                }
            }
            {
                const int t1 = l_xy + 1;
                Value* __restrict__ d0 = dst0_tu + t1 * u_stride;
                Value* __restrict__ d1 = dst1_tu + t1 * u_stride;
                Value* __restrict__ d3 = dst3_tu + t1 * u_stride;
                {
                    const short* __restrict__ idx_1 = H.index[t1][0];
                    Value rv_curr = R[idx_1[0]];
                    Value rv_next = R[idx_1[1]];
                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv_curr;
                    Value acc1 = ez0 * rv_next;
                    Value acc3 = simd_fmadd(Value(dez[1]), rv_next, Value(dez[0]) * rv_curr);
                    for (int v = 1; v <= vmax; ++v) {
                        rv_curr = rv_next;
                        rv_next = R[idx_1[v + 1]];
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv_curr, acc0);
                        acc1 = simd_fmadd(ezv, rv_next, acc1);
                        acc3 = simd_fmadd(Value(dez[v + 1]), rv_next, acc3);
                    }
                    d0[0] = acc0;
                    d1[0] = acc1;
                    d3[0] = acc3;
                }
                {
                    const short* __restrict__ idx_2 = H.index[t1][1];
                    Value acc0 = Value(ez[0]) * R[idx_2[0]];
                    for (int v = 1; v <= vmax; ++v) {
                        acc0 = simd_fmadd(Value(ez[v]), R[idx_2[v]], acc0);
                    }
                    d0[1] = acc0;
                }
            }
            {
                const int t2 = l_xy + 2;
                const short* __restrict__ idx_2 = H.index[t2][0];
                Value acc0 = Value(ez[0]) * R[idx_2[0]];
                for (int v = 1; v <= vmax; ++v) {
                    acc0 = simd_fmadd(Value(ez[v]), R[idx_2[v]], acc0);
                }
                (dst0_tu + t2 * u_stride)[0] = acc0;
            }
        }
    }
}

inline bool all_grid_lanes_ge(const Vec4d& tv, double thresh) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    return _mm256_movemask_pd(_mm256_cmp_pd(tv.raw(), _mm256_set1_pd(thresh), _CMP_GE_OQ)) == 0xF;
#else
    alignas(32) double tmp[4];
    tv.store(tmp);
    return tmp[0] >= thresh && tmp[1] >= thresh && tmp[2] >= thresh && tmp[3] >= thresh;
#endif
}

inline bool all_grid_lanes_ge(const Vec8d& tv, double thresh) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return _mm512_cmp_pd_mask(tv.raw(), _mm512_set1_pd(thresh), _CMP_GE_OQ) == 0xFF;
#else
    return all_grid_lanes_ge(tv.lo(), thresh) && all_grid_lanes_ge(tv.hi(), thresh);
#endif
}

// Specialized SIMD Hermite Coulomb R^0_tuv evaluator for pure point-grid batches
// (charge = -1, zeta_grid = 0) with preloaded SIMD grid coordinates and direct
// all-lane far-field asymptotic Boys recurrence when T >= 40 + 3 * L.
template <class Vec>
inline const Vec* compute_grid_r_integrals_simd(
    int L, double zeta,
    const std::array<double, 3>& P,
    const Vec& gx_v, const Vec& gy_v, const Vec& gz_v,
    const Vec& valid_mask_v, bool full_batch,
    bool with_full, double v_full,
    bool has_global_erf, double v_erf, double inv_omega2,
    double asymp_t_min,
    const HermiteTables& H,
    Vec* __restrict__ r_buf_a,
    Vec* __restrict__ r_buf_b) noexcept
{
    const Vec pcv[3] = {Vec(P[0]) - gx_v, Vec(P[1]) - gy_v, Vec(P[2]) - gz_v};
    const Vec d2_v = simd_fmadd(pcv[0], pcv[0], simd_fmadd(pcv[1], pcv[1], pcv[2] * pcv[2]));
    const Vec Tv = Vec(zeta) * d2_v;

    const double theta2 = has_global_erf ? (1.0 / (1.0 + zeta * inv_omega2)) : 0.0;
    const bool with_erf = has_global_erf && (theta2 > 0.0);

    Vec r000_v[kMaxLTotal + 1];
    Vec Fv[kBoysMaxM + 1];

    if (with_full) {
        const Vec fac0 = full_batch ? Vec(v_full) : (valid_mask_v * Vec(v_full));
        if (all_grid_lanes_ge(Tv, asymp_t_min)) {
            const Vec invT = Vec(1.0) / Tv;
            const Vec neg_z_invT = Vec(-zeta) * invT;
            Vec rm = fac0 * (Vec(0.5) * simd_sqrt(Vec(kPi) * invT));
            r000_v[0] = rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * Vec(static_cast<double>(2 * m + 1))) * neg_z_invT;
                r000_v[m + 1] = rm;
            }
        } else {
            boys_func_exact_simd(Tv, L, Fv);
            Vec factor = fac0;
            const Vec neg2z(-2.0 * zeta);
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = factor * Fv[m];
                factor *= neg2z;
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) r000_v[m] = Vec(0.0);
    }

    if (with_erf) {
        const Vec Te_v = Vec(theta2) * Tv;
        const double erf_s = v_erf * std::sqrt(theta2);
        const Vec fac0 = full_batch ? Vec(erf_s) : (valid_mask_v * Vec(erf_s));
        if (all_grid_lanes_ge(Te_v, asymp_t_min)) {
            const Vec invTe = Vec(1.0) / Te_v;
            const Vec neg_ze_invTe = Vec(-zeta * theta2) * invTe;
            Vec rm = fac0 * (Vec(0.5) * simd_sqrt(Vec(kPi) * invTe));
            r000_v[0] += rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * Vec(static_cast<double>(2 * m + 1))) * neg_ze_invTe;
                r000_v[m + 1] += rm;
            }
        } else {
            boys_func_exact_simd(Te_v, L, Fv);
            Vec factor = fac0;
            const Vec neg2z(-2.0 * zeta * theta2);
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(factor, Fv[m], r000_v[m]);
                factor *= neg2z;
            }
        }
    }

    return eval_tetrahedral_hermite_r(L, H, r000_v, pcv, r_buf_a, r_buf_b);
}

template <class Value>
inline Value grid_dot_1d(
    const double* __restrict__ e,
    const Value* __restrict__ u,
    int tmax) noexcept
{
    Value acc = Value(e[0]) * u[0];
    for (int t = 1; t <= tmax; ++t) {
        acc += Value(e[t]) * u[t];
    }
    return acc;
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

// Evaluates ONLY the `n_active` independent normalized Cartesian derivative
// sets (`1` for d0, `6` for d1: [dg0..2, dX0..2], `21` for d2: [gg0..5, xg0..8,
// xx0..5]) into `active_out[(a_idx * ngrids + g) * set + elem]`, plus returns
// `X = (a.l <= b.l ? 0 : 1)` via `out_X`.
inline int choose_grid_deriv_center(
    const md_eri::Shell& a, const md_eri::Shell& b, int deriv_order) noexcept
{
    if (a.l < b.l) return 0;
    if (a.l > b.l) return 1;
    if (deriv_order > 0 && a.center != b.center) {
        return (md_1e::detail::shell_max_exponent(a) <= md_1e::detail::shell_max_exponent(b)) ? 0 : 1;
    }
    return 0;
}

void compute_grid_potential_active_cartesian(
    const md_eri::Shell& a,
    const md_eri::Shell& b,
    int deriv_order,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    const Attenuation& v,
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

    const int la = a.l;
    const int lb = b.l;
    const int X = choose_grid_deriv_center(a, b, deriv_order);
    out_X = X;
    if (ngrids == 0) return;

    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t n_active = (deriv_order == 0) ? 1u : (deriv_order == 1 ? 6u : 21u);
    const auto& comps_a = md_eri::cartesian_components(la);
    const auto& comps_b = md_eri::cartesian_components(lb);
    const HermiteTables& H = hermite_tables();
    GridPotentialScratch& scr = grid_potential_scratch();

    const int imax = la + (X == 0 ? deriv_order : 0);
    const int jmax = lb + (X == 1 ? deriv_order : 0);
    const int L_ext = la + lb + deriv_order;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const std::size_t e_base_sz = static_cast<std::size_t>(la + 1) * stride_i;

    scr.pair_zeta.clear();
    scr.pair_pref.clear();
    scr.pair_center.clear();
    scr.e_pool.clear();
    scr.de1_pool.clear();
    scr.de2_pool.clear();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
        scr.pair_zeta.push_back(pair.zeta);
        scr.pair_pref.push_back((2.0 * kPi / pair.zeta) * pair.scale);
        scr.pair_center.push_back(pair.center);

        const std::size_t base = scr.e_pool.size();
        scr.e_pool.resize(base + 3 * e_base_sz);
        if (deriv_order >= 1) scr.de1_pool.resize(base + 3 * e_base_sz);
        if (deriv_order >= 2) scr.de2_pool.resize(base + 3 * e_base_sz);

        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            compute_e_coefficients(
                imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs], scr.e_tmp.data());
            std::copy_n(scr.e_tmp.data(), e_base_sz, scr.e_pool.data() + base + axs * e_base_sz);
            if (deriv_order >= 1) {
                const double two_mu = 4.0 * pair.alpha * pair.beta * pair.sigma;
                build_1d_shell_deriv_e(
                    la, lb, X, deriv_order, alpha_X, stride_i, stride_j,
                    scr.e_tmp.data(), scr.de1_tmp.data(),
                    deriv_order >= 2 ? scr.de2_tmp.data() : nullptr,
                    two_mu);
                std::copy_n(
                    scr.de1_tmp.data(), e_base_sz, scr.de1_pool.data() + base + axs * e_base_sz);
                if (deriv_order >= 2) {
                    std::copy_n(scr.de2_tmp.data(), e_base_sz,
                                scr.de2_pool.data() + base + axs * e_base_sz);
                }
            }
        }
    });

    const std::size_t npairs = scr.pair_zeta.size();
    auto active_slot = [&](std::size_t a_idx, std::size_t g) -> double* {
        const std::size_t s_idx = (active_set_map != nullptr) ? active_set_map[a_idx] : a_idx;
        return active_out + (s_idx * out_grid_stride + g) * set;
    };
    if (npairs == 0) {
        for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
            std::fill_n(active_slot(a_idx, 0), ngrids * set, 0.0);
        }
        return;
    }

    const int u_stride = L_ext + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = lb + 1;
    const std::size_t t1_sz =
        static_cast<std::size_t>(la + 1) * (lb + 1) * static_cast<std::size_t>(tu_stride);
    const int n_t1 = (deriv_order == 0) ? 1 : (deriv_order == 1 ? 3 : 6);
    const bool use_vec8 = true;

    if (use_vec8 && ngrids >= 8) {
        if (la > 0 || lb > 0) {
            for (int k = 0; k < n_t1; ++k) {
                if (scr.t1_8[static_cast<std::size_t>(k)].size() < t1_sz) {
                    scr.t1_8[static_cast<std::size_t>(k)].resize(t1_sz);
                }
            }
        }
        if (scr.acc8.size() < n_active * set) scr.acc8.resize(n_active * set);
    }
    if (!use_vec8 || (ngrids & 7u) != 0u) {
        if (la > 0 || lb > 0) {
            for (int k = 0; k < n_t1; ++k) {
                if (scr.t1_4[static_cast<std::size_t>(k)].size() < t1_sz) {
                    scr.t1_4[static_cast<std::size_t>(k)].resize(t1_sz);
                }
            }
        }
        if (scr.acc4.size() < n_active * set) scr.acc4.resize(n_active * set);
    }

    const bool need_corr = (la >= 2 || lb >= 2);
    const double* const shape_a = need_corr ? cartesian_component_corrections(la) : nullptr;
    const double* const shape_b = need_corr ? cartesian_component_corrections(lb) : nullptr;

    const bool has_global_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double inv_omega2 = has_global_erf ? (1.0 / (v.omega * v.omega)) : 0.0;
    const bool with_full = (v.full != 0.0);
    const double asymp_t_min = 40.0 + 3.0 * static_cast<double>(L_ext);

    auto eval_batch = [&]<class Val, int Lanes>(
                          std::size_t g0, int nvalid,
                          std::array<std::vector<Val>, 6>& t1_arr,
                          Val* __restrict__ acc_buf,
                          Val* __restrict__ ra_buf,
                          Val* __restrict__ rb_buf) {
        alignas(64) double gx_arr[Lanes], gy_arr[Lanes], gz_arr[Lanes], mask_arr[Lanes];
        for (int lane = 0; lane < Lanes; ++lane) {
            const auto& gp = grids[g0 + static_cast<std::size_t>(lane < nvalid ? lane : 0)];
            gx_arr[lane] = gp[0];
            gy_arr[lane] = gp[1];
            gz_arr[lane] = gp[2];
            mask_arr[lane] = (lane < nvalid) ? 1.0 : 0.0;
        }
        const Val gx_v = Val::load(gx_arr);
        const Val gy_v = Val::load(gy_arr);
        const Val gz_v = Val::load(gz_arr);
        const Val valid_mask_v = Val::load(mask_arr);
        const bool full_batch = (nvalid == Lanes);

        for (std::size_t k = 0; k < n_active * set; ++k) acc_buf[k] = Val(0.0);

        if (la == 0 && lb == 0) {
            for (std::size_t p = 0; p < npairs; ++p) {
                const Val* R = compute_grid_r_integrals_simd<Val>(
                    L_ext, scr.pair_zeta[p], scr.pair_center[p],
                    gx_v, gy_v, gz_v, valid_mask_v, full_batch,
                    with_full, v.full, has_global_erf, v.erf, inv_omega2,
                    asymp_t_min, H, ra_buf, rb_buf);
                const double pref = scr.pair_pref[p];
                const Val pref_v(pref);
                if (deriv_order == 0) {
                    acc_buf[0] += pref_v * R[0];
                } else if (deriv_order == 1) {
                    const Val neg_pref_v(-pref);
                    const std::size_t pbase = p * 3 * e_base_sz;
                    const double* const dex = scr.de1_pool.data() + pbase;
                    const double* const dey = dex + e_base_sz;
                    const double* const dez = dey + e_base_sz;
                    acc_buf[0] += neg_pref_v * R[1];
                    acc_buf[1] += neg_pref_v * R[2];
                    acc_buf[2] += neg_pref_v * R[3];
                    acc_buf[3] += pref_v * (Val(dex[0]) * R[0] + Val(dex[1]) * R[1]);
                    acc_buf[4] += pref_v * (Val(dey[0]) * R[0] + Val(dey[1]) * R[2]);
                    acc_buf[5] += pref_v * (Val(dez[0]) * R[0] + Val(dez[1]) * R[3]);
                } else {
                    const Val neg_pref_v(-pref);
                    const std::size_t pbase = p * 3 * e_base_sz;
                    const double* const dex = scr.de1_pool.data() + pbase;
                    const double* const dey = dex + e_base_sz;
                    const double* const dez = dey + e_base_sz;
                    const double* const de2x = scr.de2_pool.data() + pbase;
                    const double* const de2y = de2x + e_base_sz;
                    const double* const de2z = de2y + e_base_sz;

                    for (int k = 0; k < 6; ++k) acc_buf[k] += pref_v * R[4 + k];

                    const Val dex0(dex[0]), dex1(dex[1]);
                    const Val dey0(dey[0]), dey1(dey[1]);
                    const Val dez0(dez[0]), dez1(dez[1]);
                    acc_buf[6]  += neg_pref_v * (dex0 * R[1] + dex1 * R[4]);
                    acc_buf[7]  += neg_pref_v * (dex0 * R[2] + dex1 * R[5]);
                    acc_buf[8]  += neg_pref_v * (dex0 * R[3] + dex1 * R[6]);
                    acc_buf[9]  += neg_pref_v * (dey0 * R[1] + dey1 * R[5]);
                    acc_buf[10] += neg_pref_v * (dey0 * R[2] + dey1 * R[7]);
                    acc_buf[11] += neg_pref_v * (dey0 * R[3] + dey1 * R[8]);
                    acc_buf[12] += neg_pref_v * (dez0 * R[1] + dez1 * R[6]);
                    acc_buf[13] += neg_pref_v * (dez0 * R[2] + dez1 * R[8]);
                    acc_buf[14] += neg_pref_v * (dez0 * R[3] + dez1 * R[9]);

                    acc_buf[15] += pref_v * (Val(de2x[0]) * R[0] + Val(de2x[1]) * R[1] + Val(de2x[2]) * R[4]);
                    acc_buf[16] += pref_v * (dex0 * (dey0 * R[0] + dey1 * R[2]) + dex1 * (dey0 * R[1] + dey1 * R[5]));
                    acc_buf[17] += pref_v * (dex0 * (dez0 * R[0] + dez1 * R[3]) + dex1 * (dez0 * R[1] + dez1 * R[6]));
                    acc_buf[18] += pref_v * (Val(de2y[0]) * R[0] + Val(de2y[1]) * R[2] + Val(de2y[2]) * R[7]);
                    acc_buf[19] += pref_v * (dey0 * (dez0 * R[0] + dez1 * R[3]) + dey1 * (dez0 * R[2] + dez1 * R[8]));
                    acc_buf[20] += pref_v * (Val(de2z[0]) * R[0] + Val(de2z[1]) * R[3] + Val(de2z[2]) * R[9]);
                }
            }
        } else {
            Val* const T1_0 = t1_arr[0].data();
            Val* const T1_1 = (deriv_order >= 1) ? t1_arr[1].data() : nullptr;
            Val* const T1_2 = (deriv_order >= 1) ? t1_arr[2].data() : nullptr;
            Val* const T1_3 = (deriv_order >= 2) ? t1_arr[3].data() : nullptr;
            Val* const T1_4 = (deriv_order >= 2) ? t1_arr[4].data() : nullptr;
            Val* const T1_5 = (deriv_order >= 2) ? t1_arr[5].data() : nullptr;

            for (std::size_t p = 0; p < npairs; ++p) {
                const Val* R = compute_grid_r_integrals_simd<Val>(
                    L_ext, scr.pair_zeta[p], scr.pair_center[p],
                    gx_v, gy_v, gz_v, valid_mask_v, full_batch,
                    with_full, v.full, has_global_erf, v.erf, inv_omega2,
                    asymp_t_min, H, ra_buf, rb_buf);

                const double pref = scr.pair_pref[p];
                const Val pref_v(pref);
                const Val neg_pref_v(-pref);

                const std::size_t pbase = p * 3 * e_base_sz;
                const double* const ex = scr.e_pool.data() + pbase;
                const double* const ey = ex + e_base_sz;
                const double* const ez = ey + e_base_sz;

                if (deriv_order == 0) {
                    build_grid_t1_z<Val>(
                        la, lb, 0, 0, 0, stride_i, stride_j, u_stride, ez, R, H, T1_0);
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                            const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                            const Val* __restrict__ t1_tu =
                                T1_0 + static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                            const int tx = ca.lx + cb.lx;
                            const int ty = ca.ly + cb.ly;

                            Val sum(0.0);
                            for (int t = 0; t <= tx; ++t) {
                                const Val* __restrict__ t1_u = t1_tu + t * u_stride;
                                Val in_u = Val(ey_ab[0]) * t1_u[0];
                                for (int u = 1; u <= ty; ++u) {
                                    in_u += Val(ey_ab[u]) * t1_u[u];
                                }
                                sum += Val(ex_ab[t]) * in_u;
                            }
                            acc_buf[static_cast<std::size_t>(ia) * nb + ib] += pref_v * sum;
                        }
                    }
                } else if (deriv_order == 1) {
                    const double* const dex = scr.de1_pool.data() + pbase;
                    const double* const dey = dex + e_base_sz;
                    const double* const dez = dey + e_base_sz;

                    build_grid_t1_z_d1<Val>(
                        la, lb, stride_i, stride_j, u_stride, ez, dez, R, H, T1_0, T1_1, T1_2);

                    Val* const acc_dg0 = acc_buf + 0 * set;
                    Val* const acc_dg1 = acc_buf + 1 * set;
                    Val* const acc_dg2 = acc_buf + 2 * set;
                    Val* const acc_dx0 = acc_buf + 3 * set;
                    Val* const acc_dx1 = acc_buf + 4 * set;
                    Val* const acc_dx2 = acc_buf + 5 * set;

                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int ox = ca.lx * stride_i + cb.lx * stride_j;
                            const int oy = ca.ly * stride_i + cb.ly * stride_j;
                            const int tx = ca.lx + cb.lx;
                            const int ty = ca.ly + cb.ly;
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            const std::size_t z_off =
                                static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;

                            const double* __restrict__ ex_ab = ex + ox;
                            const double* __restrict__ dex_ab = dex + ox;
                            const double* __restrict__ ey_ab = ey + oy;
                            const double* __restrict__ dey_ab = dey + oy;

                            const Val* __restrict__ t1_0 = T1_0 + z_off;
                            const Val* __restrict__ t1_z = T1_1 + z_off;
                            const Val* __restrict__ t1_dz = T1_2 + z_off;

                            Val U0[kMaxLTotal + 1];
                            Val dg_y(0.0), dg_z(0.0), dx_y(0.0), dx_z(0.0);
                            for (int t = 0; t <= tx; ++t) {
                                const Val* __restrict__ r0 = t1_0 + t * u_stride;
                                const Val* __restrict__ rz = t1_z + t * u_stride;
                                const Val* __restrict__ rdz = t1_dz + t * u_stride;
                                Val u0 = Val(ey_ab[0]) * r0[0];
                                Val uy = Val(ey_ab[0]) * r0[1];
                                Val uz = Val(ey_ab[0]) * rz[0];
                                Val udey = Val(dey_ab[0]) * r0[0];
                                Val udez = Val(ey_ab[0]) * rdz[0];
                                for (int u = 1; u <= ty; ++u) {
                                    const Val eyv(ey_ab[u]);
                                    u0 += eyv * r0[u];
                                    uy += eyv * r0[u + 1];
                                    uz += eyv * rz[u];
                                    udey += Val(dey_ab[u]) * r0[u];
                                    udez += eyv * rdz[u];
                                }
                                udey += Val(dey_ab[ty + 1]) * r0[ty + 1];
                                U0[t] = u0;
                                const Val exv(ex_ab[t]);
                                dg_y += exv * uy;
                                dg_z += exv * uz;
                                dx_y += exv * udey;
                                dx_z += exv * udez;
                            }
                            {
                                const Val* __restrict__ r0_hi = t1_0 + (tx + 1) * u_stride;
                                Val u0_hi = Val(ey_ab[0]) * r0_hi[0];
                                for (int u = 1; u <= ty; ++u) {
                                    u0_hi += Val(ey_ab[u]) * r0_hi[u];
                                }
                                U0[tx + 1] = u0_hi;
                            }

                            acc_dg0[elem] += neg_pref_v * grid_dot_1d<Val>(ex_ab, U0 + 1, tx);
                            acc_dg1[elem] += neg_pref_v * dg_y;
                            acc_dg2[elem] += neg_pref_v * dg_z;
                            acc_dx0[elem] += pref_v * grid_dot_1d<Val>(dex_ab, U0, tx + 1);
                            acc_dx1[elem] += pref_v * dx_y;
                            acc_dx2[elem] += pref_v * dx_z;
                        }
                    }
                } else {
                    const double* const dex = scr.de1_pool.data() + pbase;
                    const double* const dey = dex + e_base_sz;
                    const double* const dez = dey + e_base_sz;
                    const double* const de2x = scr.de2_pool.data() + pbase;
                    const double* const de2y = de2x + e_base_sz;
                    const double* const de2z = de2y + e_base_sz;

                    build_grid_t1_z_d2<Val>(
                        la, lb, stride_i, stride_j, u_stride, ez, dez, de2z, R, H,
                        T1_0, T1_1, T1_2, T1_3, T1_4, T1_5);

                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const int ox = ca.lx * stride_i + cb.lx * stride_j;
                            const int oy = ca.ly * stride_i + cb.ly * stride_j;
                            const int tx = ca.lx + cb.lx;
                            const int ty = ca.ly + cb.ly;
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            const std::size_t z_off =
                                static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;

                            const double* __restrict__ ex_ab = ex + ox;
                            const double* __restrict__ dex_ab = dex + ox;
                            const double* __restrict__ de2x_ab = de2x + ox;
                            const double* __restrict__ ey_ab = ey + oy;
                            const double* __restrict__ dey_ab = dey + oy;
                            const double* __restrict__ de2y_ab = de2y + oy;

                            const Val* __restrict__ t1_0 = T1_0 + z_off;
                            const Val* __restrict__ t1_z1 = T1_1 + z_off;
                            const Val* __restrict__ t1_z2 = T1_2 + z_off;
                            const Val* __restrict__ t1_dz1 = T1_3 + z_off;
                            const Val* __restrict__ t1_dzz = T1_4 + z_off;
                            const Val* __restrict__ t1_dz2 = T1_5 + z_off;

                            Val U0[kMaxLTotal + 1];
                            Val U0_u1[kMaxLTotal + 1];
                            Val Uz1[kMaxLTotal + 1];
                            Val Ud0[kMaxLTotal + 1];
                            Val U_dz1[kMaxLTotal + 1];

                            Val gg_yy(0.0), gg_yz(0.0), gg_zz(0.0);
                            Val xg_11(0.0), xg_12(0.0), xg_21(0.0), xg_22(0.0);
                            Val xx_11(0.0), xx_12(0.0), xx_22(0.0);

                            for (int t = 0; t <= tx; ++t) {
                                const Val* __restrict__ r0 = t1_0 + t * u_stride;
                                const Val* __restrict__ rz1 = t1_z1 + t * u_stride;
                                const Val* __restrict__ rz2 = t1_z2 + t * u_stride;
                                const Val* __restrict__ rdz1 = t1_dz1 + t * u_stride;
                                const Val* __restrict__ rdzz = t1_dzz + t * u_stride;
                                const Val* __restrict__ rdz2 = t1_dz2 + t * u_stride;

                                Val u0(0.0), u0_1(0.0), u0_2(0.0);
                                Val uz1(0.0), uz1_1(0.0), uz2(0.0);
                                Val u_dz1(0.0), u_dz1_1(0.0), u_dzz(0.0), u_dz2(0.0);
                                for (int u = 0; u <= ty; ++u) {
                                    const Val eyv(ey_ab[u]);
                                    u0 += eyv * r0[u];
                                    u0_1 += eyv * r0[u + 1];
                                    u0_2 += eyv * r0[u + 2];
                                    uz1 += eyv * rz1[u];
                                    uz1_1 += eyv * rz1[u + 1];
                                    uz2 += eyv * rz2[u];
                                    u_dz1 += eyv * rdz1[u];
                                    u_dz1_1 += eyv * rdz1[u + 1];
                                    u_dzz += eyv * rdzz[u];
                                    u_dz2 += eyv * rdz2[u];
                                }
                                Val ud0(0.0), ud0_1(0.0), udz1(0.0), ud_dz1(0.0);
                                for (int u = 0; u <= ty + 1; ++u) {
                                    const Val deyv(dey_ab[u]);
                                    ud0 += deyv * r0[u];
                                    ud0_1 += deyv * r0[u + 1];
                                    udz1 += deyv * rz1[u];
                                    ud_dz1 += deyv * rdz1[u];
                                }
                                Val ud2_0(0.0);
                                for (int u = 0; u <= ty + 2; ++u) {
                                    ud2_0 += Val(de2y_ab[u]) * r0[u];
                                }

                                U0[t] = u0;
                                U0_u1[t] = u0_1;
                                Uz1[t] = uz1;
                                Ud0[t] = ud0;
                                U_dz1[t] = u_dz1;

                                const Val exv(ex_ab[t]);
                                gg_yy += exv * u0_2;
                                gg_yz += exv * uz1_1;
                                gg_zz += exv * uz2;
                                xg_11 += exv * ud0_1;
                                xg_12 += exv * udz1;
                                xg_21 += exv * u_dz1_1;
                                xg_22 += exv * u_dzz;
                                xx_11 += exv * ud2_0;
                                xx_12 += exv * ud_dz1;
                                xx_22 += exv * u_dz2;
                            }
                            {
                                const int t1 = tx + 1;
                                const Val* __restrict__ r0 = t1_0 + t1 * u_stride;
                                const Val* __restrict__ rz1 = t1_z1 + t1 * u_stride;
                                const Val* __restrict__ rdz1 = t1_dz1 + t1 * u_stride;
                                Val u0(0.0), u0_1(0.0), uz1(0.0), u_dz1(0.0);
                                for (int u = 0; u <= ty; ++u) {
                                    const Val eyv(ey_ab[u]);
                                    u0 += eyv * r0[u];
                                    u0_1 += eyv * r0[u + 1];
                                    uz1 += eyv * rz1[u];
                                    u_dz1 += eyv * rdz1[u];
                                }
                                Val ud0(0.0);
                                for (int u = 0; u <= ty + 1; ++u) {
                                    ud0 += Val(dey_ab[u]) * r0[u];
                                }
                                U0[t1] = u0;
                                U0_u1[t1] = u0_1;
                                Uz1[t1] = uz1;
                                Ud0[t1] = ud0;
                                U_dz1[t1] = u_dz1;
                            }
                            {
                                const int t2 = tx + 2;
                                const Val* __restrict__ r0 = t1_0 + t2 * u_stride;
                                Val u0(0.0);
                                for (int u = 0; u <= ty; ++u) {
                                    u0 += Val(ey_ab[u]) * r0[u];
                                }
                                U0[t2] = u0;
                            }

                            acc_buf[0 * set + elem] += pref_v * grid_dot_1d<Val>(ex_ab, U0 + 2, tx);
                            acc_buf[1 * set + elem] += pref_v * grid_dot_1d<Val>(ex_ab, U0_u1 + 1, tx);
                            acc_buf[2 * set + elem] += pref_v * grid_dot_1d<Val>(ex_ab, Uz1 + 1, tx);
                            acc_buf[3 * set + elem] += pref_v * gg_yy;
                            acc_buf[4 * set + elem] += pref_v * gg_yz;
                            acc_buf[5 * set + elem] += pref_v * gg_zz;

                            acc_buf[6 * set + elem] += neg_pref_v * grid_dot_1d<Val>(dex_ab, U0 + 1, tx + 1);
                            acc_buf[7 * set + elem] += neg_pref_v * grid_dot_1d<Val>(dex_ab, U0_u1, tx + 1);
                            acc_buf[8 * set + elem] += neg_pref_v * grid_dot_1d<Val>(dex_ab, Uz1, tx + 1);
                            acc_buf[9 * set + elem] += neg_pref_v * grid_dot_1d<Val>(ex_ab, Ud0 + 1, tx);
                            acc_buf[10 * set + elem] += neg_pref_v * xg_11;
                            acc_buf[11 * set + elem] += neg_pref_v * xg_12;
                            acc_buf[12 * set + elem] += neg_pref_v * grid_dot_1d<Val>(ex_ab, U_dz1 + 1, tx);
                            acc_buf[13 * set + elem] += neg_pref_v * xg_21;
                            acc_buf[14 * set + elem] += neg_pref_v * xg_22;

                            acc_buf[15 * set + elem] += pref_v * grid_dot_1d<Val>(de2x_ab, U0, tx + 2);
                            acc_buf[16 * set + elem] += pref_v * grid_dot_1d<Val>(dex_ab, Ud0, tx + 1);
                            acc_buf[17 * set + elem] += pref_v * grid_dot_1d<Val>(dex_ab, U_dz1, tx + 1);
                            acc_buf[18 * set + elem] += pref_v * xx_11;
                            acc_buf[19 * set + elem] += pref_v * xx_12;
                            acc_buf[20 * set + elem] += pref_v * xx_22;
                        }
                    }
                }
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
                    val.store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        active_slot(a_idx, g0 + static_cast<std::size_t>(lane))[elem] = lanes[lane];
                    }
                }
            }
        }
    };

    std::size_t g0 = 0;
    if (use_vec8) {
        for (; g0 + 8 <= ngrids; g0 += 8) {
            eval_batch.template operator()<Vec8d, 8>(
                g0, 8, scr.t1_8, scr.acc8.data(), scr.r8_a.data(), scr.r8_b.data());
        }
    }
    for (; g0 < ngrids; g0 += kSimdW) {
        const int nvalid = static_cast<int>(std::min<std::size_t>(kSimdW, ngrids - g0));
        eval_batch.template operator()<Simd, kSimdW>(
            g0, nvalid, scr.t1_4, scr.acc4.data(), scr.r_a.data(), scr.r_b.data());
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
    (void)grid_potential_deriv_set_count(deriv_order);
    require_grid_shiftable(a.l, deriv_order);
    require_grid_shiftable(b.l, deriv_order);
    if (ngrids == 0) return;

    const bool a_id =
        a.l == 0 || params.axis_modes[0] == ShellAxisMode::uniform_cartesian ||
        (a.l == 1 && params.axis_modes[0] == ShellAxisMode::xl_cartesian);
    const bool b_id =
        b.l == 0 || params.axis_modes[1] == ShellAxisMode::uniform_cartesian ||
        (b.l == 1 && params.axis_modes[1] == ShellAxisMode::xl_cartesian);
    const bool direct_out = a_id && b_id && params.prescale == 1.0;

    const int X_dir = choose_grid_deriv_center(a, b, deriv_order);
    std::size_t active_map[21];
    build_grid_active_set_map(deriv_order, X_dir, active_map);

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(a.l, params.axis_modes[0])) *
        static_cast<std::size_t>(axis_output_dim(b.l, params.axis_modes[1]));

    if (direct_out) {
        int out_X = X_dir;
        compute_grid_potential_active_cartesian(
            a, b, deriv_order, grids, ngrids, params.potential, out, ngrids, active_map, out_X);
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
            a, b, deriv_order, grids + g0, chunk_n, params.potential,
            scr.cart.data(), chunk_n, nullptr, out_X);
        for (std::size_t a_idx = 0; a_idx < n_active; ++a_idx) {
            const double* src = scr.cart.data() + a_idx * chunk_n * cart_size;
            double* dst = out + (active_map[a_idx] * ngrids + g0) * out_size;
            transform_uniform_cart_pair_batch_to_modes(
                a.l, b.l, params.axis_modes[0], params.axis_modes[1],
                static_cast<int>(chunk_n), params.prescale, src, dst);
        }
        fill_grid_translational_invariance(
            deriv_order, out_X, g0, chunk_n, ngrids, out_size, out);
    }
}

}  // namespace libaoint::engine
