// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared Hermite Coulomb 1-electron core (`md_1e_nuclear.cpp`,
// `md_1e_opvop.cpp`, and `grid_potential_1e.cpp`):
//   - precomputed primitive-pair 1D Hermite expansion pool (`HermitePair1ePool`)
//   - unified 4/8-lane SIMD Hermite Coulomb R^0_{tuv} evaluator (point charges,
//     finite Gaussian nuclei, arbitrary grid points, RSH, and far-field
//     asymptotic Boys recurrence on both full and erf terms)
//   - unified Stage-1 Z builders and 3-stage sum-factorized contractions for
//     deriv_order = 0, 1, 2 across `double`, `Vec4d`, and `Vec8d`
//   - SIMD-to-scalar reduction and per-charge lane unpack helpers.

#include "md_1e_internal.hpp"

#include "boys_exact_simd.hpp"
#include "hermite.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::engine::md_1e::detail {

// Hermite expansion coefficients E^{ij}_t, i, j <= 6, t <= 12.
inline constexpr int kMaxESize =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) * (2 * kMaxAngularMomentum + 1);  // 637

// Hermite Coulomb integrals R_tuv with t + u + v <= 12.
inline constexpr int num_hermite(int order) noexcept
{
    return num_tetrahedral_hermite(order);
}

inline constexpr int kMaxHermite = num_hermite(kMaxLTotal);  // 455
using HermiteTables = TetrahedralHermiteTables<kMaxLTotal, /*WithShifts=*/true>;

inline const HermiteTables& hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxLTotal, /*WithShifts=*/true>();
}

inline void build_1d_shell_deriv_e(
    int la, int lb, int X, int max_order, double alpha_X,
    int stride_i, int stride_j,
    const double* E, double* dE1, double* dE2,
    double two_mu) noexcept
{
    const double two_a = 2.0 * alpha_X;
    const double four_a2 = two_a * two_a;
    const int step = (X == 0) ? stride_i : stride_j;
    for (int ia = 0; ia <= la; ++ia) {
        for (int ib = 0; ib <= lb; ++ib) {
            const int base = ia * stride_i + ib * stride_j;
            const int lsum = ia + ib;
            const int pwr = (X == 0) ? ia : ib;
            const double* ep1 = E + base + step;
            const double* em1 = (pwr > 0) ? (E + base - step) : nullptr;
            for (int t = 0; t <= lsum + 1; ++t) {
                double v1 = two_a * ep1[t];
                if (pwr > 0 && t <= lsum - 1) v1 -= static_cast<double>(pwr) * em1[t];
                dE1[base + t] = v1;
            }
            if (max_order >= 2 && dE2 != nullptr) {
                const double* ep2 = E + base + 2 * step;
                const double* e0 = E + base;
                const double* em2 = (pwr >= 2) ? (E + base - 2 * step) : nullptr;
                const double mid_c = two_a * static_cast<double>(2 * pwr + 1);
                const double low_c = static_cast<double>(pwr * (pwr - 1));
                for (int t = 0; t <= lsum + 2; ++t) {
                    double v2 = four_a2 * ep2[t];
                    if (t <= lsum) v2 -= mid_c * e0[t];
                    if (pwr >= 2 && t <= lsum - 2) v2 += low_c * em2[t];
                    dE2[base + t] = v2;
                }
            }
        }
    }
    if (max_order >= 2 && dE2 != nullptr) {
        dE2[0] = dE1[0] * dE1[0] - two_mu;
    }
}

// Precomputed per-shell-pair primitive pool shared by nuclear attraction and
// grid electrostatic potential kernels.
struct HermitePair1ePool {
    std::array<double, kMaxESize> e_tmp{};
    std::array<double, kMaxESize> de1_tmp{};
    std::array<double, kMaxESize> de2_tmp{};
    std::vector<double> zeta;
    std::vector<double> pref;
    std::vector<double> wa;
    std::vector<double> wb;
    std::vector<double> e_pool;
    std::vector<double> de1_pool;
    std::vector<double> de2_pool;
    int stride_i = 0;
    int stride_j = 0;
    std::size_t e_base_sz = 0;

    void build(const Shell& a, const Shell& b, int X, int deriv_order)
    {
        const int la = a.l;
        const int lb = b.l;
        const int imax = la + (X == 0 ? deriv_order : 0);
        const int jmax = lb + (X == 1 ? deriv_order : 0);
        const int L_ext = la + lb + deriv_order;
        stride_j = L_ext + 1;
        stride_i = (jmax + 1) * stride_j;
        e_base_sz = static_cast<std::size_t>(la + 1) * static_cast<std::size_t>(stride_i);

        zeta.clear();
        pref.clear();
        wa.clear();
        wb.clear();
        e_pool.clear();
        de1_pool.clear();
        de2_pool.clear();

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
            zeta.push_back(pair.zeta);
            pref.push_back((4.0 * kPi * pair.sigma) * pair.scale);
            wa.push_back(pair.wa_pos);
            wb.push_back(pair.wb_pos);

            const std::size_t base = e_pool.size();
            e_pool.resize(base + 3 * e_base_sz);
            if (deriv_order >= 1) de1_pool.resize(base + 3 * e_base_sz);
            if (deriv_order >= 2) de2_pool.resize(base + 3 * e_base_sz);

            const double two_mu = 4.0 * pair.alpha * pair.beta * pair.sigma;
            for (int ax = 0; ax < 3; ++ax) {
                const auto axs = static_cast<std::size_t>(ax);
                compute_e_coefficients(
                    imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs], e_tmp.data());
                std::copy_n(e_tmp.data(), e_base_sz, e_pool.data() + base + axs * e_base_sz);
                if (deriv_order >= 1) {
                    build_1d_shell_deriv_e(
                        la, lb, X, deriv_order, alpha_X, stride_i, stride_j,
                        e_tmp.data(), de1_tmp.data(),
                        deriv_order >= 2 ? de2_tmp.data() : nullptr,
                        two_mu);
                    std::copy_n(de1_tmp.data(), e_base_sz,
                                de1_pool.data() + base + axs * e_base_sz);
                    if (deriv_order >= 2) {
                        std::copy_n(de2_tmp.data(), e_base_sz,
                                    de2_pool.data() + base + axs * e_base_sz);
                    }
                }
            }
        });
    }

    std::size_t size() const noexcept { return zeta.size(); }
};

// ---------------------------------------------------------------------------
// Unified SIMD lane threshold & Hermite Coulomb R^0_{tuv} batch evaluator
// ---------------------------------------------------------------------------
inline bool all_lanes_ge(double tv, double thresh) noexcept { return tv >= thresh; }

inline bool all_lanes_ge(const Vec4d& tv, double thresh) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    return _mm256_movemask_pd(_mm256_cmp_pd(tv.raw(), _mm256_set1_pd(thresh), _CMP_GE_OQ)) == 0xF;
#else
    alignas(32) double tmp[4];
    tv.store(tmp);
    return tmp[0] >= thresh && tmp[1] >= thresh && tmp[2] >= thresh && tmp[3] >= thresh;
#endif
}

inline bool all_lanes_ge(const Vec8d& tv, double thresh) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return _mm512_cmp_pd_mask(tv.raw(), _mm512_set1_pd(thresh), _CMP_GE_OQ) == 0xFF;
#else
    return all_lanes_ge(tv.lo(), thresh) && all_lanes_ge(tv.hi(), thresh);
#endif
}

// Prepacked SIMD batch of `simd_width_v<Vec>` point/Gaussian charges or grid points,
// built ONCE per outer charge/grid batch instead of per primitive pair.
template <SimdReal Vec>
struct ChargeBatchPack {
    static constexpr int kW = simd_width_v<Vec>;
    Vec ac[3];         // A - C_lane
    Vec bc[3];         // B - C_lane
    Vec mq;            // -q_lane for nuclear charges, +1 (0 on padding) for grid points
    bool any_gauss = false;
    alignas(64) double zc[kW]{};
    alignas(64) uint8_t is_gauss[kW]{};

    static ChargeBatchPack from_charges(
        const std::array<double, 3>& A,
        const std::array<double, 3>& B,
        const PointCharge* charges,
        int nvalid) noexcept
    {
        ChargeBatchPack pack{};
        alignas(64) double ac_arr[3][kW];
        alignas(64) double bc_arr[3][kW];
        alignas(64) double mq_arr[kW];
        for (int lane = 0; lane < kW; ++lane) {
            const PointCharge& c = charges[lane < nvalid ? lane : 0];
            for (int k = 0; k < 3; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                ac_arr[k][lane] = A[ku] - c.center[ku];
                bc_arr[k][lane] = B[ku] - c.center[ku];
            }
            mq_arr[lane] = (lane < nvalid) ? -c.charge : 0.0;
            const bool g = (lane < nvalid) && (c.zeta > 0.0 && std::isfinite(c.zeta));
            pack.is_gauss[lane] = g ? 1u : 0u;
            pack.zc[lane] = g ? c.zeta : 0.0;
            if (g) pack.any_gauss = true;
        }
        for (int k = 0; k < 3; ++k) {
            pack.ac[k] = simd_load<Vec>(ac_arr[k]);
            pack.bc[k] = simd_load<Vec>(bc_arr[k]);
        }
        pack.mq = simd_load<Vec>(mq_arr);
        return pack;
    }

    static ChargeBatchPack from_grids(
        const std::array<double, 3>& A,
        const std::array<double, 3>& B,
        const std::array<double, 3>* grids,
        int nvalid) noexcept
    {
        ChargeBatchPack pack{};
        alignas(64) double ac_arr[3][kW];
        alignas(64) double bc_arr[3][kW];
        alignas(64) double mq_arr[kW];
        for (int lane = 0; lane < kW; ++lane) {
            const auto& gp = grids[lane < nvalid ? lane : 0];
            for (int k = 0; k < 3; ++k) {
                const auto ku = static_cast<std::size_t>(k);
                ac_arr[k][lane] = A[ku] - gp[ku];
                bc_arr[k][lane] = B[ku] - gp[ku];
            }
            mq_arr[lane] = (lane < nvalid) ? 1.0 : 0.0;
        }
        for (int k = 0; k < 3; ++k) {
            pack.ac[k] = simd_load<Vec>(ac_arr[k]);
            pack.bc[k] = simd_load<Vec>(bc_arr[k]);
        }
        pack.mq = simd_load<Vec>(mq_arr);
        return pack;
    }
};

template <SimdReal Vec>
inline const Vec* eval_coulomb_1e_batch_r(
    int L,
    double zeta,
    double wa,
    double wb,
    const ChargeBatchPack<Vec>& pack,
    const NormalizedRshOp& rsh,
    const HermiteTables& H,
    Vec* __restrict__ r_buf_a,
    Vec* __restrict__ r_buf_b) noexcept
{
    constexpr int kW = simd_width_v<Vec>;
    const Vec wav(wa), wbv(wb);
    const Vec pcv[3] = {
        simd_fmadd(wav, pack.ac[0], wbv * pack.bc[0]),
        simd_fmadd(wav, pack.ac[1], wbv * pack.bc[1]),
        simd_fmadd(wav, pack.ac[2], wbv * pack.bc[2]),
    };
    const Vec d2_v = simd_fmadd(pcv[0], pcv[0], simd_fmadd(pcv[1], pcv[1], pcv[2] * pcv[2]));
    const Vec Tv = Vec(zeta) * d2_v;

    const double theta2 = rsh.has_lr ? (rsh.omega2 / (rsh.omega2 + zeta)) : 0.0;
    const bool with_erf = rsh.has_lr && (theta2 > 0.0);
    const bool with_full = rsh.has_full;
    const double asymp_t_min = kBoysExactMidRangeTMax;

    Vec r000_v[kMaxLTotal + 1];
    Vec Fv[kBoysMaxM + 1];

    if (!pack.any_gauss) [[likely]] {
        if (with_full) {
            const Vec fac0 = pack.mq * Vec(rsh.full_scale);
            if (all_lanes_ge(Tv, asymp_t_min)) {
                const Vec invT = Vec(1.0) / Tv;
                const Vec step = Vec(-zeta) * invT;
                Vec rm = fac0 * (Vec(0.5) * simd_sqrt(Vec(kPi) * invT));
                r000_v[0] = rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * Vec(static_cast<double>(2 * m + 1))) * step;
                    r000_v[m + 1] = rm;
                }
            } else {
                boys_func_exact_simd(Tv, L, Fv);
                Vec fac = fac0;
                const Vec neg2z(-2.0 * zeta);
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = fac * Fv[m];
                    fac *= neg2z;
                }
            }
        } else {
            for (int m = 0; m <= L; ++m) r000_v[m] = Vec(0.0);
        }

        if (with_erf) {
            const Vec Te_v = Vec(theta2) * Tv;
            const Vec fac0 = pack.mq * Vec(rsh.erf_scale * std::sqrt(theta2));
            if (all_lanes_ge(Te_v, asymp_t_min)) {
                const Vec invTe = Vec(1.0) / Te_v;
                const Vec step = Vec(-zeta * theta2) * invTe;
                Vec rm = fac0 * (Vec(0.5) * simd_sqrt(Vec(kPi) * invTe));
                r000_v[0] += rm;
                for (int m = 0; m < L; ++m) {
                    rm = (rm * Vec(static_cast<double>(2 * m + 1))) * step;
                    r000_v[m + 1] += rm;
                }
            } else {
                boys_func_exact_simd(Te_v, L, Fv);
                Vec fac = fac0;
                const Vec neg2z(-2.0 * zeta * theta2);
                for (int m = 0; m <= L; ++m) {
                    r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
                    fac *= neg2z;
                }
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) r000_v[m] = Vec(0.0);
        alignas(64) double t_arr[kW];
        simd_store(t_arr, Tv);
        alignas(64) double tf2_arr[kW], stf_arr[kW], tf_t_arr[kW];
        alignas(64) double te2_arr[kW], ste_arr[kW], te_t_arr[kW];
        for (int lane = 0; lane < kW; ++lane) {
            const bool g = (pack.is_gauss[lane] != 0u);
            const double zc = pack.zc[lane];
            const double tf2 = g ? (zc / (zc + zeta)) : 1.0;
            tf2_arr[lane] = tf2;
            stf_arr[lane] = g ? std::sqrt(tf2) : 1.0;
            tf_t_arr[lane] = (tf2 > 0.0) ? (tf2 * t_arr[lane]) : 0.0;
            const double te2 =
                with_erf ? (tf2 * (rsh.omega2 / (rsh.omega2 + zeta * tf2))) : 0.0;
            te2_arr[lane] = te2;
            ste_arr[lane] = with_erf ? std::sqrt(te2) : 0.0;
            te_t_arr[lane] = (te2 > 0.0) ? (te2 * t_arr[lane]) : 0.0;
        }
        if (with_full) {
            const Vec tf2v = simd_load<Vec>(tf2_arr);
            const Vec stfv = simd_load<Vec>(stf_arr);
            boys_func_exact_simd(simd_load<Vec>(tf_t_arr), L, Fv);
            Vec fac = pack.mq * (Vec(rsh.full_scale) * stfv);
            const Vec neg2zv = Vec(-2.0 * zeta) * tf2v;
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
                fac *= neg2zv;
            }
        }
        if (with_erf) {
            const Vec te2v = simd_load<Vec>(te2_arr);
            const Vec stev = simd_load<Vec>(ste_arr);
            boys_func_exact_simd(simd_load<Vec>(te_t_arr), L, Fv);
            Vec fac = pack.mq * (Vec(rsh.erf_scale) * stev);
            const Vec neg2zv = Vec(-2.0 * zeta) * te2v;
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
                fac *= neg2zv;
            }
        }
    }

    return eval_tetrahedral_hermite_r(L, H, r000_v, pcv, r_buf_a, r_buf_b);
}

inline void reduce_r_sum4_to_scalar(
    const Vec4d* __restrict__ src, int nherm, double* __restrict__ dst) noexcept
{
    int h = 0;
    for (; h + 4 <= nherm; h += 4) {
        hsum4(src[h + 0], src[h + 1], src[h + 2], src[h + 3]).storeu(dst + h);
    }
    for (; h < nherm; ++h) dst[h] = hsum(src[h]);
}

template <SimdReal Val>
inline void unpack_simd_sets_to_charges(
    const Val* __restrict__ acc_sets,
    int n_sets_per_charge,
    int na, int nb,
    bool need_corr,
    const double* shape_a,
    const double* shape_b,
    int nvalid,
    double* const* charge_dst_base,
    std::size_t charge_set_stride) noexcept
{
    constexpr int Lanes = simd_width_v<Val>;
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    for (int s = 0; s < n_sets_per_charge; ++s) {
        const Val* __restrict__ src_s = acc_sets + static_cast<std::size_t>(s) * set;
        for (int ia = 0; ia < na; ++ia) {
            const double ca_corr = need_corr ? shape_a[ia] : 1.0;
            for (int ib = 0; ib < nb; ++ib) {
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                Val val = src_s[elem];
                if (need_corr) val *= Val(ca_corr * shape_b[ib]);
                alignas(64) double lanes[Lanes];
                simd_store(lanes, val);
                for (int lane = 0; lane < nvalid; ++lane) {
                    charge_dst_base[lane][static_cast<std::size_t>(s) * charge_set_stride + elem] +=
                        lanes[lane];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Stage-1 Z builders & 3-stage Hermite sum-factorized contractions
// ---------------------------------------------------------------------------
template <SimdReal Val>
inline Val hermite_dot_1d(
    const double* __restrict__ e,
    const Val* __restrict__ u,
    int tmax) noexcept
{
    Val acc = Val(e[0]) * u[0];
    for (int t = 1; t <= tmax; ++t) {
        acc = simd_fmadd(Val(e[t]), u[t], acc);
    }
    return acc;
}

template <SimdReal Value>
inline void build_t1_z_table(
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

template <SimdReal Value, bool IncludeDez>
inline void build_t1_z_d1(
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
            const double* __restrict__ dez = IncludeDez ? (dez_table + off_ij) : nullptr;
            const int vmax = iz + jz;
            const int l_xy = (la - iz) + (lb - jz);
            const std::size_t base_tu =
                static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            Value* __restrict__ dst0_tu = T1_0 + base_tu;
            Value* __restrict__ dst1_tu = T1_1 + base_tu;
            Value* __restrict__ dst2_tu = IncludeDez ? (T1_2 + base_tu) : nullptr;

            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ d1 = dst1_tu + t * u_stride;
                Value* __restrict__ d2 = IncludeDez ? (dst2_tu + t * u_stride) : nullptr;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u];
                    Value rv_curr = R[idx_v[0]];
                    Value rv_next = R[idx_v[1]];
                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv_curr;
                    Value acc1 = ez0 * rv_next;
                    Value acc2(0.0);
                    if constexpr (IncludeDez) {
                        acc2 = simd_fmadd(Value(dez[1]), rv_next, Value(dez[0]) * rv_curr);
                    }
                    for (int v = 1; v <= vmax; ++v) {
                        rv_curr = rv_next;
                        rv_next = R[idx_v[v + 1]];
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv_curr, acc0);
                        acc1 = simd_fmadd(ezv, rv_next, acc1);
                        if constexpr (IncludeDez) {
                            acc2 = simd_fmadd(Value(dez[v + 1]), rv_next, acc2);
                        }
                    }
                    d0[u] = acc0;
                    d1[u] = acc1;
                    if constexpr (IncludeDez) d2[u] = acc2;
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

template <SimdReal Value, bool IncludeDe2z>
inline void build_t1_z_d2(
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
            const double* __restrict__ de2z = IncludeDe2z ? (de2z_table + off_ij) : nullptr;
            const int vmax = iz + jz;
            const int l_xy = (la - iz) + (lb - jz);
            const std::size_t base_tu =
                static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            Value* __restrict__ dst0_tu = T1_0 + base_tu;
            Value* __restrict__ dst1_tu = T1_1 + base_tu;
            Value* __restrict__ dst2_tu = T1_2 + base_tu;
            Value* __restrict__ dst3_tu = T1_3 + base_tu;
            Value* __restrict__ dst4_tu = T1_4 + base_tu;
            Value* __restrict__ dst5_tu = IncludeDe2z ? (T1_5 + base_tu) : nullptr;

            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ d1 = dst1_tu + t * u_stride;
                Value* __restrict__ d2 = dst2_tu + t * u_stride;
                Value* __restrict__ d3 = dst3_tu + t * u_stride;
                Value* __restrict__ d4 = dst4_tu + t * u_stride;
                Value* __restrict__ d5 = IncludeDe2z ? (dst5_tu + t * u_stride) : nullptr;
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

                    d0[u] = acc0;
                    d1[u] = acc1;
                    d2[u] = acc2;
                    d3[u] = acc3;
                    d4[u] = acc4;
                    if constexpr (IncludeDe2z) {
                        Value acc5 = Value(de2z[0]) * rv[0];
                        for (int v = 1; v <= vmax + 2; ++v) {
                            acc5 = simd_fmadd(Value(de2z[v]), rv[v], acc5);
                        }
                        d5[u] = acc5;
                    }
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

template <SimdReal Val>
inline void contract_coulomb_1e_d0(
    int la, int lb,
    const HermitePair1ePool& pool,
    std::size_t p,
    const Val* __restrict__ R,
    const HermiteTables& H,
    Val* __restrict__ T1_0,
    Val* __restrict__ acc_out) noexcept
{
    const Val pref_v(pool.pref[p]);
    if (la == 0 && lb == 0) {
        acc_out[0] = simd_fmadd(pref_v, R[0], acc_out[0]);
        return;
    }
    const int na = ncart(la);
    const int nb = ncart(lb);
    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);
    const int stride_i = pool.stride_i;
    const int stride_j = pool.stride_j;
    const int u_stride = la + lb + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = lb + 1;
    const std::size_t pbase = p * 3 * pool.e_base_sz;
    const double* const ex = pool.e_pool.data() + pbase;
    const double* const ey = ex + pool.e_base_sz;
    const double* const ez = ey + pool.e_base_sz;

    build_t1_z_table<Val>(la, lb, 0, 0, 0, stride_i, stride_j, u_stride, ez, R, H, T1_0);
    for (int ia = 0; ia < na; ++ia) {
        const auto ca = comps_a[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const auto cb = comps_b[static_cast<std::size_t>(ib)];
            const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
            const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
            const Val* __restrict__ t1_tu =
                T1_0 + static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
            const int tx = ca.lx + cb.lx;
            const int ty = ca.ly + cb.ly;

            Val sum(0.0);
            for (int t = 0; t <= tx; ++t) {
                sum = simd_fmadd(
                    Val(ex_ab[t]), hermite_dot_1d<Val>(ey_ab, t1_tu + t * u_stride, ty), sum);
            }
            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
            acc_out[elem] = simd_fmadd(pref_v, sum, acc_out[elem]);
        }
    }
}

// Unified d1 contraction:
//   * WantC: accumulates 3 charge/grid gradient sets (-pref * dR/dP) into `acc_c3[0..3*set-1]`
//   * WantX: accumulates 3 shell-X gradient sets (+pref * dE/dX * R) into `acc_x3[0..3*set-1]`
// `t1_flat` requires `(WantC && WantX ? 3 : 2) * t1_sz` elements when `la + lb > 0`.
template <SimdReal Val, bool WantC, bool WantX>
inline void contract_coulomb_1e_d1(
    int la, int lb,
    const HermitePair1ePool& pool,
    std::size_t p,
    const Val* __restrict__ R,
    const HermiteTables& H,
    Val* __restrict__ t1_flat,
    std::size_t t1_sz,
    Val* __restrict__ acc_c3,
    Val* __restrict__ acc_x3) noexcept
{
    const double pref = pool.pref[p];
    const Val pref_v(pref);
    const Val neg_pref_v(-pref);
    const std::size_t pbase = p * 3 * pool.e_base_sz;
    const double* const ex = pool.e_pool.data() + pbase;
    const double* const ey = ex + pool.e_base_sz;
    const double* const ez = ey + pool.e_base_sz;
    const double* const dex = pool.de1_pool.data() + pbase;
    const double* const dey = dex + pool.e_base_sz;
    const double* const dez = dey + pool.e_base_sz;

    if (la == 0 && lb == 0) {
        if constexpr (WantC) {
            acc_c3[0] = simd_fmadd(neg_pref_v, R[1], acc_c3[0]);
            acc_c3[1] = simd_fmadd(neg_pref_v, R[2], acc_c3[1]);
            acc_c3[2] = simd_fmadd(neg_pref_v, R[3], acc_c3[2]);
        }
        if constexpr (WantX) {
            acc_x3[0] = simd_fmadd(pref_v, Val(dex[0]) * R[0] + Val(dex[1]) * R[1], acc_x3[0]);
            acc_x3[1] = simd_fmadd(pref_v, Val(dey[0]) * R[0] + Val(dey[1]) * R[2], acc_x3[1]);
            acc_x3[2] = simd_fmadd(pref_v, Val(dez[0]) * R[0] + Val(dez[1]) * R[3], acc_x3[2]);
        }
        return;
    }

    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);
    const int stride_i = pool.stride_i;
    const int stride_j = pool.stride_j;
    const int u_stride = la + lb + 2;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = lb + 1;

    if constexpr (WantC) {
        Val* const T1_0 = t1_flat;
        Val* const T1_1 = t1_flat + t1_sz;
        Val* const T1_2 = WantX ? (t1_flat + 2 * t1_sz) : nullptr;
        build_t1_z_d1<Val, WantX>(
            la, lb, stride_i, stride_j, u_stride, ez, dez, R, H, T1_0, T1_1, T1_2);

        for (int ia = 0; ia < na; ++ia) {
            const auto ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto cb = comps_b[static_cast<std::size_t>(ib)];
                const int ox = ca.lx * stride_i + cb.lx * stride_j;
                const int oy = ca.ly * stride_i + cb.ly * stride_j;
                const int tx = ca.lx + cb.lx;
                const int ty = ca.ly + cb.ly;
                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                const std::size_t z_off =
                    static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;

                const double* __restrict__ ex_ab = ex + ox;
                const double* __restrict__ ey_ab = ey + oy;
                const Val* __restrict__ t1_0 = T1_0 + z_off;
                const Val* __restrict__ t1_z = T1_1 + z_off;
                const Val* __restrict__ t1_dz = WantX ? (T1_2 + z_off) : nullptr;

                Val U0[kMaxLTotal + 1];
                Val dc_y(0.0), dc_z(0.0), dx_y(0.0), dx_z(0.0);
                for (int t = 0; t <= tx; ++t) {
                    const Val* __restrict__ r0 = t1_0 + t * u_stride;
                    const Val* __restrict__ rz = t1_z + t * u_stride;
                    Val u0 = Val(ey_ab[0]) * r0[0];
                    Val uy = Val(ey_ab[0]) * r0[1];
                    Val uz = Val(ey_ab[0]) * rz[0];
                    Val udey(0.0), udez(0.0);
                    if constexpr (WantX) {
                        const double* __restrict__ dey_ab = dey + oy;
                        const Val* __restrict__ rdz = t1_dz + t * u_stride;
                        udey = Val(dey_ab[0]) * r0[0];
                        udez = Val(ey_ab[0]) * rdz[0];
                        for (int u = 1; u <= ty; ++u) {
                            const Val eyv(ey_ab[u]);
                            u0 = simd_fmadd(eyv, r0[u], u0);
                            uy = simd_fmadd(eyv, r0[u + 1], uy);
                            uz = simd_fmadd(eyv, rz[u], uz);
                            udey = simd_fmadd(Val(dey_ab[u]), r0[u], udey);
                            udez = simd_fmadd(eyv, rdz[u], udez);
                        }
                        udey = simd_fmadd(Val(dey_ab[ty + 1]), r0[ty + 1], udey);
                    } else {
                        for (int u = 1; u <= ty; ++u) {
                            const Val eyv(ey_ab[u]);
                            u0 = simd_fmadd(eyv, r0[u], u0);
                            uy = simd_fmadd(eyv, r0[u + 1], uy);
                            uz = simd_fmadd(eyv, rz[u], uz);
                        }
                    }
                    U0[t] = u0;
                    const Val exv(ex_ab[t]);
                    dc_y = simd_fmadd(exv, uy, dc_y);
                    dc_z = simd_fmadd(exv, uz, dc_z);
                    if constexpr (WantX) {
                        dx_y = simd_fmadd(exv, udey, dx_y);
                        dx_z = simd_fmadd(exv, udez, dx_z);
                    }
                }
                U0[tx + 1] = hermite_dot_1d<Val>(ey_ab, t1_0 + (tx + 1) * u_stride, ty);

                acc_c3[0 * set + elem] =
                    simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(ex_ab, U0 + 1, tx),
                               acc_c3[0 * set + elem]);
                acc_c3[1 * set + elem] = simd_fmadd(neg_pref_v, dc_y, acc_c3[1 * set + elem]);
                acc_c3[2 * set + elem] = simd_fmadd(neg_pref_v, dc_z, acc_c3[2 * set + elem]);
                if constexpr (WantX) {
                    const double* __restrict__ dex_ab = dex + ox;
                    acc_x3[0 * set + elem] =
                        simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, U0, tx + 1),
                                   acc_x3[0 * set + elem]);
                    acc_x3[1 * set + elem] = simd_fmadd(pref_v, dx_y, acc_x3[1 * set + elem]);
                    acc_x3[2 * set + elem] = simd_fmadd(pref_v, dx_z, acc_x3[2 * set + elem]);
                }
            }
        }
    } else if constexpr (WantX) {
        Val* const T1_e = t1_flat;
        Val* const T1_de = t1_flat + t1_sz;
        build_t1_z_table<Val>(la, lb, 0, 0, 1, stride_i, stride_j, u_stride, ez, R, H, T1_e);
        build_t1_z_table<Val>(la, lb, 1, 0, 0, stride_i, stride_j, u_stride, dez, R, H, T1_de);

        for (int ia = 0; ia < na; ++ia) {
            const auto ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto cb = comps_b[static_cast<std::size_t>(ib)];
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
                const Val* __restrict__ t1_e = T1_e + z_off;
                const Val* __restrict__ t1_de = T1_de + z_off;

                Val U_e[kMaxLTotal + 1];
                Val val_y(0.0), val_z(0.0);
                for (int t = 0; t <= tx; ++t) {
                    const Val* __restrict__ re = t1_e + t * u_stride;
                    const Val* __restrict__ rde = t1_de + t * u_stride;
                    Val ue = Val(ey_ab[0]) * re[0];
                    Val udey = Val(dey_ab[0]) * re[0];
                    Val udez = Val(ey_ab[0]) * rde[0];
                    for (int u = 1; u <= ty; ++u) {
                        const Val eyv(ey_ab[u]);
                        ue = simd_fmadd(eyv, re[u], ue);
                        udey = simd_fmadd(Val(dey_ab[u]), re[u], udey);
                        udez = simd_fmadd(eyv, rde[u], udez);
                    }
                    udey = simd_fmadd(Val(dey_ab[ty + 1]), re[ty + 1], udey);
                    U_e[t] = ue;
                    const Val exv(ex_ab[t]);
                    val_y = simd_fmadd(exv, udey, val_y);
                    val_z = simd_fmadd(exv, udez, val_z);
                }
                U_e[tx + 1] = hermite_dot_1d<Val>(ey_ab, t1_e + (tx + 1) * u_stride, ty);

                acc_x3[0 * set + elem] =
                    simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, U_e, tx + 1),
                               acc_x3[0 * set + elem]);
                acc_x3[1 * set + elem] = simd_fmadd(pref_v, val_y, acc_x3[1 * set + elem]);
                acc_x3[2 * set + elem] = simd_fmadd(pref_v, val_z, acc_x3[2 * set + elem]);
            }
        }
    }
}

// Unified d2 contraction:
//   * WantC: accumulates 6 CC sets into `acc_cc6` and 9 XC sets into `acc_xc9`
//   * WantX: accumulates 6 XX sets into `acc_xx6`
// `t1_flat` requires `(WantC ? (WantX ? 6 : 5) : 3) * t1_sz` elements when `la + lb > 0`.
template <SimdReal Val, bool WantC, bool WantX>
inline void contract_coulomb_1e_d2(
    int la, int lb,
    const HermitePair1ePool& pool,
    std::size_t p,
    const Val* __restrict__ R,
    const HermiteTables& H,
    Val* __restrict__ t1_flat,
    std::size_t t1_sz,
    Val* __restrict__ acc_cc6,
    Val* __restrict__ acc_xc9,
    Val* __restrict__ acc_xx6) noexcept
{
    const double pref = pool.pref[p];
    const Val pref_v(pref);
    const Val neg_pref_v(-pref);
    const std::size_t pbase = p * 3 * pool.e_base_sz;
    const double* const ex = pool.e_pool.data() + pbase;
    const double* const ey = ex + pool.e_base_sz;
    const double* const ez = ey + pool.e_base_sz;
    const double* const dex = pool.de1_pool.data() + pbase;
    const double* const dey = dex + pool.e_base_sz;
    const double* const dez = dey + pool.e_base_sz;
    const double* const de2x = pool.de2_pool.data() + pbase;
    const double* const de2y = de2x + pool.e_base_sz;
    const double* const de2z = de2y + pool.e_base_sz;

    if (la == 0 && lb == 0) {
        const Val dex0(dex[0]), dex1(dex[1]);
        const Val dey0(dey[0]), dey1(dey[1]);
        const Val dez0(dez[0]), dez1(dez[1]);
        if constexpr (WantC) {
            for (int k = 0; k < 6; ++k) {
                acc_cc6[k] = simd_fmadd(pref_v, R[4 + k], acc_cc6[k]);
            }
            acc_xc9[0] = simd_fmadd(neg_pref_v, dex0 * R[1] + dex1 * R[4], acc_xc9[0]);
            acc_xc9[1] = simd_fmadd(neg_pref_v, dex0 * R[2] + dex1 * R[5], acc_xc9[1]);
            acc_xc9[2] = simd_fmadd(neg_pref_v, dex0 * R[3] + dex1 * R[6], acc_xc9[2]);
            acc_xc9[3] = simd_fmadd(neg_pref_v, dey0 * R[1] + dey1 * R[5], acc_xc9[3]);
            acc_xc9[4] = simd_fmadd(neg_pref_v, dey0 * R[2] + dey1 * R[7], acc_xc9[4]);
            acc_xc9[5] = simd_fmadd(neg_pref_v, dey0 * R[3] + dey1 * R[8], acc_xc9[5]);
            acc_xc9[6] = simd_fmadd(neg_pref_v, dez0 * R[1] + dez1 * R[6], acc_xc9[6]);
            acc_xc9[7] = simd_fmadd(neg_pref_v, dez0 * R[2] + dez1 * R[8], acc_xc9[7]);
            acc_xc9[8] = simd_fmadd(neg_pref_v, dez0 * R[3] + dez1 * R[9], acc_xc9[8]);
        }
        if constexpr (WantX) {
            acc_xx6[0] = simd_fmadd(
                pref_v, Val(de2x[0]) * R[0] + Val(de2x[1]) * R[1] + Val(de2x[2]) * R[4], acc_xx6[0]);
            acc_xx6[1] = simd_fmadd(
                pref_v, dex0 * (dey0 * R[0] + dey1 * R[2]) + dex1 * (dey0 * R[1] + dey1 * R[5]), acc_xx6[1]);
            acc_xx6[2] = simd_fmadd(
                pref_v, dex0 * (dez0 * R[0] + dez1 * R[3]) + dex1 * (dez0 * R[1] + dez1 * R[6]), acc_xx6[2]);
            acc_xx6[3] = simd_fmadd(
                pref_v, Val(de2y[0]) * R[0] + Val(de2y[1]) * R[2] + Val(de2y[2]) * R[7], acc_xx6[3]);
            acc_xx6[4] = simd_fmadd(
                pref_v, dey0 * (dez0 * R[0] + dez1 * R[3]) + dey1 * (dez0 * R[2] + dez1 * R[8]), acc_xx6[4]);
            acc_xx6[5] = simd_fmadd(
                pref_v, Val(de2z[0]) * R[0] + Val(de2z[1]) * R[3] + Val(de2z[2]) * R[9], acc_xx6[5]);
        }
        return;
    }

    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);
    const int stride_i = pool.stride_i;
    const int stride_j = pool.stride_j;
    const int u_stride = la + lb + 3;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = lb + 1;

    if constexpr (WantC) {
        Val* const T1_0 = t1_flat;
        Val* const T1_1 = t1_flat + t1_sz;
        Val* const T1_2 = t1_flat + 2 * t1_sz;
        Val* const T1_3 = t1_flat + 3 * t1_sz;
        Val* const T1_4 = t1_flat + 4 * t1_sz;
        Val* const T1_5 = WantX ? (t1_flat + 5 * t1_sz) : nullptr;
        build_t1_z_d2<Val, WantX>(
            la, lb, stride_i, stride_j, u_stride, ez, dez, de2z, R, H,
            T1_0, T1_1, T1_2, T1_3, T1_4, T1_5);

        for (int ia = 0; ia < na; ++ia) {
            const auto ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto cb = comps_b[static_cast<std::size_t>(ib)];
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
                const Val* __restrict__ t1_z1 = T1_1 + z_off;
                const Val* __restrict__ t1_z2 = T1_2 + z_off;
                const Val* __restrict__ t1_dz1 = T1_3 + z_off;
                const Val* __restrict__ t1_dzz = T1_4 + z_off;
                const Val* __restrict__ t1_dz2 = WantX ? (T1_5 + z_off) : nullptr;

                Val U0[kMaxLTotal + 1];
                Val U0_u1[kMaxLTotal + 1];
                Val Uz1[kMaxLTotal + 1];
                Val Ud0[kMaxLTotal + 1];
                Val U_dz1[kMaxLTotal + 1];

                Val cc_yy(0.0), cc_yz(0.0), cc_zz(0.0);
                Val xc_11(0.0), xc_12(0.0), xc_21(0.0), xc_22(0.0);
                Val xx_11(0.0), xx_12(0.0), xx_22(0.0);

                for (int t = 0; t <= tx; ++t) {
                    const Val* __restrict__ r0 = t1_0 + t * u_stride;
                    const Val* __restrict__ rz1 = t1_z1 + t * u_stride;
                    const Val* __restrict__ rz2 = t1_z2 + t * u_stride;
                    const Val* __restrict__ rdz1 = t1_dz1 + t * u_stride;
                    const Val* __restrict__ rdzz = t1_dzz + t * u_stride;
                    const Val* __restrict__ rdz2 = WantX ? (t1_dz2 + t * u_stride) : nullptr;

                    Val u0(0.0), u0_1(0.0), u0_2(0.0);
                    Val uz1(0.0), uz1_1(0.0), uz2(0.0);
                    Val u_dz1(0.0), u_dz1_1(0.0), u_dzz(0.0), u_dz2(0.0);
                    for (int u = 0; u <= ty; ++u) {
                        const Val eyv(ey_ab[u]);
                        u0 = simd_fmadd(eyv, r0[u], u0);
                        u0_1 = simd_fmadd(eyv, r0[u + 1], u0_1);
                        u0_2 = simd_fmadd(eyv, r0[u + 2], u0_2);
                        uz1 = simd_fmadd(eyv, rz1[u], uz1);
                        uz1_1 = simd_fmadd(eyv, rz1[u + 1], uz1_1);
                        uz2 = simd_fmadd(eyv, rz2[u], uz2);
                        u_dz1 = simd_fmadd(eyv, rdz1[u], u_dz1);
                        u_dz1_1 = simd_fmadd(eyv, rdz1[u + 1], u_dz1_1);
                        u_dzz = simd_fmadd(eyv, rdzz[u], u_dzz);
                        if constexpr (WantX) u_dz2 = simd_fmadd(eyv, rdz2[u], u_dz2);
                    }
                    Val ud0(0.0), ud0_1(0.0), udz1(0.0), ud_dz1(0.0);
                    for (int u = 0; u <= ty + 1; ++u) {
                        const Val deyv(dey_ab[u]);
                        ud0 = simd_fmadd(deyv, r0[u], ud0);
                        ud0_1 = simd_fmadd(deyv, r0[u + 1], ud0_1);
                        udz1 = simd_fmadd(deyv, rz1[u], udz1);
                        if constexpr (WantX) ud_dz1 = simd_fmadd(deyv, rdz1[u], ud_dz1);
                    }
                    U0[t] = u0;
                    U0_u1[t] = u0_1;
                    Uz1[t] = uz1;
                    Ud0[t] = ud0;
                    U_dz1[t] = u_dz1;

                    const Val exv(ex_ab[t]);
                    cc_yy = simd_fmadd(exv, u0_2, cc_yy);
                    cc_yz = simd_fmadd(exv, uz1_1, cc_yz);
                    cc_zz = simd_fmadd(exv, uz2, cc_zz);
                    xc_11 = simd_fmadd(exv, ud0_1, xc_11);
                    xc_12 = simd_fmadd(exv, udz1, xc_12);
                    xc_21 = simd_fmadd(exv, u_dz1_1, xc_21);
                    xc_22 = simd_fmadd(exv, u_dzz, xc_22);
                    if constexpr (WantX) {
                        const double* __restrict__ de2y_ab = de2y + oy;
                        const Val ud2_0 = hermite_dot_1d<Val>(de2y_ab, r0, ty + 2);
                        xx_11 = simd_fmadd(exv, ud2_0, xx_11);
                        xx_12 = simd_fmadd(exv, ud_dz1, xx_12);
                        xx_22 = simd_fmadd(exv, u_dz2, xx_22);
                    }
                }
                {
                    const int t1 = tx + 1;
                    const Val* __restrict__ r0 = t1_0 + t1 * u_stride;
                    const Val* __restrict__ rz1 = t1_z1 + t1 * u_stride;
                    const Val* __restrict__ rdz1 = t1_dz1 + t1 * u_stride;
                    Val u0(0.0), u0_1(0.0), uz1(0.0), u_dz1(0.0);
                    for (int u = 0; u <= ty; ++u) {
                        const Val eyv(ey_ab[u]);
                        u0 = simd_fmadd(eyv, r0[u], u0);
                        u0_1 = simd_fmadd(eyv, r0[u + 1], u0_1);
                        uz1 = simd_fmadd(eyv, rz1[u], uz1);
                        u_dz1 = simd_fmadd(eyv, rdz1[u], u_dz1);
                    }
                    U0[t1] = u0;
                    U0_u1[t1] = u0_1;
                    Uz1[t1] = uz1;
                    Ud0[t1] = hermite_dot_1d<Val>(dey_ab, r0, ty + 1);
                    U_dz1[t1] = u_dz1;
                }
                U0[tx + 2] = hermite_dot_1d<Val>(ey_ab, t1_0 + (tx + 2) * u_stride, ty);

                acc_cc6[0 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(ex_ab, U0 + 2, tx), acc_cc6[0 * set + elem]);
                acc_cc6[1 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(ex_ab, U0_u1 + 1, tx), acc_cc6[1 * set + elem]);
                acc_cc6[2 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(ex_ab, Uz1 + 1, tx), acc_cc6[2 * set + elem]);
                acc_cc6[3 * set + elem] = simd_fmadd(pref_v, cc_yy, acc_cc6[3 * set + elem]);
                acc_cc6[4 * set + elem] = simd_fmadd(pref_v, cc_yz, acc_cc6[4 * set + elem]);
                acc_cc6[5 * set + elem] = simd_fmadd(pref_v, cc_zz, acc_cc6[5 * set + elem]);

                acc_xc9[0 * set + elem] = simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(dex_ab, U0 + 1, tx + 1), acc_xc9[0 * set + elem]);
                acc_xc9[1 * set + elem] = simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(dex_ab, U0_u1, tx + 1), acc_xc9[1 * set + elem]);
                acc_xc9[2 * set + elem] = simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(dex_ab, Uz1, tx + 1), acc_xc9[2 * set + elem]);
                acc_xc9[3 * set + elem] = simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(ex_ab, Ud0 + 1, tx), acc_xc9[3 * set + elem]);
                acc_xc9[4 * set + elem] = simd_fmadd(neg_pref_v, xc_11, acc_xc9[4 * set + elem]);
                acc_xc9[5 * set + elem] = simd_fmadd(neg_pref_v, xc_12, acc_xc9[5 * set + elem]);
                acc_xc9[6 * set + elem] = simd_fmadd(neg_pref_v, hermite_dot_1d<Val>(ex_ab, U_dz1 + 1, tx), acc_xc9[6 * set + elem]);
                acc_xc9[7 * set + elem] = simd_fmadd(neg_pref_v, xc_21, acc_xc9[7 * set + elem]);
                acc_xc9[8 * set + elem] = simd_fmadd(neg_pref_v, xc_22, acc_xc9[8 * set + elem]);

                if constexpr (WantX) {
                    const double* __restrict__ de2x_ab = de2x + ox;
                    acc_xx6[0 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(de2x_ab, U0, tx + 2), acc_xx6[0 * set + elem]);
                    acc_xx6[1 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, Ud0, tx + 1), acc_xx6[1 * set + elem]);
                    acc_xx6[2 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, U_dz1, tx + 1), acc_xx6[2 * set + elem]);
                    acc_xx6[3 * set + elem] = simd_fmadd(pref_v, xx_11, acc_xx6[3 * set + elem]);
                    acc_xx6[4 * set + elem] = simd_fmadd(pref_v, xx_12, acc_xx6[4 * set + elem]);
                    acc_xx6[5 * set + elem] = simd_fmadd(pref_v, xx_22, acc_xx6[5 * set + elem]);
                }
            }
        }
    } else if constexpr (WantX) {
        Val* const T1_e = t1_flat;
        Val* const T1_de1 = t1_flat + t1_sz;
        Val* const T1_de2 = t1_flat + 2 * t1_sz;
        build_t1_z_table<Val>(la, lb, 0, 0, 2, stride_i, stride_j, u_stride, ez, R, H, T1_e);
        build_t1_z_table<Val>(la, lb, 1, 0, 1, stride_i, stride_j, u_stride, dez, R, H, T1_de1);
        build_t1_z_table<Val>(la, lb, 2, 0, 0, stride_i, stride_j, u_stride, de2z, R, H, T1_de2);

        for (int ia = 0; ia < na; ++ia) {
            const auto ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto cb = comps_b[static_cast<std::size_t>(ib)];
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
                const Val* __restrict__ ts_e = T1_e + z_off;
                const Val* __restrict__ ts_d1 = T1_de1 + z_off;
                const Val* __restrict__ ts_d2 = T1_de2 + z_off;

                Val Us_ey_ez[kMaxLTotal + 1];
                Val Us_d1y_ez[kMaxLTotal + 1];
                Val Us_ey_d1z[kMaxLTotal + 1];
                Val h_11(0.0), h_12(0.0), h_22(0.0);

                for (int t = 0; t <= tx; ++t) {
                    const Val* __restrict__ re = ts_e + t * u_stride;
                    const Val* __restrict__ rd1 = ts_d1 + t * u_stride;
                    const Val* __restrict__ rd2 = ts_d2 + t * u_stride;
                    Val u_ee(0.0), u_ed1(0.0), u_ed2(0.0);
                    for (int u = 0; u <= ty; ++u) {
                        const Val eyv(ey_ab[u]);
                        u_ee = simd_fmadd(eyv, re[u], u_ee);
                        u_ed1 = simd_fmadd(eyv, rd1[u], u_ed1);
                        u_ed2 = simd_fmadd(eyv, rd2[u], u_ed2);
                    }
                    Val u_d1e(0.0), u_d1d1(0.0);
                    for (int u = 0; u <= ty + 1; ++u) {
                        const Val d1yv(dey_ab[u]);
                        u_d1e = simd_fmadd(d1yv, re[u], u_d1e);
                        u_d1d1 = simd_fmadd(d1yv, rd1[u], u_d1d1);
                    }
                    const Val u_d2e = hermite_dot_1d<Val>(de2y_ab, re, ty + 2);
                    Us_ey_ez[t] = u_ee;
                    Us_d1y_ez[t] = u_d1e;
                    Us_ey_d1z[t] = u_ed1;
                    const Val exv(ex_ab[t]);
                    h_11 = simd_fmadd(exv, u_d2e, h_11);
                    h_12 = simd_fmadd(exv, u_d1d1, h_12);
                    h_22 = simd_fmadd(exv, u_ed2, h_22);
                }
                {
                    const int t1 = tx + 1;
                    const Val* __restrict__ re = ts_e + t1 * u_stride;
                    const Val* __restrict__ rd1 = ts_d1 + t1 * u_stride;
                    Us_ey_ez[t1] = hermite_dot_1d<Val>(ey_ab, re, ty);
                    Us_ey_d1z[t1] = hermite_dot_1d<Val>(ey_ab, rd1, ty);
                    Us_d1y_ez[t1] = hermite_dot_1d<Val>(dey_ab, re, ty + 1);
                }
                Us_ey_ez[tx + 2] = hermite_dot_1d<Val>(ey_ab, ts_e + (tx + 2) * u_stride, ty);

                acc_xx6[0 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(de2x_ab, Us_ey_ez, tx + 2), acc_xx6[0 * set + elem]);
                acc_xx6[1 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, Us_d1y_ez, tx + 1), acc_xx6[1 * set + elem]);
                acc_xx6[2 * set + elem] = simd_fmadd(pref_v, hermite_dot_1d<Val>(dex_ab, Us_ey_d1z, tx + 1), acc_xx6[2 * set + elem]);
                acc_xx6[3 * set + elem] = simd_fmadd(pref_v, h_11, acc_xx6[3 * set + elem]);
                acc_xx6[4 * set + elem] = simd_fmadd(pref_v, h_12, acc_xx6[4 * set + elem]);
                acc_xx6[5 * set + elem] = simd_fmadd(pref_v, h_22, acc_xx6[5 * set + elem]);
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e::detail
