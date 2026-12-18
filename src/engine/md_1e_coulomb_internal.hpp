// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared Hermite Coulomb 1-electron core (`md_1e_nuclear.cpp`,
// `md_1e_opvop.cpp`, and `grid_potential_1e.cpp`):
//   - precomputed cancellation-free primitive-pair 1D Hermite expansion pool
//     (`HermitePair1ePool`)
//   - unified 4/8-lane SIMD Hermite Coulomb R^0_{tuv} evaluator
//   - declarative compile-time-planned 3-stage sum-factorization meta-kernel
//     for `deriv_order = 0, 1, 2` across `double`, `Vec4d`, and `Vec8d`.

#include "md_1e_internal.hpp"

#include "boys_exact_simd.hpp"
#include "hermite.hpp"
#include "hermite_1d.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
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

// Cancellation-free 1D shell-center derivative builder for center `X` in `{0, 1}`
// across all `(0 <= ia <= la, 0 <= ib <= lb, 0 <= t <= ia + ib + order)`.
inline void build_1d_shell_deriv_e(
    int la,
    int lb,
    int X,
    int max_order,
    double sigma,
    double xpa,
    double xpb,
    double wa,
    double wb,
    double ga,
    double gb,
    double two_mu,
    int stride_i,
    int stride_j,
    const double* E,
    double* dE1,
    double* dE2) noexcept
{
    if (X == 0) {
        eval_hermite_e_deriv1_a_1d(
            la, lb, sigma, xpa, xpb, wa, ga, stride_i, E, stride_i, stride_j, dE1);
        if (max_order >= 2 && dE2 != nullptr) {
            eval_hermite_e_deriv2_aa_1d(
                la, lb, sigma, xpa, xpb, wa, ga, two_mu, stride_i, dE1, stride_i, stride_j, dE2);
        }
    } else {
        eval_hermite_e_deriv1_b_1d(
            la, lb, sigma, xpa, xpb, wb, gb, stride_i, stride_j, E, stride_i, stride_j, dE1);
        if (max_order >= 2 && dE2 != nullptr) {
            eval_hermite_e_deriv2_bb_1d(
                la, lb, sigma, xpa, xpb, wb, gb, two_mu,
                stride_i, stride_j, dE1, stride_i, stride_j, dE2);
        }
    }
}

// Precomputed per-shell-pair primitive pool shared by nuclear attraction and
// grid electrostatic potential kernels.
struct HermitePair1ePool {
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
        const int L_ext = la + lb + deriv_order;
        stride_j = L_ext + 1;
        stride_i = (lb + 1) * stride_j;
        e_base_sz = static_cast<std::size_t>(la + 1) * static_cast<std::size_t>(stride_i);

        zeta.clear();
        pref.clear();
        wa.clear();
        wb.clear();
        e_pool.clear();
        de1_pool.clear();
        de2_pool.clear();

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            zeta.push_back(pair.zeta);
            pref.push_back((4.0 * kPi * pair.sigma) * pair.scale);
            wa.push_back(pair.wa_pos);
            wb.push_back(pair.wb_pos);

            const std::size_t base = e_pool.size();
            e_pool.resize(base + 3 * e_base_sz, 0.0);
            if (deriv_order >= 1) de1_pool.resize(base + 3 * e_base_sz, 0.0);
            if (deriv_order >= 2) de2_pool.resize(base + 3 * e_base_sz, 0.0);

            for (int ax = 0; ax < 3; ++ax) {
                const auto axs = static_cast<std::size_t>(ax);
                double* const e_dst = e_pool.data() + base + axs * e_base_sz;
                eval_hermite_e_1d(
                    la, lb, pair.sigma, pair.pa[axs], pair.pb[axs],
                    stride_i, stride_j, e_dst);
                if (deriv_order >= 1) {
                    double* const de1_dst = de1_pool.data() + base + axs * e_base_sz;
                    double* const de2_dst =
                        (deriv_order >= 2) ? (de2_pool.data() + base + axs * e_base_sz) : nullptr;
                    build_1d_shell_deriv_e(
                        la, lb, X, deriv_order,
                        pair.sigma, pair.pa[axs], pair.pb[axs],
                        pair.wa_pos, pair.wb_pos, pair.ga[axs], pair.gb[axs], pair.two_mu,
                        stride_i, stride_j, e_dst, de1_dst, de2_dst);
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

template <SimdReal Vec>
struct ChargeBatchPack {
    static constexpr int kW = simd_width_v<Vec>;
    Vec ac[3];
    Vec bc[3];
    Vec mq;
    bool any_gauss = false;
    alignas(64) double zc[kW]{};
    alignas(64) std::uint8_t is_gauss[kW]{};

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

template <SimdReal Vec, bool Accumulate>
inline void eval_point_coulomb_boys_term(
    int L,
    const Vec& arg_t,
    const Vec& fac0,
    double eff_zeta,
    Vec* __restrict__ Fv,
    Vec* __restrict__ r000_v) noexcept
{
    if (all_lanes_ge(arg_t, kBoysExactMidRangeTMax)) {
        const Vec inv_t = Vec(1.0) / arg_t;
        const Vec step = Vec(-eff_zeta) * inv_t;
        Vec rm = fac0 * (Vec(0.5) * simd_sqrt(Vec(kPi) * inv_t));
        if constexpr (Accumulate) {
            r000_v[0] += rm;
        } else {
            r000_v[0] = rm;
        }
        for (int m = 0; m < L; ++m) {
            rm = (rm * Vec(static_cast<double>(2 * m + 1))) * step;
            if constexpr (Accumulate) {
                r000_v[m + 1] += rm;
            } else {
                r000_v[m + 1] = rm;
            }
        }
    } else {
        boys_func_exact_simd(arg_t, L, Fv);
        Vec fac = fac0;
        const Vec neg2z(-2.0 * eff_zeta);
        for (int m = 0; m <= L; ++m) {
            if constexpr (Accumulate) {
                r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
            } else {
                r000_v[m] = fac * Fv[m];
            }
            fac *= neg2z;
        }
    }
}

template <SimdReal Vec>
inline void accum_gauss_coulomb_boys_term(
    int L,
    double zeta,
    double scale_coef,
    const Vec& mq,
    const double* __restrict__ t_scaled_arr,
    const double* __restrict__ theta2_arr,
    const double* __restrict__ sqrt_theta_arr,
    Vec* __restrict__ Fv,
    Vec* __restrict__ r000_v) noexcept
{
    const Vec th2v = simd_load<Vec>(theta2_arr);
    const Vec sthv = simd_load<Vec>(sqrt_theta_arr);
    boys_func_exact_simd(simd_load<Vec>(t_scaled_arr), L, Fv);
    Vec fac = mq * (Vec(scale_coef) * sthv);
    const Vec neg2zv = Vec(-2.0 * zeta) * th2v;
    for (int m = 0; m <= L; ++m) {
        r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
        fac *= neg2zv;
    }
}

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

    Vec r000_v[kMaxLTotal + 1];
    Vec Fv[kBoysMaxM + 1];

    if (!pack.any_gauss) [[likely]] {
        if (with_full) {
            eval_point_coulomb_boys_term<Vec, /*Accumulate=*/false>(
                L, Tv, pack.mq * Vec(rsh.full_scale), zeta, Fv, r000_v);
        } else {
            for (int m = 0; m <= L; ++m) r000_v[m] = Vec(0.0);
        }
        if (with_erf) {
            eval_point_coulomb_boys_term<Vec, /*Accumulate=*/true>(
                L, Vec(theta2) * Tv,
                pack.mq * Vec(rsh.erf_scale * std::sqrt(theta2)),
                zeta * theta2, Fv, r000_v);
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
            accum_gauss_coulomb_boys_term<Vec>(
                L, zeta, rsh.full_scale, pack.mq, tf_t_arr, tf2_arr, stf_arr, Fv, r000_v);
        }
        if (with_erf) {
            accum_gauss_coulomb_boys_term<Vec>(
                L, zeta, rsh.erf_scale, pack.mq, te_t_arr, te2_arr, ste_arr, Fv, r000_v);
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
// Stage-1 Z helper (shared with `md_1e_opvop.cpp`) & Declarative 3-Stage
// Sum-Factorization Meta-Kernel for `d0`, `d1`, and `d2`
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

struct Coulomb1eTermDesc {
    int de_x = 0;
    int de_y = 0;
    int de_z = 0;
    int r_x = 0;
    int r_y = 0;
    int r_z = 0;
    int sign = 1;
    int dst_group = 0;
    int dst_offset = 0;
};

struct Coulomb1eZChannel {
    int de_z = 0;
    int r_z = 0;
    int tu_extra = 0;
};

struct Coulomb1eYChannel {
    int z_chan = 0;
    int de_y = 0;
    int r_y = 0;
    int t_extra = 0;
};

template <std::size_t MaxTerms>
struct Coulomb1eCompilePlan {
    int deriv_order = 0;
    std::size_t n_terms = 0;
    std::size_t n_z = 0;
    std::size_t n_y = 0;
    int max_tu_extra = 0;
    int max_t_extra = 0;
    std::array<Coulomb1eTermDesc, MaxTerms> terms{};
    std::array<Coulomb1eZChannel, 6> z_chans{};
    std::array<Coulomb1eYChannel, 16> y_chans{};
    std::array<int, MaxTerms> y_of_term{};
};

template <std::size_t NAll>
constexpr Coulomb1eCompilePlan<NAll> make_coulomb_1e_plan(
    int deriv_order,
    const std::array<Coulomb1eTermDesc, NAll>& all_terms,
    bool enable_g0,
    bool enable_g1,
    bool enable_g2) noexcept
{
    Coulomb1eCompilePlan<NAll> plan{};
    plan.deriv_order = deriv_order;
    const bool enabled[3] = {enable_g0, enable_g1, enable_g2};

    for (std::size_t k = 0; k < NAll; ++k) {
        const auto& tm = all_terms[k];
        if (!enabled[tm.dst_group]) continue;
        const std::size_t tid = plan.n_terms++;
        plan.terms[tid] = tm;

        const int tu_ex = tm.de_x + tm.r_x + tm.de_y + tm.r_y;
        const int t_ex = tm.de_x + tm.r_x;
        if (tu_ex > plan.max_tu_extra) plan.max_tu_extra = tu_ex;
        if (t_ex > plan.max_t_extra) plan.max_t_extra = t_ex;

        int z_id = -1;
        for (std::size_t z = 0; z < plan.n_z; ++z) {
            if (plan.z_chans[z].de_z == tm.de_z && plan.z_chans[z].r_z == tm.r_z) {
                z_id = static_cast<int>(z);
                if (tu_ex > plan.z_chans[z].tu_extra) plan.z_chans[z].tu_extra = tu_ex;
                break;
            }
        }
        if (z_id < 0) {
            z_id = static_cast<int>(plan.n_z++);
            plan.z_chans[static_cast<std::size_t>(z_id)] = {tm.de_z, tm.r_z, tu_ex};
        }

        int y_id = -1;
        for (std::size_t y = 0; y < plan.n_y; ++y) {
            if (plan.y_chans[y].z_chan == z_id &&
                plan.y_chans[y].de_y == tm.de_y &&
                plan.y_chans[y].r_y == tm.r_y) {
                y_id = static_cast<int>(y);
                if (t_ex > plan.y_chans[y].t_extra) plan.y_chans[y].t_extra = t_ex;
                break;
            }
        }
        if (y_id < 0) {
            y_id = static_cast<int>(plan.n_y++);
            plan.y_chans[static_cast<std::size_t>(y_id)] = {z_id, tm.de_y, tm.r_y, t_ex};
        }
        plan.y_of_term[tid] = y_id;
    }
    return plan;
}

inline constexpr std::array<Coulomb1eTermDesc, 1> kCoulomb1eTermsD0{{
    {0, 0, 0, 0, 0, 0, +1, 0, 0},
}};

inline constexpr std::array<Coulomb1eTermDesc, 6> kCoulomb1eTermsD1{{
    // Charge / grid gradient (-d/dP) -> group 0 (`acc_c3[0..2]`)
    {0, 0, 0, 1, 0, 0, -1, 0, 0},
    {0, 0, 0, 0, 1, 0, -1, 0, 1},
    {0, 0, 0, 0, 0, 1, -1, 0, 2},
    // Shell-center X gradient (+dE/dX) -> group 1 (`acc_x3[0..2]`)
    {1, 0, 0, 0, 0, 0, +1, 1, 0},
    {0, 1, 0, 0, 0, 0, +1, 1, 1},
    {0, 0, 1, 0, 0, 0, +1, 1, 2},
}};

inline constexpr std::array<Coulomb1eTermDesc, 21> kCoulomb1eTermsD2{{
    // CC upper-triangle (xx, xy, xz, yy, yz, zz) -> group 0 (`acc_cc6[0..5]`)
    {0, 0, 0, 2, 0, 0, +1, 0, 0},
    {0, 0, 0, 1, 1, 0, +1, 0, 1},
    {0, 0, 0, 1, 0, 1, +1, 0, 2},
    {0, 0, 0, 0, 2, 0, +1, 0, 3},
    {0, 0, 0, 0, 1, 1, +1, 0, 4},
    {0, 0, 0, 0, 0, 2, +1, 0, 5},
    // XC 3x3 cross block (X_x..X_z) x (C_x..C_z) -> group 1 (`acc_xc9[0..8]`)
    {1, 0, 0, 1, 0, 0, -1, 1, 0},
    {1, 0, 0, 0, 1, 0, -1, 1, 1},
    {1, 0, 0, 0, 0, 1, -1, 1, 2},
    {0, 1, 0, 1, 0, 0, -1, 1, 3},
    {0, 1, 0, 0, 1, 0, -1, 1, 4},
    {0, 1, 0, 0, 0, 1, -1, 1, 5},
    {0, 0, 1, 1, 0, 0, -1, 1, 6},
    {0, 0, 1, 0, 1, 0, -1, 1, 7},
    {0, 0, 1, 0, 0, 1, -1, 1, 8},
    // XX upper-triangle (xx, xy, xz, yy, yz, zz) -> group 2 (`acc_xx6[0..5]`)
    {2, 0, 0, 0, 0, 0, +1, 2, 0},
    {1, 1, 0, 0, 0, 0, +1, 2, 1},
    {1, 0, 1, 0, 0, 0, +1, 2, 2},
    {0, 2, 0, 0, 0, 0, +1, 2, 3},
    {0, 1, 1, 0, 0, 0, +1, 2, 4},
    {0, 0, 2, 0, 0, 0, +1, 2, 5},
}};

template <SimdReal Val, auto Plan>
inline void execute_coulomb_1e_meta_kernel(
    int la, int lb,
    const HermitePair1ePool& pool,
    std::size_t p,
    const Val* __restrict__ R,
    const HermiteTables& H,
    Val* __restrict__ t1_flat,
    std::size_t t1_sz,
    Val* const dst_groups[3]) noexcept
{
    if constexpr (Plan.n_terms == 0) {
        return;
    } else {
        const double pref_s = pool.pref[p];
        const Val pref_v(pref_s);
        const Val neg_pref_v(-pref_s);
        const std::size_t pbase = p * 3 * pool.e_base_sz;

        const double* e_axis[3][3]{};
        for (int ax = 0; ax < 3; ++ax) {
            const std::size_t off = pbase + static_cast<std::size_t>(ax) * pool.e_base_sz;
            e_axis[0][ax] = pool.e_pool.data() + off;
            if constexpr (Plan.deriv_order >= 1) {
                if (!pool.de1_pool.empty()) e_axis[1][ax] = pool.de1_pool.data() + off;
            }
            if constexpr (Plan.deriv_order >= 2) {
                if (!pool.de2_pool.empty()) e_axis[2][ax] = pool.de2_pool.data() + off;
            }
        }

        // Fast closed-form unrolled `(s|s)` path derived directly from `Plan.terms`.
        if (la == 0 && lb == 0) {
            [&]<std::size_t... Ks>(std::index_sequence<Ks...>) noexcept {
                ([&]() noexcept {
                    constexpr auto tm = Plan.terms[Ks];
                    Val sum_k(0.0);
                    for (int t = 0; t <= tm.de_x; ++t) {
                        const Val vx(e_axis[tm.de_x][0][t]);
                        for (int u = 0; u <= tm.de_y; ++u) {
                            const Val vxy = vx * Val(e_axis[tm.de_y][1][u]);
                            const short* __restrict__ idx_v =
                                H.index[t + tm.r_x][u + tm.r_y] + tm.r_z;
                            for (int v = 0; v <= tm.de_z; ++v) {
                                sum_k = simd_fmadd(
                                    vxy * Val(e_axis[tm.de_z][2][v]), R[idx_v[v]], sum_k);
                            }
                        }
                    }
                    Val* __restrict__ dst = dst_groups[tm.dst_group];
                    dst[tm.dst_offset] = simd_fmadd(
                        tm.sign > 0 ? pref_v : neg_pref_v, sum_k, dst[tm.dst_offset]);
                }(), ...);
            }(std::make_index_sequence<Plan.n_terms>{});
            return;
        }

        const int na = ncart(la);
        const int nb = ncart(lb);
        const std::size_t set = static_cast<std::size_t>(na) * nb;
        const auto comps_a = cca_components(la);
        const auto comps_b = cca_components(lb);
        const int stride_i = pool.stride_i;
        const int stride_j = pool.stride_j;
        const int u_stride = la + lb + Plan.deriv_order + 1;
        const int tu_stride = u_stride * u_stride;
        const int jz_stride = lb + 1;

        // Stage 1: Fused Z-contraction across all deduplicated `(de_z, r_z)` channels.
        for (int iz = 0; iz <= la; ++iz) {
            for (int jz = 0; jz <= lb; ++jz) {
                const int off_ij = iz * stride_i + jz * stride_j;
                const int vmax = iz + jz;
                const int l_xy = (la - iz) + (lb - jz);
                const std::size_t base_tu =
                    static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
                const int t_max_all = l_xy + Plan.max_tu_extra;

                for (int t = 0; t <= t_max_all; ++t) {
                    const int u_max_all = t_max_all - t;
                    for (int u = 0; u <= u_max_all; ++u) {
                        const int tu = t + u;
                        const int rem_z = (l_xy + Plan.deriv_order) - tu;
                        const short* __restrict__ idx_v = H.index[t][u];
                        Val rv[kMaxLTotal + 3];
                        for (int w = 0; w <= vmax + rem_z; ++w) {
                            rv[w] = R[idx_v[w]];
                        }

                        [&]<std::size_t... Zs>(std::index_sequence<Zs...>) noexcept {
                            ([&]() noexcept {
                                constexpr auto zc = Plan.z_chans[Zs];
                                if (tu <= l_xy + zc.tu_extra) {
                                    const double* __restrict__ ez =
                                        e_axis[zc.de_z][2] + off_ij;
                                    const int vlim = vmax + zc.de_z;
                                    Val acc = Val(ez[0]) * rv[zc.r_z];
                                    for (int v = 1; v <= vlim; ++v) {
                                        acc = simd_fmadd(Val(ez[v]), rv[v + zc.r_z], acc);
                                    }
                                    (t1_flat + Zs * t1_sz + base_tu + t * u_stride)[u] = acc;
                                }
                            }(), ...);
                        }(std::make_index_sequence<Plan.n_z>{});
                    }
                }
            }
        }

        // Stages 2 & 3: Deduplicated Y-channel contraction followed by X-contraction.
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

                const double* ex_ab[3] = {
                    e_axis[0][0] + ox,
                    (Plan.deriv_order >= 1 && e_axis[1][0] != nullptr) ? (e_axis[1][0] + ox) : nullptr,
                    (Plan.deriv_order >= 2 && e_axis[2][0] != nullptr) ? (e_axis[2][0] + ox) : nullptr,
                };
                const double* ey_ab[3] = {
                    e_axis[0][1] + oy,
                    (Plan.deriv_order >= 1 && e_axis[1][1] != nullptr) ? (e_axis[1][1] + oy) : nullptr,
                    (Plan.deriv_order >= 2 && e_axis[2][1] != nullptr) ? (e_axis[2][1] + oy) : nullptr,
                };

                Val U[Plan.n_y][kMaxLTotal + 3];
                const int t_lim_all = tx + Plan.max_t_extra;
                for (int t = 0; t <= t_lim_all; ++t) {
                    const std::size_t t_row_off = z_off + static_cast<std::size_t>(t * u_stride);
                    [&]<std::size_t... Ys>(std::index_sequence<Ys...>) noexcept {
                        ([&]() noexcept {
                            constexpr auto yc = Plan.y_chans[Ys];
                            if (t <= tx + yc.t_extra) {
                                const Val* __restrict__ r_row =
                                    t1_flat + static_cast<std::size_t>(yc.z_chan) * t1_sz +
                                    t_row_off + yc.r_y;
                                U[Ys][t] = hermite_dot_1d<Val>(
                                    ey_ab[yc.de_y], r_row, ty + yc.de_y);
                            }
                        }(), ...);
                    }(std::make_index_sequence<Plan.n_y>{});
                }

                [&]<std::size_t... Ks>(std::index_sequence<Ks...>) noexcept {
                    ([&]() noexcept {
                        constexpr auto tm = Plan.terms[Ks];
                        constexpr int y_id = Plan.y_of_term[Ks];
                        const Val sum_k = hermite_dot_1d<Val>(
                            ex_ab[tm.de_x], U[y_id] + tm.r_x, tx + tm.de_x);
                        Val* __restrict__ dst =
                            dst_groups[tm.dst_group] +
                            static_cast<std::size_t>(tm.dst_offset) * set;
                        dst[elem] = simd_fmadd(
                            tm.sign > 0 ? pref_v : neg_pref_v, sum_k, dst[elem]);
                    }(), ...);
                }(std::make_index_sequence<Plan.n_terms>{});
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
    constexpr auto kPlan = make_coulomb_1e_plan(0, kCoulomb1eTermsD0, true, false, false);
    Val* const groups[3] = {acc_out, nullptr, nullptr};
    execute_coulomb_1e_meta_kernel<Val, kPlan>(
        la, lb, pool, p, R, H, T1_0, /*t1_sz=*/0u, groups);
}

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
    constexpr auto kPlan = make_coulomb_1e_plan(1, kCoulomb1eTermsD1, WantC, WantX, false);
    Val* const groups[3] = {acc_c3, acc_x3, nullptr};
    execute_coulomb_1e_meta_kernel<Val, kPlan>(
        la, lb, pool, p, R, H, t1_flat, t1_sz, groups);
}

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
    constexpr auto kPlan = make_coulomb_1e_plan(2, kCoulomb1eTermsD2, WantC, WantC, WantX);
    Val* const groups[3] = {acc_cc6, acc_xc9, acc_xx6};
    execute_coulomb_1e_meta_kernel<Val, kPlan>(
        la, lb, pool, p, R, H, t1_flat, t1_sz, groups);
}

}  // namespace libaoint::engine::md_1e::detail
