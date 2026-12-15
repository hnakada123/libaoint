// SPDX-License-Identifier: Apache-2.0
//
// 3-stage Hermite sum-factorization McMurchie-Davidson kernels for point-charge
// / finite-Gaussian nuclear attraction potentials and their 1-pass analytical
// 1st and 2nd geometrical derivatives.

#include "md_1e.hpp"
#include "md_1e_internal.hpp"

#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace libaoint::engine::md_1e {

namespace {

using detail::HermiteTables;
using detail::PrimitivePair;
using detail::apply_component_normalization;
using detail::build_1d_shell_deriv_e;
using detail::compute_e_coefficients;
using detail::compute_r_integrals_simd;
using detail::for_each_primitive_pair;
using detail::hermite_tables;
using detail::kMaxAngularMomentum;
using detail::kMaxESize;
using detail::kMaxHermite;
using detail::kMaxLTotal;
using detail::num_hermite;
using detail::shell_max_exponent;
using detail::validate_charges;
using detail::validate_nuclear_deriv;
using detail::validate_shell;

constexpr int kMaxT1Size =
    (kMaxAngularMomentum + 1) * (kMaxAngularMomentum + 1) *
    (kMaxLTotal + 1) * (kMaxLTotal + 1);  // 8281

struct OpVop1dSet {
    static constexpr int kStrideT = kMaxLTotal + 1;                          // 13
    static constexpr int kStrideI = (kMaxAngularMomentum + 1) * kStrideT;    // 91
    static constexpr int kTableSz = (kMaxAngularMomentum + 1) * kStrideI;    // 637
    std::array<std::array<double, kTableSz>, 4> tbl;
};

struct NuclearScratch {
    std::array<std::array<double, kMaxESize>, 3> e;
    std::array<std::array<double, kMaxESize>, 3> de1;
    std::array<std::array<double, kMaxESize>, 3> de2;
    std::array<Simd, kMaxHermite> r_a;
    std::array<Simd, kMaxHermite> r_b;
    std::array<Vec8d, kMaxHermite> r8_a;
    std::array<Vec8d, kMaxHermite> r8_b;
    std::array<Simd, kMaxHermite> r_sum;
    std::array<std::array<Simd, kMaxT1Size>, 5> t1_simd;
    std::array<std::array<Vec8d, kMaxT1Size>, 4> t1_simd8;
    std::array<std::array<double, kMaxT1Size>, 4> t1_scalar;
    std::array<OpVop1dSet, 3> op_f0;
    std::array<OpVop1dSet, 3> op_df1;
    std::array<OpVop1dSet, 3> op_df2;
};

NuclearScratch& nuclear_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1eNuclear, NuclearScratch>();
}

const Simd* compute_r_integrals(
    int L,
    const PrimitivePair& pair,
    const std::array<double, 3>& A,
    const std::array<double, 3>& B,
    const PointCharge* charges,
    int nvalid,
    const Attenuation& v,
    NuclearScratch& scr)
{
    return compute_r_integrals_simd<Simd>(
        L, pair, A, B, charges, nvalid, v, scr.r_a.data(), scr.r_b.data());
}

const Vec8d* compute_r_integrals8(
    int L,
    const PrimitivePair& pair,
    const std::array<double, 3>& A,
    const std::array<double, 3>& B,
    const PointCharge* charges,
    const Attenuation& v,
    NuclearScratch& scr)
{
    return compute_r_integrals_simd<Vec8d>(
        L, pair, A, B, charges, 8, v, scr.r8_a.data(), scr.r8_b.data());
}

inline bool has_any_gaussian_charge(const PointCharge* charges, std::size_t ncharges) noexcept
{
    for (std::size_t i = 0; i < ncharges; ++i) {
        if (charges[i].zeta > 0.0 && std::isfinite(charges[i].zeta)) return true;
    }
    return false;
}

inline bool all_nuc_lanes_ge(const Vec4d& tv, double thresh) noexcept
{
#if defined(__AVX2__) && defined(LIBAOINT_SIMD_AVX)
    return _mm256_movemask_pd(_mm256_cmp_pd(tv.raw(), _mm256_set1_pd(thresh), _CMP_GE_OQ)) == 0xF;
#else
    alignas(32) double tmp[4];
    tv.store(tmp);
    return tmp[0] >= thresh && tmp[1] >= thresh && tmp[2] >= thresh && tmp[3] >= thresh;
#endif
}

inline bool all_nuc_lanes_ge(const Vec8d& tv, double thresh) noexcept
{
#if defined(LIBAOINT_SIMD_AVX512)
    return _mm512_cmp_pd_mask(tv.raw(), _mm512_set1_pd(thresh), _CMP_GE_OQ) == 0xFF;
#else
    return all_nuc_lanes_ge(tv.lo(), thresh) && all_nuc_lanes_ge(tv.hi(), thresh);
#endif
}

struct SmallChargePack4 {
    Simd acx;
    Simd acy;
    Simd acz;
    Simd bcx;
    Simd bcy;
    Simd bcz;
    Simd mq;
};

inline SmallChargePack4 pack_small_point_charges(
    const std::array<double, 3>& A,
    const std::array<double, 3>& B,
    const PointCharge* charges,
    std::size_t ncharges) noexcept
{
    alignas(32) double acx[4], acy[4], acz[4], bcx[4], bcy[4], bcz[4], mq[4];
    for (std::size_t lane = 0; lane < 4; ++lane) {
        const PointCharge& c = charges[lane < ncharges ? lane : 0];
        acx[lane] = A[0] - c.center[0];
        acy[lane] = A[1] - c.center[1];
        acz[lane] = A[2] - c.center[2];
        bcx[lane] = B[0] - c.center[0];
        bcy[lane] = B[1] - c.center[1];
        bcz[lane] = B[2] - c.center[2];
        mq[lane] = (lane < ncharges) ? -c.charge : 0.0;
    }
    return {
        Simd::load(acx), Simd::load(acy), Simd::load(acz),
        Simd::load(bcx), Simd::load(bcy), Simd::load(bcz),
        Simd::load(mq),
    };
}

// Evaluates Hermite Coulomb R^0_tuv for ONE primitive pair against <= 4 prepacked point charges.
inline const Simd* compute_r_1pair_small4(
    int L,
    const PrimitivePair& pair,
    const SmallChargePack4& cp,
    const Attenuation& v,
    const HermiteTables& H,
    Simd* __restrict__ r4_a,
    Simd* __restrict__ r4_b) noexcept
{
    const Simd wa(pair.wa_pos), wb(pair.wb_pos);
    const Simd pcv[3] = {
        simd_fmadd(wa, cp.acx, wb * cp.bcx),
        simd_fmadd(wa, cp.acy, wb * cp.bcy),
        simd_fmadd(wa, cp.acz, wb * cp.bcz),
    };
    const Simd d2_v = simd_fmadd(pcv[0], pcv[0], simd_fmadd(pcv[1], pcv[1], pcv[2] * pcv[2]));
    const Simd Tv = Simd(pair.zeta) * d2_v;
    const double asymp_t = 40.0 + 3.0 * static_cast<double>(L);

    const bool has_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double theta2 = has_erf ? (1.0 / (1.0 + pair.zeta / (v.omega * v.omega))) : 0.0;
    const bool with_erf = has_erf && (theta2 > 0.0);
    const bool with_full = (v.full != 0.0);

    Simd r000_v[kMaxLTotal + 1]{};
    Simd Fv[kBoysMaxM + 1];
    if (with_full) {
        const Simd fac0 = cp.mq * Simd(v.full);
        if (all_nuc_lanes_ge(Tv, asymp_t)) {
            const Simd invT = Simd(1.0) / Tv;
            const Simd step = Simd(-pair.zeta) * invT;
            Simd rm = fac0 * (Simd(0.5) * vec4_sqrt(Simd(kPi) * invT));
            r000_v[0] = rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * Simd(static_cast<double>(2 * m + 1))) * step;
                r000_v[m + 1] = rm;
            }
        } else {
            boys_func_exact_simd(Tv, L, Fv);
            Simd fac = fac0;
            const Simd neg2z(-2.0 * pair.zeta);
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = fac * Fv[m];
                fac *= neg2z;
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) r000_v[m] = Simd(0.0);
    }
    if (with_erf) {
        const Simd Te_v = Simd(theta2) * Tv;
        boys_func_exact_simd(Te_v, L, Fv);
        Simd fac = cp.mq * Simd(v.erf * std::sqrt(theta2));
        const Simd neg2z(-2.0 * pair.zeta * theta2);
        for (int m = 0; m <= L; ++m) {
            r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
            fac *= neg2z;
        }
    }
    return eval_tetrahedral_hermite_r(L, H, r000_v, pcv, r4_a, r4_b);
}

// Evaluates Hermite Coulomb R^0_tuv for TWO primitive pairs simultaneously in 8-lane Vec8d
// against <= 4 prepacked point charges: lanes 0..3 = p0 (`lo()`), lanes 4..7 = p1 (`hi()`).
inline const Vec8d* compute_r_2pairs_small4_vec8(
    int L,
    const PrimitivePair& p0,
    const PrimitivePair& p1,
    const SmallChargePack4& cp,
    const Attenuation& v,
    const HermiteTables& H,
    Vec8d* __restrict__ r8_a,
    Vec8d* __restrict__ r8_b) noexcept
{
    const Vec8d wa = Vec8d::from_pair(Simd(p0.wa_pos), Simd(p1.wa_pos));
    const Vec8d wb = Vec8d::from_pair(Simd(p0.wb_pos), Simd(p1.wb_pos));
    const Vec8d pcv[3] = {
        simd_fmadd(wa, Vec8d::from_pair(cp.acx, cp.acx), wb * Vec8d::from_pair(cp.bcx, cp.bcx)),
        simd_fmadd(wa, Vec8d::from_pair(cp.acy, cp.acy), wb * Vec8d::from_pair(cp.bcy, cp.bcy)),
        simd_fmadd(wa, Vec8d::from_pair(cp.acz, cp.acz), wb * Vec8d::from_pair(cp.bcz, cp.bcz)),
    };
    const Vec8d zeta_v = Vec8d::from_pair(Simd(p0.zeta), Simd(p1.zeta));
    const Vec8d d2_v = simd_fmadd(pcv[0], pcv[0], simd_fmadd(pcv[1], pcv[1], pcv[2] * pcv[2]));
    const Vec8d Tv = zeta_v * d2_v;
    const Vec8d mq8 = Vec8d::from_pair(cp.mq, cp.mq);
    const double asymp_t = 40.0 + 3.0 * static_cast<double>(L);

    const bool has_erf = (v.erf != 0.0 && v.omega != 0.0);
    const double inv_w2 = has_erf ? (1.0 / (v.omega * v.omega)) : 0.0;
    const double th2_0 = has_erf ? (1.0 / (1.0 + p0.zeta * inv_w2)) : 0.0;
    const double th2_1 = has_erf ? (1.0 / (1.0 + p1.zeta * inv_w2)) : 0.0;
    const bool with_erf = has_erf && (th2_0 > 0.0 || th2_1 > 0.0);
    const bool with_full = (v.full != 0.0);

    Vec8d r000_v[kMaxLTotal + 1]{};
    Vec8d Fv[kBoysMaxM + 1];
    if (with_full) {
        const Vec8d fac0 = mq8 * Vec8d(v.full);
        if (all_nuc_lanes_ge(Tv, asymp_t)) {
            const Vec8d invT = Vec8d(1.0) / Tv;
            const Vec8d step = (-zeta_v) * invT;
            Vec8d rm = fac0 * (Vec8d(0.5) * vec8_sqrt(Vec8d(kPi) * invT));
            r000_v[0] = rm;
            for (int m = 0; m < L; ++m) {
                rm = (rm * Vec8d(static_cast<double>(2 * m + 1))) * step;
                r000_v[m + 1] = rm;
            }
        } else {
            boys_func_exact_simd(Tv, L, Fv);
            Vec8d fac = fac0;
            const Vec8d neg2z = Vec8d(-2.0) * zeta_v;
            for (int m = 0; m <= L; ++m) {
                r000_v[m] = fac * Fv[m];
                fac *= neg2z;
            }
        }
    } else {
        for (int m = 0; m <= L; ++m) r000_v[m] = Vec8d(0.0);
    }
    if (with_erf) {
        const Vec8d th2_v = Vec8d::from_pair(Simd(th2_0), Simd(th2_1));
        const Vec8d sth_v = Vec8d::from_pair(Simd(std::sqrt(th2_0)), Simd(std::sqrt(th2_1)));
        boys_func_exact_simd(th2_v * Tv, L, Fv);
        Vec8d fac = mq8 * (Vec8d(v.erf) * sth_v);
        const Vec8d neg2z = (Vec8d(-2.0) * zeta_v) * th2_v;
        for (int m = 0; m <= L; ++m) {
            r000_v[m] = simd_fmadd(fac, Fv[m], r000_v[m]);
            fac *= neg2z;
        }
    }
    return eval_tetrahedral_hermite_r(L, H, r000_v, pcv, r8_a, r8_b);
}

template <class StackVec>
inline std::size_t collect_primitive_pairs(
    const Shell& a, const Shell& b,
    PrimitivePair* stk, std::size_t stk_cap,
    StackVec& heap, PrimitivePair*& out_ptr)
{
    const std::size_t max_p = a.primitives.size() * b.primitives.size();
    if (max_p > stk_cap) {
        heap.resize(max_p);
        out_ptr = heap.data();
    } else {
        out_ptr = stk;
    }
    std::size_t cnt = 0;
    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        out_ptr[cnt++] = pair;
    });
    return cnt;
}

template <class Value>
inline void build_nuclear_t1_z_d1(
    int la, int lb,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1_0,
    Value* __restrict__ T1_z) noexcept
{
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    for (int iz = 0; iz <= la; ++iz) {
        for (int jz = 0; jz <= lb; ++jz) {
            const double* __restrict__ ez = ez_table + iz * stride_i + jz * stride_j;
            const int vmax = iz + jz;
            const int l_xy = (la - iz) + (lb - jz);
            const std::size_t base_tu =
                static_cast<std::size_t>(iz * jz_stride + jz) * tu_stride;
            Value* __restrict__ dst0_tu = T1_0 + base_tu;
            Value* __restrict__ dstz_tu = T1_z + base_tu;
            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ dz = dstz_tu + t * u_stride;
                const int u_lim = l_xy - t;
                for (int u = 0; u <= u_lim; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u];
                    Value rv_curr = R[idx_v[0]];
                    Value rv_next = R[idx_v[1]];
                    const Value ez0(ez[0]);
                    Value acc0 = ez0 * rv_curr;
                    Value accz = ez0 * rv_next;
                    for (int v = 1; v <= vmax; ++v) {
                        rv_curr = rv_next;
                        rv_next = R[idx_v[v + 1]];
                        const Value ezv(ez[v]);
                        acc0 = simd_fmadd(ezv, rv_curr, acc0);
                        accz = simd_fmadd(ezv, rv_next, accz);
                    }
                    d0[u] = acc0;
                    dz[u] = accz;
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
inline void build_nuclear_t1_z_d2(
    int la, int lb,
    int stride_i, int stride_j,
    int u_stride,
    const double* __restrict__ ez_table,
    const double* __restrict__ dez_table,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ T1_0,
    Value* __restrict__ T1_z1,
    Value* __restrict__ T1_z2,
    Value* __restrict__ T1_dz1,
    Value* __restrict__ T1_dzz) noexcept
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
            Value* __restrict__ dst1_tu = T1_z1 + base_tu;
            Value* __restrict__ dst2_tu = T1_z2 + base_tu;
            Value* __restrict__ dst3_tu = T1_dz1 + base_tu;
            Value* __restrict__ dst4_tu = T1_dzz + base_tu;

            for (int t = 0; t <= l_xy; ++t) {
                Value* __restrict__ d0 = dst0_tu + t * u_stride;
                Value* __restrict__ d1 = dst1_tu + t * u_stride;
                Value* __restrict__ d2 = dst2_tu + t * u_stride;
                Value* __restrict__ d3 = dst3_tu + t * u_stride;
                Value* __restrict__ d4 = dst4_tu + t * u_stride;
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

// Stage-1 z-contraction for 3-stage Hermite sum-factorization (O(l^7) -> O(l^5)).
template <class Value>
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
                        acc += Value(ez[v]) * R[idx_v[v]];
                    }
                    dst_u[u] = acc;
                }
            }
        }
    }
}

template <class Value>
inline Value dot_1d(const double* __restrict__ e, const Value* __restrict__ u, int tmax) noexcept
{
    Value acc = Value(e[0]) * u[0];
    for (int t = 1; t <= tmax; ++t) {
        acc += Value(e[t]) * u[t];
    }
    return acc;
}

}  // namespace

void compute_nuclear_attraction_sum(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    std::fill(out, out + static_cast<std::size_t>(na) * nb, 0.0);
    if (ncharges == 0) return;

    if (a.l <= 1 && b.l <= 1) {
        static constexpr int kR2Idx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
        const int L_low = a.l + b.l;
        const int nh_low = (L_low == 0) ? 1 : (L_low == 1 ? 4 : 10);
        const HermiteTables& H = hermite_tables();
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];

        auto accum_low_d0 = [&](const PrimitivePair& pair, const double* rs) noexcept {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            if (L_low == 0) {
                out[0] += pref * rs[0];
            } else if (L_low == 1) {
                const auto& pw = (a.l == 1) ? pair.pa : pair.pb;
                out[0] += pref * (pw[0] * rs[0] + pair.sigma * rs[1]);
                out[1] += pref * (pw[1] * rs[0] + pair.sigma * rs[2]);
                out[2] += pref * (pw[2] * rs[0] + pair.sigma * rs[3]);
            } else {
                const double sig = pair.sigma;
                for (int m = 0; m < 3; ++m) {
                    const double pam = pair.pa[static_cast<std::size_t>(m)];
                    const double rm = rs[1 + m];
                    for (int n = 0; n < 3; ++n) {
                        const double pbn = pair.pb[static_cast<std::size_t>(n)];
                        double val = pam * (pbn * rs[0] + sig * rs[1 + n]) +
                                     sig * (pbn * rm + sig * rs[kR2Idx[m][n]]);
                        if (m == n) val += sig * rs[0];
                        out[3 * m + n] += pref * val;
                    }
                }
            }
        };

        if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
            const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
            PrimitivePair stk_pairs[128];
            std::vector<PrimitivePair> heap_pairs;
            PrimitivePair* pairs = nullptr;
            const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
            std::size_t p = 0;
            for (; p + 2 <= np; p += 2) {
                const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                    L_low, pairs[p], pairs[p + 1], cp, v, H, r8_a, r8_b);
                double rs0[10], rs1[10];
                for (int h = 0; h < nh_low; ++h) {
                    rs0[h] = hsum(R8[h].lo());
                    rs1[h] = hsum(R8[h].hi());
                }
                accum_low_d0(pairs[p], rs0);
                accum_low_d0(pairs[p + 1], rs1);
            }
            if (p < np) {
                const Simd* R4 = compute_r_1pair_small4(L_low, pairs[p], cp, v, H, r4_a, r4_b);
                double rs[10];
                for (int h = 0; h < nh_low; ++h) rs[h] = hsum(R4[h]);
                accum_low_d0(pairs[p], rs);
            }
            return;
        }

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            Simd r_sum[10];
            for (int h = 0; h < nh_low; ++h) r_sum[h] = Simd(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    L_low, pair, a.center, b.center, charges + c0, 8, v, r8_a, r8_b);
                for (int h = 0; h < nh_low; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    L_low, pair, a.center, b.center, charges + c0, nvalid, v, r4_a, r4_b);
                for (int h = 0; h < nh_low; ++h) r_sum[h] += R4[h];
            }
            double rs[10];
            for (int h = 0; h < nh_low; ++h) rs[h] = hsum(r_sum[h]);
            accum_low_d0(pair, rs);
        });
        return;
    }

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const int L_tot = a.l + b.l;
    const int stride_j = L_tot + 1;
    const int stride_i = (b.l + 1) * stride_j;
    const int u_stride = L_tot + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    const int nherm = num_hermite(L_tot);
    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    const double* const ex = scr.e[0].data();
    const double* const ey = scr.e[1].data();
    const double* const ez = scr.e[2].data();
    double* const T1 = scr.t1_scalar[0].data();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        for (std::size_t x = 0; x < 3; ++x) {
            compute_e_coefficients(a.l, b.l, pair.sigma, pair.pa[x], pair.pb[x], scr.e[x].data());
        }

        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);
        std::size_t c0 = 0;
        for (; c0 + 8 <= ncharges; c0 += 8) {
            const Vec8d* R8 = compute_r_integrals8(
                L_tot, pair, a.center, b.center, charges + c0, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
        }
        for (; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_tot, pair, a.center, b.center, charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
        }
        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 0, stride_i, stride_j, u_stride, ez, R_buf, H, T1);

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            double* __restrict__ row = out + static_cast<std::size_t>(ia) * nb;

            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                const double* __restrict__ t1_tu =
                    T1 + static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                const int tx = ca.lx + cb.lx;
                const int ty = ca.ly + cb.ly;

                double sum = 0.0;
                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ t1_u = t1_tu + t * u_stride;
                    double in_u = ey_ab[0] * t1_u[0];
                    for (int u = 1; u <= ty; ++u) {
                        in_u += ey_ab[u] * t1_u[u];
                    }
                    sum += ex_ab[t] * in_u;
                }
                row[ib] += prefactor * sum;
            }
        }
    });

    apply_component_normalization(a.l, b.l, out);
}

void compute_nuclear_deriv1_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_nuclear_deriv(a, b, 1, charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill(out, out + (6 + 3 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    if (a.l + b.l <= 1) {
        static constexpr int kR2Idx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
        const HermiteTables& H = hermite_tables();
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];

        if (a.l == 0 && b.l == 0) {
            const int X_ss =
                (a.center != b.center && shell_max_exponent(a) > shell_max_exponent(b)) ? 1 : 0;
            const int Y_ss = 1 - X_ss;
            auto accum_ss_d1_c4 = [&](const PrimitivePair& pair, const Simd* R4,
                                      std::size_t c0, int nvalid, double* rs_out) noexcept {
                const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
                const Simd vnp(-pref);
                double* const c_base = out + (6 + 3 * c0);
                for (int ax = 0; ax < 3; ++ax) {
                    alignas(32) double lanes[kSimdW];
                    (vnp * R4[1 + ax]).store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        c_base[3 * lane + ax] += lanes[lane];
                    }
                }
                for (int h = 0; h < 4; ++h) rs_out[h] = hsum(R4[h]);
            };
            auto finish_ss_d1_x = [&](const PrimitivePair& pair, const double* rs) noexcept {
                const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
                const double two_ax = 2.0 * (X_ss == 0 ? pair.alpha : pair.beta);
                const auto& px = (X_ss == 0) ? pair.pa : pair.pb;
                const double d1_x = two_ax * pair.sigma;
                out[3 * X_ss + 0] += pref * (two_ax * px[0] * rs[0] + d1_x * rs[1]);
                out[3 * X_ss + 1] += pref * (two_ax * px[1] * rs[0] + d1_x * rs[2]);
                out[3 * X_ss + 2] += pref * (two_ax * px[2] * rs[0] + d1_x * rs[3]);
            };

            if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
                const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
                const int nv = static_cast<int>(ncharges);
                PrimitivePair stk_pairs[128];
                std::vector<PrimitivePair> heap_pairs;
                PrimitivePair* pairs = nullptr;
                const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
                std::size_t p = 0;
                for (; p + 2 <= np; p += 2) {
                    const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                        1, pairs[p], pairs[p + 1], cp, v, H, r8_a, r8_b);
                    Simd R0[4], R1[4];
                    for (int h = 0; h < 4; ++h) {
                        R0[h] = R8[h].lo();
                        R1[h] = R8[h].hi();
                    }
                    double rs0[4], rs1[4];
                    accum_ss_d1_c4(pairs[p], R0, 0, nv, rs0);
                    accum_ss_d1_c4(pairs[p + 1], R1, 0, nv, rs1);
                    finish_ss_d1_x(pairs[p], rs0);
                    finish_ss_d1_x(pairs[p + 1], rs1);
                }
                if (p < np) {
                    const Simd* R4 = compute_r_1pair_small4(1, pairs[p], cp, v, H, r4_a, r4_b);
                    double rs[4];
                    accum_ss_d1_c4(pairs[p], R4, 0, nv, rs);
                    finish_ss_d1_x(pairs[p], rs);
                }
            } else {
                for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
                    const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
                    const double neg_pref = -pref;
                    Simd r_sum[4] = {Simd(0.0), Simd(0.0), Simd(0.0), Simd(0.0)};
                    std::size_t c0 = 0;
                    for (; c0 + 8 <= ncharges; c0 += 8) {
                        const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                            1, pair, a.center, b.center, charges + c0, 8, v, r8_a, r8_b);
                        for (int h = 0; h < 4; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                        const Vec8d vnp(neg_pref);
                        double* const c_base = out + (6 + 3 * c0);
                        for (int ax = 0; ax < 3; ++ax) {
                            alignas(64) double lanes[8];
                            (vnp * R8[1 + ax]).store(lanes);
                            for (int lane = 0; lane < 8; ++lane) {
                                c_base[3 * lane + ax] += lanes[lane];
                            }
                        }
                    }
                    for (; c0 < ncharges; c0 += kSimdW) {
                        const int nvalid =
                            static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                        const Simd* R4 = compute_r_integrals_simd<Simd>(
                            1, pair, a.center, b.center, charges + c0, nvalid, v, r4_a, r4_b);
                        for (int h = 0; h < 4; ++h) r_sum[h] += R4[h];
                        const Simd vnp(neg_pref);
                        double* const c_base = out + (6 + 3 * c0);
                        for (int ax = 0; ax < 3; ++ax) {
                            alignas(32) double lanes[kSimdW];
                            (vnp * R4[1 + ax]).store(lanes);
                            for (int lane = 0; lane < nvalid; ++lane) {
                                c_base[3 * lane + ax] += lanes[lane];
                            }
                        }
                    }
                    double rs[4];
                    for (int h = 0; h < 4; ++h) rs[h] = hsum(r_sum[h]);
                    finish_ss_d1_x(pair, rs);
                });
            }
            for (int ax = 0; ax < 3; ++ax) {
                double dy = -out[3 * X_ss + ax];
                for (std::size_t c = 0; c < ncharges; ++c) dy -= out[6 + 3 * c + ax];
                out[3 * Y_ss + ax] = dy;
            }
            return;
        }

        // Closed-form stack-only fast path for (s|p) and (p|s) (`set == 3`, `L_ext == 2`, `nherm == 10`).
        const int X_sp = (a.l == 0) ? 0 : 1;
        const int Y_sp = 1 - X_sp;
        double* const dX_sp = out + static_cast<std::size_t>(3 * X_sp) * 3u;
        double* const dY_sp = out + static_cast<std::size_t>(3 * Y_sp) * 3u;

        auto accum_sp_c4 = [&](const PrimitivePair& pair, const Simd* R4,
                               std::size_t c0, int nvalid) noexcept {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const Simd vnp(-pref);
            const auto& py = (X_sp == 0) ? pair.pb : pair.pa;
            const Simd vsig(pair.sigma);
            double* const c_base = out + (6 + 3 * c0) * 3u;
            for (int k = 0; k < 3; ++k) {
                const Simd rk = R4[1 + k];
                for (int m = 0; m < 3; ++m) {
                    const Simd v_km = vnp * (Simd(py[static_cast<std::size_t>(m)]) * rk +
                                             vsig * R4[kR2Idx[m][k]]);
                    alignas(32) double lanes[kSimdW];
                    v_km.store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        c_base[static_cast<std::size_t>(3 * lane + k) * 3u +
                               static_cast<std::size_t>(m)] += lanes[lane];
                    }
                }
            }
        };
        auto finish_sp_x = [&](const PrimitivePair& pair, const double* rs) noexcept {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double alpha_X = (X_sp == 0) ? pair.alpha : pair.beta;
            const double sc = 2.0 * alpha_X * pref;
            const auto& px = (X_sp == 0) ? pair.pa : pair.pb;
            const auto& py = (X_sp == 0) ? pair.pb : pair.pa;
            const double sig = pair.sigma;
            for (int k = 0; k < 3; ++k) {
                const double pxk = px[static_cast<std::size_t>(k)];
                const double rk = rs[1 + k];
                for (int m = 0; m < 3; ++m) {
                    const double pym = py[static_cast<std::size_t>(m)];
                    double val = pxk * (pym * rs[0] + sig * rs[1 + m]) +
                                 sig * (pym * rk + sig * rs[kR2Idx[k][m]]);
                    if (k == m) val += sig * rs[0];
                    dX_sp[3 * k + m] += sc * val;
                }
            }
        };

        if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
            const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
            const int nv = static_cast<int>(ncharges);
            PrimitivePair stk_pairs[128];
            std::vector<PrimitivePair> heap_pairs;
            PrimitivePair* pairs = nullptr;
            const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
            std::size_t p = 0;
            for (; p + 2 <= np; p += 2) {
                const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                    2, pairs[p], pairs[p + 1], cp, v, H, r8_a, r8_b);
                Simd R0[10], R1[10];
                double rs0[10], rs1[10];
                for (int h = 0; h < 10; ++h) {
                    R0[h] = R8[h].lo();
                    R1[h] = R8[h].hi();
                    rs0[h] = hsum(R0[h]);
                    rs1[h] = hsum(R1[h]);
                }
                accum_sp_c4(pairs[p], R0, 0, nv);
                accum_sp_c4(pairs[p + 1], R1, 0, nv);
                finish_sp_x(pairs[p], rs0);
                finish_sp_x(pairs[p + 1], rs1);
            }
            if (p < np) {
                const Simd* R4 = compute_r_1pair_small4(2, pairs[p], cp, v, H, r4_a, r4_b);
                double rs[10];
                for (int h = 0; h < 10; ++h) rs[h] = hsum(R4[h]);
                accum_sp_c4(pairs[p], R4, 0, nv);
                finish_sp_x(pairs[p], rs);
            }
        } else {
            for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
                const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
                const auto& py = (X_sp == 0) ? pair.pb : pair.pa;
                Simd r_sum[10];
                for (int h = 0; h < 10; ++h) r_sum[h] = Simd(0.0);
                std::size_t c0 = 0;
                for (; c0 + 8 <= ncharges; c0 += 8) {
                    const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                        2, pair, a.center, b.center, charges + c0, 8, v, r8_a, r8_b);
                    for (int h = 0; h < 10; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                    const Vec8d vnp(-pref), vsig(pair.sigma);
                    double* const c_base = out + (6 + 3 * c0) * 3u;
                    for (int k = 0; k < 3; ++k) {
                        const Vec8d rk = R8[1 + k];
                        for (int m = 0; m < 3; ++m) {
                            alignas(64) double lanes[8];
                            (vnp * (Vec8d(py[static_cast<std::size_t>(m)]) * rk +
                                    vsig * R8[kR2Idx[m][k]])).store(lanes);
                            for (int lane = 0; lane < 8; ++lane) {
                                c_base[static_cast<std::size_t>(3 * lane + k) * 3u +
                                       static_cast<std::size_t>(m)] += lanes[lane];
                            }
                        }
                    }
                }
                for (; c0 < ncharges; c0 += kSimdW) {
                    const int nvalid =
                        static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                    const Simd* R4 = compute_r_integrals_simd<Simd>(
                        2, pair, a.center, b.center, charges + c0, nvalid, v, r4_a, r4_b);
                    for (int h = 0; h < 10; ++h) r_sum[h] += R4[h];
                    accum_sp_c4(pair, R4, c0, nvalid);
                }
                double rs[10];
                for (int h = 0; h < 10; ++h) rs[h] = hsum(r_sum[h]);
                finish_sp_x(pair, rs);
            });
        }

        for (int ax = 0; ax < 3; ++ax) {
            const double* sx_ptr = dX_sp + 3 * ax;
            double* dy_ptr = dY_sp + 3 * ax;
            for (int m = 0; m < 3; ++m) dy_ptr[m] = -sx_ptr[m];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* sc_ptr = out + (6 + 3 * c + static_cast<std::size_t>(ax)) * 3u;
                for (int m = 0; m < 3; ++m) dy_ptr[m] -= sc_ptr[m];
            }
        }
        return;
    }

    const int X = (a.l < b.l) ? 0
                : (a.l > b.l) ? 1
                              : ((a.center != b.center &&
                                  shell_max_exponent(a) > shell_max_exponent(b))
                                     ? 1
                                     : 0);
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? 1 : 0);
    const int jmax = b.l + (X == 1 ? 1 : 0);
    const int L_ext = a.l + b.l + 1;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const int nherm_ext = num_hermite(L_ext);

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    double* const dX = out + static_cast<std::size_t>(3 * X) * set;
    double* const dY = out + static_cast<std::size_t>(3 * Y) * set;

    const int u_stride = L_ext + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    const std::size_t t1_sz_d1 =
        static_cast<std::size_t>(a.l + 1) * (b.l + 1) * static_cast<std::size_t>(tu_stride);

    // Use stack-local contiguous L1 buffers when a.l + b.l <= 3 (t1_sz_d1 <= 6*25 = 150),
    // avoiding touching the 3.8 MB TLS NuclearScratch completely for small angular momenta.
    constexpr std::size_t kStackT1D1 = 160u;
    const bool use_stack_d1 = (t1_sz_d1 <= kStackT1D1 && nherm_ext <= 56);
    double e_stk[3][128], de1_stk[3][128];
    alignas(32) Simd t1_simd_stk[2 * kStackT1D1];
    alignas(64) Vec8d t1_simd8_stk[2 * kStackT1D1];
    double t1_scalar_stk[2 * kStackT1D1];
    alignas(32) Simd r4_a_stk[56], r4_b_stk[56], r_sum_stk[56];
    alignas(64) Vec8d r8_a_stk[56], r8_b_stk[56];

    NuclearScratch* scr_ptr = use_stack_d1 ? nullptr : &nuclear_scratch();
    double* const e_ptr[3] = {
        use_stack_d1 ? e_stk[0] : scr_ptr->e[0].data(),
        use_stack_d1 ? e_stk[1] : scr_ptr->e[1].data(),
        use_stack_d1 ? e_stk[2] : scr_ptr->e[2].data(),
    };
    double* const de1_ptr[3] = {
        use_stack_d1 ? de1_stk[0] : scr_ptr->de1[0].data(),
        use_stack_d1 ? de1_stk[1] : scr_ptr->de1[1].data(),
        use_stack_d1 ? de1_stk[2] : scr_ptr->de1[2].data(),
    };
    const double* const ex = e_ptr[0];
    const double* const ey = e_ptr[1];
    const double* const ez = e_ptr[2];
    const double* const dex = de1_ptr[0];
    const double* const dey = de1_ptr[1];
    const double* const dez = de1_ptr[2];

    Simd* const T1_0 = use_stack_d1 ? t1_simd_stk : scr_ptr->t1_simd[0].data();
    Simd* const T1_z = T1_0 + t1_sz_d1;
    Vec8d* const T18_0 = use_stack_d1 ? t1_simd8_stk : scr_ptr->t1_simd8[0].data();
    Vec8d* const T18_z = T18_0 + t1_sz_d1;
    double* const T1s_e = use_stack_d1 ? t1_scalar_stk : scr_ptr->t1_scalar[0].data();
    double* const T1s_de = T1s_e + t1_sz_d1;
    Simd* const r4_a_p = use_stack_d1 ? r4_a_stk : scr_ptr->r_a.data();
    Simd* const r4_b_p = use_stack_d1 ? r4_b_stk : scr_ptr->r_b.data();
    Vec8d* const r8_a_p = use_stack_d1 ? r8_a_stk : scr_ptr->r8_a.data();
    Vec8d* const r8_b_p = use_stack_d1 ? r8_b_stk : scr_ptr->r8_b.data();
    Simd* const r_sum = use_stack_d1 ? r_sum_stk : scr_ptr->r_sum.data();

    auto eval_pair_d1_from_R4 = [&](const PrimitivePair& pair, const Simd* pre_R4, int pre_nv) {
        const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
        const double two_mu = 4.0 * pair.alpha * pair.beta * pair.sigma;
        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs], e_ptr[axs]);
            build_1d_shell_deriv_e(a.l, b.l, X, 1, alpha_X, stride_i, stride_j,
                                   e_ptr[axs], de1_ptr[axs], nullptr, two_mu);
        }

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        const Simd neg_pref_v(-prefactor);
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        auto process_c4_batch = [&](const Simd* R, std::size_t c0, int nvalid) {
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];
            build_nuclear_t1_z_d1<Simd>(
                a.l, b.l, stride_i, stride_j, u_stride, ez, R, H, T1_0, T1_z);

            double* const c_base = out + (6 + 3 * c0) * set;
            for (int ia = 0; ia < na; ++ia) {
                const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                for (int ib = 0; ib < nb; ++ib) {
                    const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                    const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                    const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                    const std::size_t z_off =
                        static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                    const Simd* __restrict__ t1_0 = T1_0 + z_off;
                    const Simd* __restrict__ t1_z = T1_z + z_off;
                    const int tx = ca.lx + cb.lx;
                    const int ty = ca.ly + cb.ly;

                    Simd U0[kMaxLTotal + 1];
                    Simd s1_y(0.0), s2_z(0.0);
                    for (int t = 0; t <= tx; ++t) {
                        const Simd* __restrict__ r0 = t1_0 + t * u_stride;
                        const Simd* __restrict__ rz = t1_z + t * u_stride;
                        Simd u0 = Simd(ey_ab[0]) * r0[0];
                        Simd uy = Simd(ey_ab[0]) * r0[1];
                        Simd uz = Simd(ey_ab[0]) * rz[0];
                        for (int u = 1; u <= ty; ++u) {
                            const Simd eyv(ey_ab[u]);
                            u0 += eyv * r0[u];
                            uy += eyv * r0[u + 1];
                            uz += eyv * rz[u];
                        }
                        U0[t] = u0;
                        const Simd exv(ex_ab[t]);
                        s1_y += exv * uy;
                        s2_z += exv * uz;
                    }
                    {
                        const Simd* __restrict__ r0_hi = t1_0 + (tx + 1) * u_stride;
                        Simd u0_hi = Simd(ey_ab[0]) * r0_hi[0];
                        for (int u = 1; u <= ty; ++u) {
                            u0_hi += Simd(ey_ab[u]) * r0_hi[u];
                        }
                        U0[tx + 1] = u0_hi;
                    }
                    const Simd s0_x = dot_1d<Simd>(ex_ab, U0 + 1, tx);
                    const Simd s3[3] = {neg_pref_v * s0_x, neg_pref_v * s1_y, neg_pref_v * s2_z};
                    const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                    for (int ax = 0; ax < 3; ++ax) {
                        alignas(32) double lanes[kSimdW];
                        s3[ax].store(lanes);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            c_base[static_cast<std::size_t>(3 * lane + ax) * set + elem] +=
                                lanes[lane];
                        }
                    }
                }
            }
        };

        if (pre_R4 != nullptr) {
            process_c4_batch(pre_R4, 0, pre_nv);
        } else {
            std::size_t c0 = 0;
            if (ncharges >= 8) {
                const Vec8d neg_pref_v8(-prefactor);
                for (; c0 + 8 <= ncharges; c0 += 8) {
                    const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                        L_ext, pair, a.center, b.center, charges + c0, 8, v, r8_a_p, r8_b_p);
                    for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();

                    build_nuclear_t1_z_d1<Vec8d>(
                        a.l, b.l, stride_i, stride_j, u_stride, ez, R8, H, T18_0, T18_z);

                    double* const c_base = out + (6 + 3 * c0) * set;
                    for (int ia = 0; ia < na; ++ia) {
                        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
                        for (int ib = 0; ib < nb; ++ib) {
                            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                            const double* __restrict__ ex_ab = ex + ca.lx * stride_i + cb.lx * stride_j;
                            const double* __restrict__ ey_ab = ey + ca.ly * stride_i + cb.ly * stride_j;
                            const std::size_t z_off =
                                static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                            const Vec8d* __restrict__ t1_0 = T18_0 + z_off;
                            const Vec8d* __restrict__ t1_z = T18_z + z_off;
                            const int tx = ca.lx + cb.lx;
                            const int ty = ca.ly + cb.ly;

                            Vec8d U0[kMaxLTotal + 1];
                            Vec8d s1_y(0.0), s2_z(0.0);
                            for (int t = 0; t <= tx; ++t) {
                                const Vec8d* __restrict__ r0 = t1_0 + t * u_stride;
                                const Vec8d* __restrict__ rz = t1_z + t * u_stride;
                                Vec8d u0 = Vec8d(ey_ab[0]) * r0[0];
                                Vec8d uy = Vec8d(ey_ab[0]) * r0[1];
                                Vec8d uz = Vec8d(ey_ab[0]) * rz[0];
                                for (int u = 1; u <= ty; ++u) {
                                    const Vec8d eyv(ey_ab[u]);
                                    u0 += eyv * r0[u];
                                    uy += eyv * r0[u + 1];
                                    uz += eyv * rz[u];
                                }
                                U0[t] = u0;
                                const Vec8d exv(ex_ab[t]);
                                s1_y += exv * uy;
                                s2_z += exv * uz;
                            }
                            {
                                const Vec8d* __restrict__ r0_hi = t1_0 + (tx + 1) * u_stride;
                                Vec8d u0_hi = Vec8d(ey_ab[0]) * r0_hi[0];
                                for (int u = 1; u <= ty; ++u) {
                                    u0_hi += Vec8d(ey_ab[u]) * r0_hi[u];
                                }
                                U0[tx + 1] = u0_hi;
                            }
                            const Vec8d s0_x = dot_1d<Vec8d>(ex_ab, U0 + 1, tx);
                            const Vec8d s3[3] = {
                                neg_pref_v8 * s0_x, neg_pref_v8 * s1_y, neg_pref_v8 * s2_z};
                            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                            for (int ax = 0; ax < 3; ++ax) {
                                alignas(64) double lanes[8];
                                s3[ax].store(lanes);
                                for (int lane = 0; lane < 8; ++lane) {
                                    c_base[static_cast<std::size_t>(3 * lane + ax) * set + elem] +=
                                        lanes[lane];
                                }
                            }
                        }
                    }
                }
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals_simd<Simd>(
                    L_ext, pair, a.center, b.center, charges + c0, nvalid, v, r4_a_p, r4_b_p);
                process_c4_batch(R, c0, nvalid);
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 1, stride_i, stride_j, u_stride, ez, R_buf, H, T1s_e);
        build_t1_z_table<double>(
            a.l, b.l, 1, 0, 0, stride_i, stride_j, u_stride, dez, R_buf, H, T1s_de);

        for (int ia = 0; ia < na; ++ia) {
            const auto& ca = comps_a[static_cast<std::size_t>(ia)];
            for (int ib = 0; ib < nb; ++ib) {
                const auto& cb = comps_b[static_cast<std::size_t>(ib)];
                const int ox = ca.lx * stride_i + cb.lx * stride_j;
                const int oy = ca.ly * stride_i + cb.ly * stride_j;
                const int tx = ca.lx + cb.lx, ty = ca.ly + cb.ly;
                const std::size_t z_off =
                    static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride;
                const double* __restrict__ t1_e = T1s_e + z_off;
                const double* __restrict__ t1_de = T1s_de + z_off;
                const double* __restrict__ ex_ab = ex + ox;
                const double* __restrict__ dex_ab = dex + ox;
                const double* __restrict__ ey_ab = ey + oy;
                const double* __restrict__ dey_ab = dey + oy;

                double U_e[kMaxLTotal + 1];
                double val_y = 0.0, val_z = 0.0;
                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ re = t1_e + t * u_stride;
                    const double* __restrict__ rde = t1_de + t * u_stride;
                    double ue = ey_ab[0] * re[0];
                    double udey = dey_ab[0] * re[0];
                    double udez = ey_ab[0] * rde[0];
                    for (int u = 1; u <= ty; ++u) {
                        ue += ey_ab[u] * re[u];
                        udey += dey_ab[u] * re[u];
                        udez += ey_ab[u] * rde[u];
                    }
                    udey += dey_ab[ty + 1] * re[ty + 1];
                    U_e[t] = ue;
                    val_y += ex_ab[t] * udey;
                    val_z += ex_ab[t] * udez;
                }
                {
                    const double* __restrict__ re_hi = t1_e + (tx + 1) * u_stride;
                    double ue_hi = ey_ab[0] * re_hi[0];
                    for (int u = 1; u <= ty; ++u) ue_hi += ey_ab[u] * re_hi[u];
                    U_e[tx + 1] = ue_hi;
                }
                const double val_x = dot_1d<double>(dex_ab, U_e, tx + 1);

                const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
                dX[0 * set + elem] += prefactor * val_x;
                dX[1 * set + elem] += prefactor * val_y;
                dX[2 * set + elem] += prefactor * val_z;
            }
        }
    };

    if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
        const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
        const int nv = static_cast<int>(ncharges);
        PrimitivePair stk_pairs[128];
        std::vector<PrimitivePair> heap_pairs;
        PrimitivePair* pairs = nullptr;
        const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
        std::size_t p = 0;
        for (; p + 2 <= np; p += 2) {
            const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                L_ext, pairs[p], pairs[p + 1], cp, v, H, r8_a_p, r8_b_p);
            for (int h = 0; h < nherm_ext; ++h) {
                r4_a_p[h] = R8[h].lo();
                r4_b_p[h] = R8[h].hi();
            }
            eval_pair_d1_from_R4(pairs[p], r4_a_p, nv);
            eval_pair_d1_from_R4(pairs[p + 1], r4_b_p, nv);
        }
        if (p < np) {
            const Simd* R4 = compute_r_1pair_small4(L_ext, pairs[p], cp, v, H, r4_a_p, r4_b_p);
            eval_pair_d1_from_R4(pairs[p], R4, nv);
        }
    } else {
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            eval_pair_d1_from_R4(pair, nullptr, 0);
        });
    }

    for (int ax = 0; ax < 3; ++ax) {
        apply_component_normalization(a.l, b.l, dX + static_cast<std::size_t>(ax) * set);
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int ax = 0; ax < 3; ++ax) {
            apply_component_normalization(
                a.l, b.l, out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set);
        }
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* sx_ptr = dX + static_cast<std::size_t>(ax) * set;
        double* dy_ptr = dY + static_cast<std::size_t>(ax) * set;
        for (std::size_t k = 0; k < set; ++k) dy_ptr[k] = -sx_ptr[k];
        for (std::size_t c = 0; c < ncharges; ++c) {
            const double* sc_ptr = out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set;
            for (std::size_t k = 0; k < set; ++k) dy_ptr[k] -= sc_ptr[k];
        }
    }
}

void compute_nuclear_deriv2_1pass(
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_nuclear_deriv(a, b, 2, charges, ncharges);

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    std::fill(out, out + (21 + 24 * ncharges) * set, 0.0);
    if (ncharges == 0) return;

    if (a.l == 0 && b.l == 0) {
        static constexpr int kR2Idx[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
        const HermiteTables& H = hermite_tables();
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];
        const int X_ss =
            (a.center != b.center && shell_max_exponent(a) > shell_max_exponent(b)) ? 1 : 0;
        const int Y_ss = 1 - X_ss;

        auto s_slot = [&](int p, int q) -> double& {
            return out[tri_index(6, p, q)];
        };
        auto c_slot = [&](std::size_t c, int k) -> double& {
            return out[21 + 24 * c + static_cast<std::size_t>(k)];
        };
        auto accum_ss_d2_c4 = [&](const PrimitivePair& pair, const Simd* R4,
                                  std::size_t c0, int nvalid) noexcept {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double two_ax = 2.0 * (X_ss == 0 ? pair.alpha : pair.beta);
            const auto& px = (X_ss == 0) ? pair.pa : pair.pb;
            const double g_x[3] = {two_ax * px[0], two_ax * px[1], two_ax * px[2]};
            const double h_x = two_ax * pair.sigma;
            const Simd vp(pref), vnp(-pref), vhx(h_x);
            for (int uv = 0; uv < 6; ++uv) {
                alignas(32) double lanes[kSimdW];
                (vp * R4[4 + uv]).store(lanes);
                for (int l = 0; l < nvalid; ++l) {
                    c_slot(c0 + static_cast<std::size_t>(l), 18 + uv) += lanes[l];
                }
            }
            for (int i = 0; i < 3; ++i) {
                const Simd vgi(g_x[i]);
                for (int j = 0; j < 3; ++j) {
                    alignas(32) double lanes[kSimdW];
                    (vnp * (vgi * R4[1 + j] + vhx * R4[kR2Idx[i][j]])).store(lanes);
                    for (int l = 0; l < nvalid; ++l) {
                        c_slot(c0 + static_cast<std::size_t>(l), 9 * X_ss + 3 * i + j) += lanes[l];
                    }
                }
            }
        };
        auto finish_ss_d2_xx = [&](const PrimitivePair& pair, const double* rs) noexcept {
            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double two_ax = 2.0 * (X_ss == 0 ? pair.alpha : pair.beta);
            const auto& px = (X_ss == 0) ? pair.pa : pair.pb;
            const double g_x[3] = {two_ax * px[0], two_ax * px[1], two_ax * px[2]};
            const double h_x = two_ax * pair.sigma;
            const double diag_sub = (2.0 * pair.alpha * pair.beta / pair.zeta) * rs[0];
            const double h_x2 = h_x * h_x;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    double val = g_x[i] * g_x[j] * rs[0] +
                                 h_x * (g_x[i] * rs[1 + j] + g_x[j] * rs[1 + i]) +
                                 h_x2 * rs[kR2Idx[i][j]];
                    if (i == j) val -= diag_sub;
                    s_slot(3 * X_ss + i, 3 * X_ss + j) += pref * val;
                }
            }
        };

        if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
            const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
            const int nv = static_cast<int>(ncharges);
            PrimitivePair stk_pairs[128];
            std::vector<PrimitivePair> heap_pairs;
            PrimitivePair* pairs = nullptr;
            const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
            std::size_t p = 0;
            for (; p + 2 <= np; p += 2) {
                const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                    2, pairs[p], pairs[p + 1], cp, v, H, r8_a, r8_b);
                Simd R0[10], R1[10];
                double rs0[10], rs1[10];
                for (int h = 0; h < 10; ++h) {
                    R0[h] = R8[h].lo();
                    R1[h] = R8[h].hi();
                    rs0[h] = hsum(R0[h]);
                    rs1[h] = hsum(R1[h]);
                }
                accum_ss_d2_c4(pairs[p], R0, 0, nv);
                accum_ss_d2_c4(pairs[p + 1], R1, 0, nv);
                finish_ss_d2_xx(pairs[p], rs0);
                finish_ss_d2_xx(pairs[p + 1], rs1);
            }
            if (p < np) {
                const Simd* R4 = compute_r_1pair_small4(2, pairs[p], cp, v, H, r4_a, r4_b);
                double rs[10];
                for (int h = 0; h < 10; ++h) rs[h] = hsum(R4[h]);
                accum_ss_d2_c4(pairs[p], R4, 0, nv);
                finish_ss_d2_xx(pairs[p], rs);
            }
        } else {
            for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
                const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
                const double neg_pref = -pref;
                const double two_ax = 2.0 * (X_ss == 0 ? pair.alpha : pair.beta);
                const auto& px = (X_ss == 0) ? pair.pa : pair.pb;
                const double g_x[3] = {two_ax * px[0], two_ax * px[1], two_ax * px[2]};
                const double h_x = two_ax * pair.sigma;
                Simd r_sum[10];
                for (int h = 0; h < 10; ++h) r_sum[h] = Simd(0.0);

                std::size_t c0 = 0;
                for (; c0 + 8 <= ncharges; c0 += 8) {
                    const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                        2, pair, a.center, b.center, charges + c0, 8, v, r8_a, r8_b);
                    for (int h = 0; h < 10; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                    const Vec8d vp(pref), vnp(neg_pref), vhx(h_x);
                    for (int uv = 0; uv < 6; ++uv) {
                        alignas(64) double lanes[8];
                        (vp * R8[4 + uv]).store(lanes);
                        for (int l = 0; l < 8; ++l) {
                            c_slot(c0 + static_cast<std::size_t>(l), 18 + uv) += lanes[l];
                        }
                    }
                    for (int i = 0; i < 3; ++i) {
                        const Vec8d vgi(g_x[i]);
                        for (int j = 0; j < 3; ++j) {
                            alignas(64) double lanes[8];
                            (vnp * (vgi * R8[1 + j] + vhx * R8[kR2Idx[i][j]])).store(lanes);
                            for (int l = 0; l < 8; ++l) {
                                c_slot(c0 + static_cast<std::size_t>(l), 9 * X_ss + 3 * i + j) += lanes[l];
                            }
                        }
                    }
                }
                for (; c0 < ncharges; c0 += kSimdW) {
                    const int nvalid =
                        static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                    const Simd* R4 = compute_r_integrals_simd<Simd>(
                        2, pair, a.center, b.center, charges + c0, nvalid, v, r4_a, r4_b);
                    for (int h = 0; h < 10; ++h) r_sum[h] += R4[h];
                    accum_ss_d2_c4(pair, R4, c0, nvalid);
                }

                double rs[10];
                for (int h = 0; h < 10; ++h) rs[h] = hsum(r_sum[h]);
                finish_ss_d2_xx(pair, rs);
            });
        }

        for (std::size_t c = 0; c < ncharges; ++c) {
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double xc = c_slot(c, 9 * X_ss + 3 * i + j);
                    const double cc = c_slot(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                    c_slot(c, 9 * Y_ss + 3 * i + j) = -xc - cc;
                }
            }
        }
        auto s_ab_ss = [&](int ix, int jy) -> double& {
            return (X_ss == 0) ? s_slot(ix, 3 + jy) : s_slot(jy, 3 + ix);
        };
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double hxy = -s_slot(3 * X_ss + std::min(i, j), 3 * X_ss + std::max(i, j));
                for (std::size_t c = 0; c < ncharges; ++c) hxy -= c_slot(c, 9 * X_ss + 3 * i + j);
                s_ab_ss(i, j) = hxy;
            }
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                double hyy = -s_ab_ss(j, i);
                for (std::size_t c = 0; c < ncharges; ++c) hyy -= c_slot(c, 9 * Y_ss + 3 * i + j);
                s_slot(3 * Y_ss + i, 3 * Y_ss + j) = hyy;
            }
        }
        return;
    }

    const int X = (a.l < b.l) ? 0
                : (a.l > b.l) ? 1
                              : ((a.center != b.center &&
                                  shell_max_exponent(a) > shell_max_exponent(b))
                                     ? 1
                                     : 0);
    const int Y = 1 - X;
    const int imax = a.l + (X == 0 ? 2 : 0);
    const int jmax = b.l + (X == 1 ? 2 : 0);
    const int L_ext = a.l + b.l + 2;
    const int stride_j = L_ext + 1;
    const int stride_i = (jmax + 1) * stride_j;
    const int nherm_ext = num_hermite(L_ext);

    const auto& comps_a = md_eri::cartesian_components(a.l);
    const auto& comps_b = md_eri::cartesian_components(b.l);
    const HermiteTables& H = hermite_tables();
    auto shell_set = [&](int p, int q) {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set;
    };
    auto charge_set = [&](std::size_t c, int k) {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set;
    };

    const int u_stride = L_ext + 1;
    const int tu_stride = u_stride * u_stride;
    const int jz_stride = b.l + 1;
    const std::size_t t1_sz_d2 =
        static_cast<std::size_t>(a.l + 1) * (b.l + 1) * static_cast<std::size_t>(tu_stride);

    // Stack-local contiguous L1 buffers when a.l + b.l <= 2 (t1_sz_d2 <= 4*25 = 100),
    // avoiding touching the 3.8 MB TLS NuclearScratch completely for s/p/d small pairs.
    constexpr std::size_t kStackT1D2 = 108u;
    const bool use_stack_d2 = (t1_sz_d2 <= kStackT1D2 && nherm_ext <= 35);
    double e2_stk[3][128], de1_2_stk[3][128], de2_2_stk[3][128];
    alignas(32) Simd t1_d2_stk[5 * kStackT1D2];
    alignas(64) Vec8d t18_d2_stk[5 * kStackT1D2];
    double t1s_d2_stk[3 * kStackT1D2];
    alignas(32) Simd r4_a2_stk[35], r4_b2_stk[35], r_sum2_stk[35];
    alignas(64) Vec8d r8_a2_stk[35], r8_b2_stk[35];

    NuclearScratch* scr_ptr = use_stack_d2 ? nullptr : &nuclear_scratch();
    double* const e_ax[3] = {
        use_stack_d2 ? e2_stk[0] : scr_ptr->e[0].data(),
        use_stack_d2 ? e2_stk[1] : scr_ptr->e[1].data(),
        use_stack_d2 ? e2_stk[2] : scr_ptr->e[2].data(),
    };
    double* const de1_ax[3] = {
        use_stack_d2 ? de1_2_stk[0] : scr_ptr->de1[0].data(),
        use_stack_d2 ? de1_2_stk[1] : scr_ptr->de1[1].data(),
        use_stack_d2 ? de1_2_stk[2] : scr_ptr->de1[2].data(),
    };
    double* const de2_ax[3] = {
        use_stack_d2 ? de2_2_stk[0] : scr_ptr->de2[0].data(),
        use_stack_d2 ? de2_2_stk[1] : scr_ptr->de2[1].data(),
        use_stack_d2 ? de2_2_stk[2] : scr_ptr->de2[2].data(),
    };

    Simd* const T1_0 = use_stack_d2 ? t1_d2_stk : scr_ptr->t1_simd[0].data();
    Simd* const T1_z1 = T1_0 + t1_sz_d2;
    Simd* const T1_z2 = T1_z1 + t1_sz_d2;
    Simd* const T1_dz1 = T1_z2 + t1_sz_d2;
    Simd* const T1_dz1_z1 = T1_dz1 + t1_sz_d2;

    // 5 * t1_sz_d2 <= 5 * 5915 = 29575 <= 4 * kMaxT1Size = 33124 in scr.t1_simd8.
    Vec8d* const T18_0 = use_stack_d2 ? t18_d2_stk : scr_ptr->t1_simd8[0].data();
    Vec8d* const T18_z1 = T18_0 + t1_sz_d2;
    Vec8d* const T18_z2 = T18_z1 + t1_sz_d2;
    Vec8d* const T18_dz1 = T18_z2 + t1_sz_d2;
    Vec8d* const T18_dz1_z1 = T18_dz1 + t1_sz_d2;

    double* const T1s_e = use_stack_d2 ? t1s_d2_stk : scr_ptr->t1_scalar[0].data();
    double* const T1s_de1 = T1s_e + t1_sz_d2;
    double* const T1s_de2 = T1s_de1 + t1_sz_d2;

    Simd* const r4_a_p = use_stack_d2 ? r4_a2_stk : scr_ptr->r_a.data();
    Simd* const r4_b_p = use_stack_d2 ? r4_b2_stk : scr_ptr->r_b.data();
    Vec8d* const r8_a_p = use_stack_d2 ? r8_a2_stk : scr_ptr->r8_a.data();
    Vec8d* const r8_b_p = use_stack_d2 ? r8_b2_stk : scr_ptr->r8_b.data();
    Simd* const r_sum = use_stack_d2 ? r_sum2_stk : scr_ptr->r_sum.data();

    auto contract_d2_charge_batch = [&]<class Val, int Lanes>(
                                        const Val* R,
                                        std::size_t c0,
                                        int nvalid,
                                        double prefactor,
                                        Val* t0_buf, Val* tz1_buf, Val* tz2_buf,
                                        Val* tdz1_buf, Val* tdzz_buf) {
        build_nuclear_t1_z_d2<Val>(
            a.l, b.l, stride_i, stride_j, u_stride, e_ax[2], de1_ax[2], R, H,
            t0_buf, tz1_buf, tz2_buf, tdz1_buf, tdzz_buf);
        const Val pref_v(prefactor);
        const Val neg_pref_v(-prefactor);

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

                const double* __restrict__ ex_ab = e_ax[0] + ox;
                const double* __restrict__ dex_ab = de1_ax[0] + ox;
                const double* __restrict__ ey_ab = e_ax[1] + oy;
                const double* __restrict__ dey_ab = de1_ax[1] + oy;

                const Val* __restrict__ t1_0 = t0_buf + z_off;
                const Val* __restrict__ t1_z1 = tz1_buf + z_off;
                const Val* __restrict__ t1_z2 = tz2_buf + z_off;
                const Val* __restrict__ t1_dz1 = tdz1_buf + z_off;
                const Val* __restrict__ t1_dz1_z1 = tdzz_buf + z_off;

                Val U0[kMaxLTotal + 1];
                Val U0_u1[kMaxLTotal + 1];
                Val Uz1[kMaxLTotal + 1];
                Val Ud0[kMaxLTotal + 1];
                Val U_dz1[kMaxLTotal + 1];

                Val cc_yy(0.0), cc_yz(0.0), cc_zz(0.0);
                Val xc_11(0.0), xc_12(0.0), xc_21(0.0), xc_22(0.0);

                for (int t = 0; t <= tx; ++t) {
                    const Val* __restrict__ r0 = t1_0 + t * u_stride;
                    const Val* __restrict__ rz1 = t1_z1 + t * u_stride;
                    const Val* __restrict__ rz2 = t1_z2 + t * u_stride;
                    const Val* __restrict__ rdz1 = t1_dz1 + t * u_stride;
                    const Val* __restrict__ rdzz = t1_dz1_z1 + t * u_stride;

                    Val u0(0.0), u0_1(0.0), u0_2(0.0);
                    Val uz1(0.0), uz1_1(0.0), uz2(0.0);
                    Val u_dz1(0.0), u_dz1_1(0.0), u_dzz(0.0);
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
                    }
                    Val ud0(0.0), ud0_1(0.0), udz1(0.0);
                    for (int u = 0; u <= ty + 1; ++u) {
                        const Val deyv(dey_ab[u]);
                        ud0 += deyv * r0[u];
                        ud0_1 += deyv * r0[u + 1];
                        udz1 += deyv * rz1[u];
                    }

                    U0[t] = u0;
                    U0_u1[t] = u0_1;
                    Uz1[t] = uz1;
                    Ud0[t] = ud0;
                    U_dz1[t] = u_dz1;

                    const Val exv(ex_ab[t]);
                    cc_yy += exv * u0_2;
                    cc_yz += exv * uz1_1;
                    cc_zz += exv * uz2;
                    xc_11 += exv * ud0_1;
                    xc_12 += exv * udz1;
                    xc_21 += exv * u_dz1_1;
                    xc_22 += exv * u_dzz;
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

                const Val cc6[6] = {
                    pref_v * dot_1d<Val>(ex_ab, U0 + 2, tx),
                    pref_v * dot_1d<Val>(ex_ab, U0_u1 + 1, tx),
                    pref_v * dot_1d<Val>(ex_ab, Uz1 + 1, tx),
                    pref_v * cc_yy,
                    pref_v * cc_yz,
                    pref_v * cc_zz,
                };
                for (int uv = 0; uv < 6; ++uv) {
                    alignas(64) double lanes[Lanes];
                    cc6[uv].store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        charge_set(c0 + static_cast<std::size_t>(lane), 18 + uv)[elem] +=
                            lanes[lane];
                    }
                }

                const Val xc9[9] = {
                    neg_pref_v * dot_1d<Val>(dex_ab, U0 + 1, tx + 1),
                    neg_pref_v * dot_1d<Val>(dex_ab, U0_u1, tx + 1),
                    neg_pref_v * dot_1d<Val>(dex_ab, Uz1, tx + 1),
                    neg_pref_v * dot_1d<Val>(ex_ab, Ud0 + 1, tx),
                    neg_pref_v * xc_11,
                    neg_pref_v * xc_12,
                    neg_pref_v * dot_1d<Val>(ex_ab, U_dz1 + 1, tx),
                    neg_pref_v * xc_21,
                    neg_pref_v * xc_22,
                };
                for (int ij = 0; ij < 9; ++ij) {
                    alignas(64) double lanes[Lanes];
                    xc9[ij].store(lanes);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        charge_set(c0 + static_cast<std::size_t>(lane),
                                   9 * X + ij)[elem] += lanes[lane];
                    }
                }
            }
        }
    };

    auto eval_pair_d2 = [&](const PrimitivePair& pair, const Simd* pre_R4, int pre_nv) {
        const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
        const double two_mu = 4.0 * pair.alpha * pair.beta * pair.sigma;
        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            compute_e_coefficients(imax, jmax, pair.sigma, pair.pa[axs], pair.pb[axs], e_ax[axs]);
            build_1d_shell_deriv_e(a.l, b.l, X, 2, alpha_X, stride_i, stride_j,
                                   e_ax[axs], de1_ax[axs], de2_ax[axs], two_mu);
        }

        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        for (int h = 0; h < nherm_ext; ++h) r_sum[h] = Simd(0.0);

        if (pre_R4 != nullptr) {
            for (int h = 0; h < nherm_ext; ++h) r_sum[h] = pre_R4[h];
            contract_d2_charge_batch.template operator()<Simd, kSimdW>(
                pre_R4, 0, pre_nv, prefactor, T1_0, T1_z1, T1_z2, T1_dz1, T1_dz1_z1);
        } else {
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    L_ext, pair, a.center, b.center, charges + c0, 8, v, r8_a_p, r8_b_p);
                for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
                contract_d2_charge_batch.template operator()<Vec8d, 8>(
                    R8, c0, 8, prefactor, T18_0, T18_z1, T18_z2, T18_dz1, T18_dz1_z1);
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals_simd<Simd>(
                    L_ext, pair, a.center, b.center, charges + c0, nvalid, v, r4_a_p, r4_b_p);
                for (int h = 0; h < nherm_ext; ++h) r_sum[h] += R[h];
                contract_d2_charge_batch.template operator()<Simd, kSimdW>(
                    R, c0, nvalid, prefactor, T1_0, T1_z1, T1_z2, T1_dz1, T1_dz1_z1);
            }
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm_ext; ++h) R_buf[h] = hsum(r_sum[h]);

        build_t1_z_table<double>(
            a.l, b.l, 0, 0, 2, stride_i, stride_j, u_stride, e_ax[2], R_buf, H, T1s_e);
        build_t1_z_table<double>(
            a.l, b.l, 1, 0, 1, stride_i, stride_j, u_stride, de1_ax[2], R_buf, H, T1s_de1);
        build_t1_z_table<double>(
            a.l, b.l, 2, 0, 0, stride_i, stride_j, u_stride, de2_ax[2], R_buf, H, T1s_de2);

        double* const h_xx_dst[6] = {
            shell_set(3 * X + 0, 3 * X + 0),
            shell_set(3 * X + 0, 3 * X + 1),
            shell_set(3 * X + 0, 3 * X + 2),
            shell_set(3 * X + 1, 3 * X + 1),
            shell_set(3 * X + 1, 3 * X + 2),
            shell_set(3 * X + 2, 3 * X + 2),
        };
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

                const double* __restrict__ ex_ab = e_ax[0] + ox;
                const double* __restrict__ de1x_ab = de1_ax[0] + ox;
                const double* __restrict__ de2x_ab = de2_ax[0] + ox;
                const double* __restrict__ ey_ab = e_ax[1] + oy;
                const double* __restrict__ de1y_ab = de1_ax[1] + oy;
                const double* __restrict__ de2y_ab = de2_ax[1] + oy;

                const double* __restrict__ ts_e = T1s_e + z_off;
                const double* __restrict__ ts_d1 = T1s_de1 + z_off;
                const double* __restrict__ ts_d2 = T1s_de2 + z_off;

                double Us_ey_ez[kMaxLTotal + 1];
                double Us_d1y_ez[kMaxLTotal + 1];
                double Us_ey_d1z[kMaxLTotal + 1];
                double h_11 = 0.0, h_12 = 0.0, h_22 = 0.0;

                for (int t = 0; t <= tx; ++t) {
                    const double* __restrict__ re = ts_e + t * u_stride;
                    const double* __restrict__ rd1 = ts_d1 + t * u_stride;
                    const double* __restrict__ rd2 = ts_d2 + t * u_stride;
                    double u_ee = 0.0, u_ed1 = 0.0, u_ed2 = 0.0;
                    for (int u = 0; u <= ty; ++u) {
                        const double eyv = ey_ab[u];
                        u_ee += eyv * re[u];
                        u_ed1 += eyv * rd1[u];
                        u_ed2 += eyv * rd2[u];
                    }
                    double u_d1e = 0.0, u_d1d1 = 0.0;
                    for (int u = 0; u <= ty + 1; ++u) {
                        const double d1yv = de1y_ab[u];
                        u_d1e += d1yv * re[u];
                        u_d1d1 += d1yv * rd1[u];
                    }
                    double u_d2e = 0.0;
                    for (int u = 0; u <= ty + 2; ++u) {
                        u_d2e += de2y_ab[u] * re[u];
                    }
                    Us_ey_ez[t] = u_ee;
                    Us_d1y_ez[t] = u_d1e;
                    Us_ey_d1z[t] = u_ed1;
                    const double exv = ex_ab[t];
                    h_11 += exv * u_d2e;
                    h_12 += exv * u_d1d1;
                    h_22 += exv * u_ed2;
                }
                {
                    const int t1 = tx + 1;
                    const double* __restrict__ re = ts_e + t1 * u_stride;
                    const double* __restrict__ rd1 = ts_d1 + t1 * u_stride;
                    double u_ee = 0.0, u_ed1 = 0.0;
                    for (int u = 0; u <= ty; ++u) {
                        u_ee += ey_ab[u] * re[u];
                        u_ed1 += ey_ab[u] * rd1[u];
                    }
                    double u_d1e = 0.0;
                    for (int u = 0; u <= ty + 1; ++u) {
                        u_d1e += de1y_ab[u] * re[u];
                    }
                    Us_ey_ez[t1] = u_ee;
                    Us_d1y_ez[t1] = u_d1e;
                    Us_ey_d1z[t1] = u_ed1;
                }
                {
                    const int t2 = tx + 2;
                    const double* __restrict__ re = ts_e + t2 * u_stride;
                    double u_ee = 0.0;
                    for (int u = 0; u <= ty; ++u) u_ee += ey_ab[u] * re[u];
                    Us_ey_ez[t2] = u_ee;
                }

                h_xx_dst[0][elem] += prefactor * dot_1d<double>(de2x_ab, Us_ey_ez, tx + 2);
                h_xx_dst[1][elem] += prefactor * dot_1d<double>(de1x_ab, Us_d1y_ez, tx + 1);
                h_xx_dst[2][elem] += prefactor * dot_1d<double>(de1x_ab, Us_ey_d1z, tx + 1);
                h_xx_dst[3][elem] += prefactor * h_11;
                h_xx_dst[4][elem] += prefactor * h_12;
                h_xx_dst[5][elem] += prefactor * h_22;
            }
        }
    };

    if (ncharges <= 4 && !has_any_gaussian_charge(charges, ncharges)) {
        const SmallChargePack4 cp = pack_small_point_charges(a.center, b.center, charges, ncharges);
        const int nv = static_cast<int>(ncharges);
        PrimitivePair stk_pairs[128];
        std::vector<PrimitivePair> heap_pairs;
        PrimitivePair* pairs = nullptr;
        const std::size_t np = collect_primitive_pairs(a, b, stk_pairs, 128, heap_pairs, pairs);
        std::size_t p = 0;
        for (; p + 2 <= np; p += 2) {
            const Vec8d* R8 = compute_r_2pairs_small4_vec8(
                L_ext, pairs[p], pairs[p + 1], cp, v, H, r8_a_p, r8_b_p);
            for (int h = 0; h < nherm_ext; ++h) {
                r4_a_p[h] = R8[h].lo();
                r4_b_p[h] = R8[h].hi();
            }
            eval_pair_d2(pairs[p], r4_a_p, nv);
            eval_pair_d2(pairs[p + 1], r4_b_p, nv);
        }
        if (p < np) {
            const Simd* R4 = compute_r_1pair_small4(L_ext, pairs[p], cp, v, H, r4_a_p, r4_b_p);
            eval_pair_d2(pairs[p], R4, nv);
        }
    } else {
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            eval_pair_d2(pair, nullptr, 0);
        });
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            apply_component_normalization(a.l, b.l, shell_set(3 * X + i, 3 * X + j));
        }
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int uv = 0; uv < 6; ++uv) {
            apply_component_normalization(a.l, b.l, charge_set(c, 18 + uv));
        }
        for (int ij = 0; ij < 9; ++ij) {
            apply_component_normalization(a.l, b.l, charge_set(c, 9 * X + ij));
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* xc = charge_set(c, 9 * X + 3 * i + j);
                const double* cc = charge_set(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set(ix, 3 + jy) : shell_set(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* h_xy = h_ab_slot(i, j);
            const double* h_xx = shell_set(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* xc = charge_set(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* h_yy = shell_set(3 * Y + i, 3 * Y + j);
            const double* h_xy_ji = h_ab_slot(j, i);
            for (std::size_t k = 0; k < set; ++k) h_yy[k] = -h_xy_ji[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* yc = charge_set(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set; ++k) h_yy[k] -= yc[k];
            }
        }
    }
}

namespace {

inline void build_opvop_1d_axis(
    int la, int lb, int X, int deriv_order,
    double alpha, double beta, double sigma, double xpa, double xpb,
    OpVop1dSet& f0,
    OpVop1dSet* df1,
    OpVop1dSet* df2) noexcept
{
    const int dA = (deriv_order > 0 && X == 0) ? deriv_order : 0;
    const int dB = (deriv_order > 0 && X == 1) ? deriv_order : 0;
    const int imax_e = la + 1 + dA;
    const int jmax_e = lb + 1 + dB;

    double E_raw[kMaxESize];
    compute_e_coefficients(imax_e, jmax_e, sigma, xpa, xpb, E_raw);
    const int s_je = imax_e + jmax_e + 1;
    const int s_ie = (jmax_e + 1) * s_je;
    auto E_at = [&](int i, int j, int t) noexcept -> double {
        return (t <= i + j) ? E_raw[i * s_ie + j * s_je + t] : 0.0;
    };

    const double two_a = 2.0 * alpha;
    const double two_b = 2.0 * beta;
    double f10_ext[7][7][15];
    for (int ia = 0; ia <= la + dA; ++ia) {
        for (int ib = 0; ib <= jmax_e; ++ib) {
            const int tmax = ia + ib + 1;
            for (int t = 0; t <= tmax; ++t) {
                double v = two_a * E_at(ia + 1, ib, t);
                if (ia > 0) v -= static_cast<double>(ia) * E_at(ia - 1, ib, t);
                f10_ext[ia][ib][t] = v;
            }
        }
    }

    for (int ia = 0; ia <= la + dA; ++ia) {
        for (int ib = 0; ib <= lb + dB; ++ib) {
            const int base = ia * OpVop1dSet::kStrideI + ib * OpVop1dSet::kStrideT;
            const int lsum = ia + ib;
            for (int t = 0; t <= lsum; ++t) {
                f0.tbl[0][static_cast<std::size_t>(base + t)] = E_at(ia, ib, t);
            }
            for (int t = 0; t <= lsum + 1; ++t) {
                f0.tbl[1][static_cast<std::size_t>(base + t)] = f10_ext[ia][ib][t];
            }
            for (int t = 0; t <= lsum + 1; ++t) {
                double v = two_b * E_at(ia, ib + 1, t);
                if (ib > 0) v -= static_cast<double>(ib) * E_at(ia, ib - 1, t);
                f0.tbl[2][static_cast<std::size_t>(base + t)] = v;
            }
            for (int t = 0; t <= lsum + 2; ++t) {
                double v = two_b * f10_ext[ia][ib + 1][t];
                if (ib > 0 && t <= lsum) {
                    v -= static_cast<double>(ib) * f10_ext[ia][ib - 1][t];
                }
                f0.tbl[3][static_cast<std::size_t>(base + t)] = v;
            }
        }
    }

    const double mu = 2.0 * alpha * beta * sigma;
    const double two_mu = 2.0 * mu;
    const double h_a = two_a * sigma;
    const double h_b = two_b * sigma;
    const double g_a = two_a * xpa;
    const double g_b = two_b * xpb;
    const double g_X = (X == 0) ? g_a : g_b;
    const double g2 = g_X * g_X;
    const double h_X = (X == 0) ? h_a : h_b;
    const double h_Y = (X == 0) ? h_b : h_a;
    f0.tbl[3][0] = two_mu - g2;
    f0.tbl[3][1] = g_a * (h_b - h_a);
    f0.tbl[3][2] = h_a * h_b;

    if (deriv_order <= 0 || df1 == nullptr) return;

    static constexpr int kDegAdd[4] = {0, 1, 1, 2};
    const double alpha_X = (X == 0) ? alpha : beta;
    const double two_aX = 2.0 * alpha_X;
    const double four_aX2 = two_aX * two_aX;
    const int step = (X == 0) ? OpVop1dSet::kStrideI : OpVop1dSet::kStrideT;

    for (int k = 0; k < 4; ++k) {
        const int dk = kDegAdd[k];
        const double* src = f0.tbl[static_cast<std::size_t>(k)].data();
        double* dst1 = df1->tbl[static_cast<std::size_t>(k)].data();
        double* dst2 = (deriv_order >= 2 && df2 != nullptr)
                           ? df2->tbl[static_cast<std::size_t>(k)].data()
                           : nullptr;
        for (int ia = 0; ia <= la; ++ia) {
            for (int ib = 0; ib <= lb; ++ib) {
                const int base = ia * OpVop1dSet::kStrideI + ib * OpVop1dSet::kStrideT;
                const int deg0 = ia + ib + dk;
                const int pwr = (X == 0) ? ia : ib;
                const double* sp1 = src + base + step;
                const double* sm1 = (pwr > 0) ? (src + base - step) : nullptr;
                for (int t = 0; t <= deg0 + 1; ++t) {
                    double v1 = two_aX * sp1[t];
                    if (pwr > 0 && t <= deg0 - 1) v1 -= static_cast<double>(pwr) * sm1[t];
                    dst1[base + t] = v1;
                }
                if (dst2 != nullptr) {
                    const double* sp2 = src + base + 2 * step;
                    const double* s0 = src + base;
                    const double* sm2 = (pwr >= 2) ? (src + base - 2 * step) : nullptr;
                    const double mid_c = two_aX * static_cast<double>(2 * pwr + 1);
                    const double low_c = static_cast<double>(pwr * (pwr - 1));
                    for (int t = 0; t <= deg0 + 2; ++t) {
                        double v2 = four_aX2 * sp2[t];
                        if (t <= deg0) v2 -= mid_c * s0[t];
                        if (pwr >= 2 && t <= deg0 - 2) v2 += low_c * sm2[t];
                        dst2[base + t] = v2;
                    }
                }
            }
        }
    }

    const std::size_t kX = (X == 0) ? 1u : 2u;
    const std::size_t kY = (X == 0) ? 2u : 1u;
    const double hX2 = h_X * h_X;
    df1->tbl[0][0] = g_X;
    df1->tbl[0][1] = h_X;
    df1->tbl[kX][0] = g2 - two_mu;
    df1->tbl[kX][1] = 2.0 * h_X * g_X;
    df1->tbl[kX][2] = hX2;
    df1->tbl[kY][0] = two_mu - g2;
    df1->tbl[kY][1] = g_X * (h_Y - h_X);
    df1->tbl[kY][2] = h_X * h_Y;
    df1->tbl[3][0] = g_X * (6.0 * mu - g2);
    df1->tbl[3][1] = (two_mu - g2) * (2.0 * h_X - h_Y);
    df1->tbl[3][2] = h_X * g_X * (2.0 * h_Y - h_X);
    df1->tbl[3][3] = hX2 * h_Y;

    if (deriv_order >= 2 && df2 != nullptr) {
        const double hX3 = hX2 * h_X;
        df2->tbl[0][0] = g2 - two_mu;
        df2->tbl[0][1] = 2.0 * h_X * g_X;
        df2->tbl[0][2] = hX2;
        df2->tbl[kX][0] = g_X * (g2 - 6.0 * mu);
        df2->tbl[kX][1] = 3.0 * h_X * (g2 - two_mu);
        df2->tbl[kX][2] = 3.0 * hX2 * g_X;
        df2->tbl[kX][3] = hX3;
        df2->tbl[kY][0] = df1->tbl[3][0];
        df2->tbl[kY][1] = df1->tbl[3][1];
        df2->tbl[kY][2] = df1->tbl[3][2];
        df2->tbl[kY][3] = df1->tbl[3][3];
        df2->tbl[3][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
        df2->tbl[3][1] = g_X * (6.0 * mu - g2) * (3.0 * h_X - h_Y);
        df2->tbl[3][2] = 3.0 * h_X * (h_X - h_Y) * (two_mu - g2);
        df2->tbl[3][3] = hX2 * g_X * (3.0 * h_Y - h_X);
        df2->tbl[3][4] = hX3 * h_Y;
    }
}

template <class Value>
inline void build_opvop_t1z_4(
    int la, int lb,
    int dz_ord,
    int r_vshift,
    int xy_extra,
    int u_stride,
    const OpVop1dSet& fz,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* const t1_4[4]) noexcept
{
    static constexpr int kDegAdd[4] = {0, 1, 1, 2};
    for (int kz = 0; kz < 4; ++kz) {
        const int dk = kDegAdd[kz];
        build_t1_z_table<Value>(
            la, lb,
            dz_ord + dk,
            r_vshift,
            xy_extra + (2 - dk),
            OpVop1dSet::kStrideI,
            OpVop1dSet::kStrideT,
            u_stride,
            fz.tbl[static_cast<std::size_t>(kz)].data(),
            R, H,
            t1_4[kz]);
    }
}

template <class Value, class StoreFn>
inline void contract_opvop_4comp(
    int la, int lb, int na, int nb,
    int dx_ord, int dy_ord,
    int t_shift, int u_shift,
    int u_stride,
    Value scale_v,
    const OpVop1dSet& fx,
    const OpVop1dSet& fy,
    Value* const t1_4[4],
    StoreFn&& store_fn) noexcept
{
    const auto& comps_a = md_eri::cartesian_components(la);
    const auto& comps_b = md_eri::cartesian_components(lb);
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;

    const double* const fx00 = fx.tbl[0].data();
    const double* const fx10 = fx.tbl[1].data();
    const double* const fx01 = fx.tbl[2].data();
    const double* const fx11 = fx.tbl[3].data();

    const double* const fy00 = fy.tbl[0].data();
    const double* const fy10 = fy.tbl[1].data();
    const double* const fy01 = fy.tbl[2].data();
    const double* const fy11 = fy.tbl[3].data();

    for (int ia = 0; ia < na; ++ia) {
        const auto& ca = comps_a[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const auto& cb = comps_b[static_cast<std::size_t>(ib)];
            const int ox = ca.lx * OpVop1dSet::kStrideI + cb.lx * OpVop1dSet::kStrideT;
            const int oy = ca.ly * OpVop1dSet::kStrideI + cb.ly * OpVop1dSet::kStrideT;
            const int tx0 = ca.lx + cb.lx + dx_ord;
            const int ty0 = ca.ly + cb.ly + dy_ord;
            const std::size_t elem = static_cast<std::size_t>(ia) * nb + ib;
            const std::size_t z_off =
                static_cast<std::size_t>(ca.lz * jz_stride + cb.lz) * tu_stride +
                static_cast<std::size_t>(t_shift * u_stride + u_shift);

            const double* __restrict__ x00 = fx00 + ox;
            const double* __restrict__ x10 = fx10 + ox;
            const double* __restrict__ x01 = fx01 + ox;
            const double* __restrict__ x11 = fx11 + ox;

            const double* __restrict__ y00 = fy00 + oy;
            const double* __restrict__ y10 = fy10 + oy;
            const double* __restrict__ y01 = fy01 + oy;
            const double* __restrict__ y11 = fy11 + oy;

            const Value* __restrict__ z00_base = t1_4[0] + z_off;
            const Value* __restrict__ z10_base = t1_4[1] + z_off;
            const Value* __restrict__ z01_base = t1_4[2] + z_off;
            const Value* __restrict__ z11_base = t1_4[3] + z_off;

            Value o0(0.0), o1(0.0), o2(0.0), o3(0.0);

            for (int t = 0; t <= tx0 + 2; ++t) {
                const Value* __restrict__ r00 = z00_base + t * u_stride;
                const Value u_00_00 = dot_1d<Value>(y00, r00, ty0);
                o0 += Value(x11[t]) * u_00_00;

                if (t <= tx0 + 1) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value u_01_00 = dot_1d<Value>(y01, r00, ty0 + 1);
                    const Value u_10_00 = dot_1d<Value>(y10, r00, ty0 + 1);
                    const Value u_00_10 = dot_1d<Value>(y00, r10, ty0);
                    const Value u_00_01 = dot_1d<Value>(y00, r01, ty0);
                    const Value vx10(x10[t]);
                    const Value vx01(x01[t]);
                    o2 += vx01 * u_00_10 - vx10 * u_00_01;
                    o3 += vx10 * u_01_00 - vx01 * u_10_00;
                }

                if (t <= tx0) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value* __restrict__ r11 = z11_base + t * u_stride;
                    const Value u_11_00 = dot_1d<Value>(y11, r00, ty0 + 2);
                    const Value u_00_11 = dot_1d<Value>(y00, r11, ty0);
                    const Value u_10_01 = dot_1d<Value>(y10, r01, ty0 + 1);
                    const Value u_01_10 = dot_1d<Value>(y01, r10, ty0 + 1);
                    const Value vx00(x00[t]);
                    o0 += vx00 * (u_11_00 + u_00_11);
                    o1 += vx00 * (u_10_01 - u_01_10);
                }
            }

            store_fn(elem, scale_v * o0, scale_v * o1, scale_v * o2, scale_v * o3);
        }
    }
}

inline void normalize_opvop_block4(int la, int lb, std::size_t set, double* block4)
{
    if (la < 2 && lb < 2) return;
    for (int m = 0; m < 4; ++m) {
        apply_component_normalization(la, lb, block4 + static_cast<std::size_t>(m) * set);
    }
}

}  // namespace

void compute_opvop_1pass(
    int deriv_order,
    const Shell& a,
    const Shell& b,
    const PointCharge* charges,
    std::size_t ncharges,
    const Attenuation& v,
    double* out)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);
    if (deriv_order < 0 || deriv_order > 2 ||
        a.l + 1 + deriv_order > kMaxAngularMomentum ||
        b.l + 1 + deriv_order > kMaxAngularMomentum) {
        throw std::length_error("md_1e: opVop derivative exceeds supported angular momentum");
    }

    const int na = ncart(a.l);
    const int nb = ncart(b.l);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t set4 = 4u * set;
    const std::size_t nderiv =
        (deriv_order == 0) ? 1u
      : (deriv_order == 1) ? (6u + 3u * ncharges)
                           : (21u + 24u * ncharges);
    std::fill_n(out, nderiv * set4, 0.0);
    if (ncharges == 0) return;

    if (deriv_order == 0 && a.l == 0 && b.l == 0) {
        const double ab0 = a.center[0] - b.center[0];
        const double ab1 = a.center[1] - b.center[1];
        const double ab2 = a.center[2] - b.center[2];
        alignas(64) Vec8d r8_a[10], r8_b[10];
        alignas(32) Simd r4_a[10], r4_b[10];

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            Simd r_sum[10];
            for (int h = 0; h < 10; ++h) r_sum[h] = Simd(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals_simd<Vec8d>(
                    2, pair, a.center, b.center, charges + c0, 8, v, r8_a, r8_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R4 = compute_r_integrals_simd<Simd>(
                    2, pair, a.center, b.center, charges + c0, nvalid, v, r4_a, r4_b);
                for (int h = 0; h < 10; ++h) r_sum[h] += R4[h];
            }
            double rs[10];
            for (int h = 0; h < 10; ++h) rs[h] = hsum(r_sum[h]);

            const double pref = (2.0 * kPi / pair.zeta) * pair.scale;
            const double two_a = 2.0 * pair.alpha;
            const double two_b = 2.0 * pair.beta;
            const double ha = two_a * pair.sigma;
            const double hb = two_b * pair.sigma;
            const double ga0 = two_a * pair.pa[0], ga1 = two_a * pair.pa[1], ga2 = two_a * pair.pa[2];
            const double gb0 = two_b * pair.pb[0], gb1 = two_b * pair.pb[1], gb2 = two_b * pair.pb[2];
            const double c_rot = -two_a * hb;

            const double o0 = (ga0 * gb0 + ga1 * gb1 + ga2 * gb2 + 3.0 * (two_a * hb)) * rs[0] +
                              (ga0 * hb + ha * gb0) * rs[1] +
                              (ga1 * hb + ha * gb1) * rs[2] +
                              (ga2 * hb + ha * gb2) * rs[3] +
                              (ha * hb) * (rs[4] + rs[7] + rs[9]);
            out[0] += pref * o0;
            out[1] += pref * (c_rot * (ab1 * rs[3] - ab2 * rs[2]));
            out[2] += pref * (c_rot * (ab2 * rs[1] - ab0 * rs[3]));
            out[3] += pref * (c_rot * (ab0 * rs[2] - ab1 * rs[1]));
        });
        return;
    }

    const HermiteTables& H = hermite_tables();
    NuclearScratch& scr = nuclear_scratch();
    int X = (a.l < b.l) ? 0 : (a.l > b.l ? 1 : 0);
    if (deriv_order > 0 && a.l == b.l && a.center != b.center) {
        if (a.l == 0) {
            X = (shell_max_exponent(a) >= shell_max_exponent(b)) ? 0 : 1;
        } else {
            X = (shell_max_exponent(a) <= shell_max_exponent(b)) ? 0 : 1;
        }
    }
    const int Y = 1 - X;
    const int L_ext = a.l + b.l + 2 + deriv_order;
    const int u_stride = L_ext + 1;
    const int nherm = num_hermite(L_ext);
    const std::size_t t1_op_sz =
        static_cast<std::size_t>(a.l + 1) * (b.l + 1) *
        static_cast<std::size_t>(u_stride * u_stride);

    double* const T1s_4[4] = {
        scr.t1_scalar[0].data(),
        scr.t1_scalar[0].data() + t1_op_sz,
        scr.t1_scalar[0].data() + 2 * t1_op_sz,
        scr.t1_scalar[0].data() + 3 * t1_op_sz,
    };
    Simd* const T1v_4[4] = {
        scr.t1_simd[0].data(),
        scr.t1_simd[0].data() + t1_op_sz,
        scr.t1_simd[0].data() + 2 * t1_op_sz,
        scr.t1_simd[0].data() + 3 * t1_op_sz,
    };
    Vec8d* const T1v8_4[4] = {
        scr.t1_simd8[0].data(),
        scr.t1_simd8[0].data() + t1_op_sz,
        scr.t1_simd8[0].data() + 2 * t1_op_sz,
        scr.t1_simd8[0].data() + 3 * t1_op_sz,
    };

    if (deriv_order == 0) {
        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            for (std::size_t ax = 0; ax < 3; ++ax) {
                build_opvop_1d_axis(
                    a.l, b.l, 0, 0, pair.alpha, pair.beta, pair.sigma,
                    pair.pa[ax], pair.pb[ax], scr.op_f0[ax], nullptr, nullptr);
            }
            Simd* r_sum = scr.r_sum.data();
            for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);
            std::size_t c0 = 0;
            for (; c0 + 8 <= ncharges; c0 += 8) {
                const Vec8d* R8 = compute_r_integrals8(
                    L_ext, pair, a.center, b.center, charges + c0, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals(
                    L_ext, pair, a.center, b.center, charges + c0, nvalid, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];
            }
            double R_buf[kMaxHermite];
            for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

            build_opvop_t1z_4<double>(
                a.l, b.l, 0, 0, 0, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_f0[1], T1s_4,
                [&](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                    out[0 * set + elem] += v0;
                    out[1 * set + elem] += v1;
                    out[2 * set + elem] += v2;
                    out[3 * set + elem] += v3;
                });
        });
        normalize_opvop_block4(a.l, b.l, set, out);
        return;
    }

    if (deriv_order == 1) {
        double* const dX_base = out + static_cast<std::size_t>(3 * X) * set4;
        double* const dY_base = out + static_cast<std::size_t>(3 * Y) * set4;

        for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
            for (std::size_t ax = 0; ax < 3; ++ax) {
                build_opvop_1d_axis(
                    a.l, b.l, X, 1, pair.alpha, pair.beta, pair.sigma,
                    pair.pa[ax], pair.pb[ax], scr.op_f0[ax], &scr.op_df1[ax], nullptr);
            }
            const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
            const Simd neg_pref_v(-prefactor);
            Simd* r_sum = scr.r_sum.data();
            for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);

            std::size_t c0 = 0;
            if (ncharges >= 8) {
                const Vec8d neg_pref_v8(-prefactor);
                for (; c0 + 8 <= ncharges; c0 += 8) {
                    const Vec8d* R8 = compute_r_integrals8(
                        L_ext, pair, a.center, b.center, charges + c0, v, scr);
                    for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();

                    auto store_c8 = [&](int ax_c) {
                        return [&, ax_c](std::size_t elem, Vec8d v0, Vec8d v1, Vec8d v2, Vec8d v3) noexcept {
                            alignas(64) double l0[8], l1[8], l2[8], l3[8];
                            v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                            for (int lane = 0; lane < 8; ++lane) {
                                double* dst = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane)) +
                                                     static_cast<std::size_t>(ax_c)) * set4;
                                dst[0 * set + elem] += l0[lane];
                                dst[1 * set + elem] += l1[lane];
                                dst[2 * set + elem] += l2[lane];
                                dst[3 * set + elem] += l3[lane];
                            }
                        };
                    };

                    build_opvop_t1z_4<Vec8d>(
                        a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R8, H, T1v8_4);
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(0));
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(1));

                    build_opvop_t1z_4<Vec8d>(
                        a.l, b.l, 0, 1, 0, u_stride, scr.op_f0[2], R8, H, T1v8_4);
                    contract_opvop_4comp<Vec8d>(
                        a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v8,
                        scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c8(2));
                }
            }
            for (; c0 < ncharges; c0 += kSimdW) {
                const int nvalid =
                    static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
                const Simd* R = compute_r_integrals(
                    L_ext, pair, a.center, b.center, charges + c0, nvalid, v, scr);
                for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];

                auto store_c = [&](int ax_c) {
                    return [&, ax_c](std::size_t elem, Simd v0, Simd v1, Simd v2, Simd v3) noexcept {
                        alignas(32) double l0[kSimdW], l1[kSimdW], l2[kSimdW], l3[kSimdW];
                        v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                        for (int lane = 0; lane < nvalid; ++lane) {
                            double* dst = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane)) +
                                                 static_cast<std::size_t>(ax_c)) * set4;
                            dst[0 * set + elem] += l0[lane];
                            dst[1 * set + elem] += l1[lane];
                            dst[2 * set + elem] += l2[lane];
                            dst[3 * set + elem] += l3[lane];
                        }
                    };
                };

                // C_x and C_y share T1v_4 with r_vshift = 0, xy_extra = 1
                build_opvop_t1z_4<Simd>(
                    a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R, H, T1v_4);
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(0));
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(1));

                // C_z uses r_vshift = 1, xy_extra = 0
                build_opvop_t1z_4<Simd>(
                    a.l, b.l, 0, 1, 0, u_stride, scr.op_f0[2], R, H, T1v_4);
                contract_opvop_4comp<Simd>(
                    a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v,
                    scr.op_f0[0], scr.op_f0[1], T1v_4, store_c(2));
            }

            double R_buf[kMaxHermite];
            for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

            auto store_x = [&](int ax_x) {
                double* dst = dX_base + static_cast<std::size_t>(ax_x) * set4;
                return [dst, set](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                    dst[0 * set + elem] += v0;
                    dst[1 * set + elem] += v1;
                    dst[2 * set + elem] += v2;
                    dst[3 * set + elem] += v3;
                };
            };

            // X_x and X_y share T1s_4 built from op_f0[2] (xy_extra = 1)
            build_opvop_t1z_4<double>(
                a.l, b.l, 0, 0, 1, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, prefactor,
                scr.op_df1[0], scr.op_f0[1], T1s_4, store_x(0));
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_df1[1], T1s_4, store_x(1));

            // X_z uses op_df1[2] (dz_ord = 1, xy_extra = 0)
            build_opvop_t1z_4<double>(
                a.l, b.l, 1, 0, 0, u_stride, scr.op_df1[2], R_buf, H, T1s_4);
            contract_opvop_4comp<double>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                scr.op_f0[0], scr.op_f0[1], T1s_4, store_x(2));
        });

        for (int ax = 0; ax < 3; ++ax) {
            normalize_opvop_block4(a.l, b.l, set, dX_base + static_cast<std::size_t>(ax) * set4);
        }
        for (std::size_t c = 0; c < ncharges; ++c) {
            for (int ax = 0; ax < 3; ++ax) {
                normalize_opvop_block4(
                    a.l, b.l, set, out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set4);
            }
        }
        for (int ax = 0; ax < 3; ++ax) {
            const double* sx_ptr = dX_base + static_cast<std::size_t>(ax) * set4;
            double* dy_ptr = dY_base + static_cast<std::size_t>(ax) * set4;
            for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] = -sx_ptr[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* sc_ptr = out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set4;
                for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] -= sc_ptr[k];
            }
        }
        return;
    }

    // deriv_order == 2
    auto shell_set4 = [&](int p, int q) -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set4;
    };
    auto charge_set4 = [&](std::size_t c, int k) -> double* {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set4;
    };

    PointCharge coin_charges_stk[64];
    std::vector<PointCharge> coin_charges_heap;
    const PointCharge* eff_charges = charges;
    std::size_t coin_idx_stk[8];
    std::size_t n_coin = 0;
    if (a.l == 0 && b.l == 0 && a.center == b.center && v.erf == 0.0) {
        for (std::size_t c = 0; c < ncharges; ++c) {
            const bool is_bare = !(charges[c].zeta > 0.0 && std::isfinite(charges[c].zeta));
            if (is_bare && charges[c].center == a.center && charges[c].charge != 0.0) {
                if (n_coin < 8) coin_idx_stk[n_coin] = c;
                ++n_coin;
            }
        }
        if (n_coin > 0 && n_coin <= 8) {
            PointCharge* dst = coin_charges_stk;
            if (ncharges > 64) {
                coin_charges_heap.resize(ncharges);
                dst = coin_charges_heap.data();
            }
            std::copy_n(charges, ncharges, dst);
            for (std::size_t k = 0; k < n_coin; ++k) {
                dst[coin_idx_stk[k]].charge = 0.0;
            }
            eff_charges = dst;
        } else {
            n_coin = 0;
        }
    }

    bool coin_same_shell = false;
    if (n_coin > 0 && a.primitives.size() == b.primitives.size()) {
        coin_same_shell = true;
        for (std::size_t p = 0; p < a.primitives.size(); ++p) {
            if (a.primitives[p].exponent != b.primitives[p].exponent ||
                a.primitives[p].coefficient != b.primitives[p].coefficient) {
                coin_same_shell = false;
                break;
            }
        }
    }

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const double prefactor = (2.0 * kPi / pair.zeta) * pair.scale;
        if (n_coin > 0) {
            const double alpha_X = (X == 0) ? pair.alpha : pair.beta;
            const double alpha_Y = (X == 0) ? pair.beta : pair.alpha;
            const double mu = (pair.alpha * pair.beta) / pair.zeta;
            const double c_xc_diag =
                coin_same_shell ? 0.0 : (4.0 / 3.0) * prefactor * mu * (alpha_Y - alpha_X);
            const double c_xx_diag =
                (8.0 / 3.0) * prefactor * mu * alpha_X * (alpha_X + 5.0 * alpha_Y) / pair.zeta;
            const double c_tau =
                ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * prefactor * pair.alpha * pair.beta;
            double z_tot = 0.0;
            for (std::size_t k = 0; k < n_coin; ++k) {
                const std::size_t c = coin_idx_stk[k];
                const double z_eff = v.full * charges[c].charge;
                z_tot += z_eff;
                const double xc_d = z_eff * c_xc_diag;
                const double tau = z_eff * c_tau;
                // CC (18 + 0..5) is identically zero by Poisson's equation at r = 0.
                charge_set4(c, 9 * X + 0)[0] += xc_d;
                charge_set4(c, 9 * X + 4)[0] += xc_d;
                charge_set4(c, 9 * X + 8)[0] += xc_d;
                charge_set4(c, 9 * X + 1)[3] += tau;
                charge_set4(c, 9 * X + 3)[3] -= tau;
                charge_set4(c, 9 * X + 5)[1] += tau;
                charge_set4(c, 9 * X + 7)[1] -= tau;
                charge_set4(c, 9 * X + 6)[2] += tau;
                charge_set4(c, 9 * X + 2)[2] -= tau;
            }
            const double xx_d = z_tot * c_xx_diag;
            shell_set4(3 * X + 0, 3 * X + 0)[0] += xx_d;
            shell_set4(3 * X + 1, 3 * X + 1)[0] += xx_d;
            shell_set4(3 * X + 2, 3 * X + 2)[0] += xx_d;
            if (n_coin == ncharges) return;
        }

        for (std::size_t ax = 0; ax < 3; ++ax) {
            build_opvop_1d_axis(
                a.l, b.l, X, 2, pair.alpha, pair.beta, pair.sigma,
                pair.pa[ax], pair.pb[ax], scr.op_f0[ax], &scr.op_df1[ax], &scr.op_df2[ax]);
        }
        const Simd pref_v(prefactor);
        const Simd neg_pref_v(-prefactor);
        Simd* r_sum = scr.r_sum.data();
        for (int h = 0; h < nherm; ++h) r_sum[h] = Simd(0.0);

        std::size_t c0 = 0;
        for (; c0 + 8 <= ncharges; c0 += 8) {
            const Vec8d* R8 = compute_r_integrals8(
                L_ext, pair, a.center, b.center, eff_charges + c0, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R8[h].lo() + R8[h].hi();

            const Vec8d pref_v8(prefactor);
            const Vec8d neg_pref_v8(-prefactor);
            auto store_c2_8 = [&](int k_slot) {
                return [&, k_slot](std::size_t elem, Vec8d v0, Vec8d v1, Vec8d v2, Vec8d v3) noexcept {
                    alignas(64) double l0[8], l1[8], l2[8], l3[8];
                    v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                    for (int lane = 0; lane < 8; ++lane) {
                        double* dst = charge_set4(c0 + static_cast<std::size_t>(lane), k_slot);
                        dst[0 * set + elem] += l0[lane];
                        dst[1 * set + elem] += l1[lane];
                        dst[2 * set + elem] += l2[lane];
                        dst[3 * set + elem] += l3[lane];
                    }
                };
            };

            build_opvop_t1z_4<Vec8d>(
                a.l, b.l, 0, 0, 2, u_stride, scr.op_f0[2], R8, H, T1v8_4);
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 2, 0, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 0));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 1, 1, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 1));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 0, 2, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 3));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 1, 0, 1, 0, u_stride, neg_pref_v8,
                scr.op_df1[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 0));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 1, 0, 0, 1, u_stride, neg_pref_v8,
                scr.op_df1[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 1));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 1, 1, 0, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_df1[1], T1v8_4, store_c2_8(9 * X + 3));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 1, 0, 1, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_df1[1], T1v8_4, store_c2_8(9 * X + 4));

            build_opvop_t1z_4<Vec8d>(
                a.l, b.l, 0, 1, 1, u_stride, scr.op_f0[2], R8, H, T1v8_4);
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 2));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 4));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, neg_pref_v8,
                scr.op_df1[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 2));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_df1[1], T1v8_4, store_c2_8(9 * X + 5));

            build_opvop_t1z_4<Vec8d>(
                a.l, b.l, 0, 2, 0, u_stride, scr.op_f0[2], R8, H, T1v8_4);
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(18 + 5));

            build_opvop_t1z_4<Vec8d>(
                a.l, b.l, 1, 0, 1, u_stride, scr.op_df1[2], R8, H, T1v8_4);
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 6));
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 7));

            build_opvop_t1z_4<Vec8d>(
                a.l, b.l, 1, 1, 0, u_stride, scr.op_df1[2], R8, H, T1v8_4);
            contract_opvop_4comp<Vec8d>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v8,
                scr.op_f0[0], scr.op_f0[1], T1v8_4, store_c2_8(9 * X + 8));
        }

        for (; c0 < ncharges; c0 += kSimdW) {
            const int nvalid =
                static_cast<int>(std::min<std::size_t>(kSimdW, ncharges - c0));
            const Simd* R = compute_r_integrals(
                L_ext, pair, a.center, b.center, eff_charges + c0, nvalid, v, scr);
            for (int h = 0; h < nherm; ++h) r_sum[h] += R[h];

            auto store_c2 = [&](int k_slot) {
                return [&, k_slot](std::size_t elem, Simd v0, Simd v1, Simd v2, Simd v3) noexcept {
                    alignas(32) double l0[kSimdW], l1[kSimdW], l2[kSimdW], l3[kSimdW];
                    v0.store(l0); v1.store(l1); v2.store(l2); v3.store(l3);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        double* dst = charge_set4(c0 + static_cast<std::size_t>(lane), k_slot);
                        dst[0 * set + elem] += l0[lane];
                        dst[1 * set + elem] += l1[lane];
                        dst[2 * set + elem] += l2[lane];
                        dst[3 * set + elem] += l3[lane];
                    }
                };
            };

            // Group 1: (op_f0[2], r_vshift = 0, xy_extra = 2) -> CC_xx(18), CC_xy(19), CC_yy(21),
            //          XC_00, XC_01, XC_10, XC_11
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 0, 2, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 2, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 0));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 1, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 1));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 2, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 3));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 1, 0, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 0));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 0, 1, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 1));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 1, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 3));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 0, 1, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 4));

            // Group 2: (op_f0[2], r_vshift = 1, xy_extra = 1) -> CC_xz(20), CC_yz(22), XC_02, XC_12
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 1, 1, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 2));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 4));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, neg_pref_v,
                scr.op_df1[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 2));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_df1[1], T1v_4, store_c2(9 * X + 5));

            // Group 3: (op_f0[2], r_vshift = 2, xy_extra = 0) -> CC_zz(23)
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 0, 2, 0, u_stride, scr.op_f0[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(18 + 5));

            // Group 4: (op_df1[2], r_vshift = 0, xy_extra = 1) -> XC_20, XC_21
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 1, 0, 1, u_stride, scr.op_df1[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 6));
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 7));

            // Group 5: (op_df1[2], r_vshift = 1, xy_extra = 0) -> XC_22
            build_opvop_t1z_4<Simd>(
                a.l, b.l, 1, 1, 0, u_stride, scr.op_df1[2], R, H, T1v_4);
            contract_opvop_4comp<Simd>(
                a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v,
                scr.op_f0[0], scr.op_f0[1], T1v_4, store_c2(9 * X + 8));
        }

        double R_buf[kMaxHermite];
        for (int h = 0; h < nherm; ++h) R_buf[h] = hsum(r_sum[h]);

        auto store_xx = [&](int i, int j) {
            double* dst = shell_set4(3 * X + i, 3 * X + j);
            return [dst, set](std::size_t elem, double v0, double v1, double v2, double v3) noexcept {
                dst[0 * set + elem] += v0;
                dst[1 * set + elem] += v1;
                dst[2 * set + elem] += v2;
                dst[3 * set + elem] += v3;
            };
        };

        // Scalar Group 1: op_f0[2] (xy_extra = 2) -> XX_00, XX_01, XX_11
        build_opvop_t1z_4<double>(
            a.l, b.l, 0, 0, 2, u_stride, scr.op_f0[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 2, 0, 0, 0, u_stride, prefactor,
            scr.op_df2[0], scr.op_f0[1], T1s_4, store_xx(0, 0));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 1, 1, 0, 0, u_stride, prefactor,
            scr.op_df1[0], scr.op_df1[1], T1s_4, store_xx(0, 1));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 2, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_df2[1], T1s_4, store_xx(1, 1));

        // Scalar Group 2: op_df1[2] (dz = 1, xy_extra = 1) -> XX_02, XX_12
        build_opvop_t1z_4<double>(
            a.l, b.l, 1, 0, 1, u_stride, scr.op_df1[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 1, 0, 0, 0, u_stride, prefactor,
            scr.op_df1[0], scr.op_f0[1], T1s_4, store_xx(0, 2));
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 1, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_df1[1], T1s_4, store_xx(1, 2));

        // Scalar Group 3: op_df2[2] (dz = 2, xy_extra = 0) -> XX_22
        build_opvop_t1z_4<double>(
            a.l, b.l, 2, 0, 0, u_stride, scr.op_df2[2], R_buf, H, T1s_4);
        contract_opvop_4comp<double>(
            a.l, b.l, na, nb, 0, 0, 0, 0, u_stride, prefactor,
            scr.op_f0[0], scr.op_f0[1], T1s_4, store_xx(2, 2));
    });

    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            normalize_opvop_block4(a.l, b.l, set, shell_set4(3 * X + i, 3 * X + j));
        }
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int uv = 0; uv < 6; ++uv) {
            normalize_opvop_block4(a.l, b.l, set, charge_set4(c, 18 + uv));
        }
        for (int ij = 0; ij < 9; ++ij) {
            normalize_opvop_block4(a.l, b.l, set, charge_set4(c, 9 * X + ij));
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* xc = charge_set4(c, 9 * X + 3 * i + j);
                const double* cc = charge_set4(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* yc = charge_set4(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot4 = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set4(ix, 3 + jy) : shell_set4(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* h_xy = h_ab_slot4(i, j);
            const double* h_xx = shell_set4(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set4; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* xc = charge_set4(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* h_yy = shell_set4(3 * Y + i, 3 * Y + j);
            const double* h_xx = shell_set4(3 * X + i, 3 * X + j);
            std::copy_n(h_xx, set4, h_yy);
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* xc_ij = charge_set4(c, 9 * X + 3 * i + j);
                const double* xc_ji = charge_set4(c, 9 * X + 3 * j + i);
                const double* cc_ij = charge_set4(c, 18 + tri_index(3, i, j));
                for (std::size_t k = 0; k < set4; ++k) {
                    h_yy[k] += (xc_ij[k] + xc_ji[k]) + cc_ij[k];
                }
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
