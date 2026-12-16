// SPDX-License-Identifier: Apache-2.0
//
// 1-pass analytical outer-charge-batched 3-stage Hermite sum-factorization
// kernel for relativistic `opVop` (`p.Vp` and `p x Vp`, `d0`, `d1`, `d2`),
// including exact distributional Poisson cusp handling for d2 coincident
// (s|s) + bare point charge.

#include "md_1e.hpp"
#include "md_1e_coulomb_internal.hpp"

#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "simd512.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

namespace libaoint::engine::md_1e {

namespace {

using detail::ChargeBatchPack;
using detail::HermiteTables;
using detail::PrimitivePair;
using detail::apply_component_normalization;
using detail::build_t1_z_table;
using detail::compute_e_coefficients;
using detail::eval_coulomb_1e_batch_r;
using detail::for_each_primitive_pair;
using detail::hermite_dot_1d;
using detail::hermite_tables;
using detail::kMaxAngularMomentum;
using detail::kMaxESize;
using detail::kMaxHermite;
using detail::kMaxLTotal;
using detail::num_hermite;
using detail::reduce_r_sum4_to_scalar;
using detail::shell_max_exponent;
using detail::unpack_simd_sets_to_charges;
using detail::validate_charges;
using detail::validate_shell;

struct OpVop1dSet {
    static constexpr int kStrideT = kMaxLTotal + 1;                          // 13
    static constexpr int kStrideI = (kMaxAngularMomentum + 1) * kStrideT;    // 91
    static constexpr int kTableSz = (kMaxAngularMomentum + 1) * kStrideI;    // 637
    std::array<std::array<double, kTableSz>, 4> tbl{};
};

struct OpVopScratch {
    std::array<Vec4d, kMaxHermite> r4_a{};
    std::array<Vec4d, kMaxHermite> r4_b{};
    std::array<Vec8d, kMaxHermite> r8_a{};
    std::array<Vec8d, kMaxHermite> r8_b{};
    std::vector<Vec4d> r_sum4;
    std::vector<Vec8d> t1_8;
    std::vector<Vec4d> t1_4;
    std::vector<double> t1_s;
    std::vector<Vec8d> acc8;
    std::vector<Vec4d> acc4;

    std::vector<double> op_zeta;
    std::vector<double> op_pref;
    std::vector<double> op_wa;
    std::vector<double> op_wb;
    std::vector<double> op_alpha;
    std::vector<double> op_beta;
    std::vector<std::array<OpVop1dSet, 3>> op_f0;
    std::vector<std::array<OpVop1dSet, 3>> op_df1;
    std::vector<std::array<OpVop1dSet, 3>> op_df2;
    std::vector<PointCharge> coin_charges;
};

OpVopScratch& opvop_scratch()
{
    return engine_scratch_slot<ScratchSlot::Md1eOpVop, OpVopScratch>();
}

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

template <SimdReal Value>
inline void build_opvop_t1z_4(
    int la, int lb,
    int dz_ord,
    int r_vshift,
    int xy_extra,
    int u_stride,
    const OpVop1dSet& fz,
    const Value* __restrict__ R,
    const HermiteTables& H,
    Value* __restrict__ t1_flat,
    std::size_t t1_op_sz) noexcept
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
            t1_flat + static_cast<std::size_t>(kz) * t1_op_sz);
    }
}

template <SimdReal Value>
inline void contract_opvop_4comp(
    int la, int lb, int na, int nb,
    int dx_ord, int dy_ord,
    int t_shift, int u_shift,
    int u_stride,
    Value scale_v,
    const OpVop1dSet& fx,
    const OpVop1dSet& fy,
    const Value* __restrict__ t1_flat,
    std::size_t t1_op_sz,
    Value* __restrict__ dst_block4) noexcept
{
    const auto comps_a = cca_components(la);
    const auto comps_b = cca_components(lb);
    const int jz_stride = lb + 1;
    const int tu_stride = u_stride * u_stride;
    const std::size_t set = static_cast<std::size_t>(na) * nb;

    const double* const fx00 = fx.tbl[0].data();
    const double* const fx10 = fx.tbl[1].data();
    const double* const fx01 = fx.tbl[2].data();
    const double* const fx11 = fx.tbl[3].data();

    const double* const fy00 = fy.tbl[0].data();
    const double* const fy10 = fy.tbl[1].data();
    const double* const fy01 = fy.tbl[2].data();
    const double* const fy11 = fy.tbl[3].data();

    const Value* const t1_0 = t1_flat;
    const Value* const t1_1 = t1_flat + t1_op_sz;
    const Value* const t1_2 = t1_flat + 2 * t1_op_sz;
    const Value* const t1_3 = t1_flat + 3 * t1_op_sz;

    for (int ia = 0; ia < na; ++ia) {
        const auto ca = comps_a[static_cast<std::size_t>(ia)];
        for (int ib = 0; ib < nb; ++ib) {
            const auto cb = comps_b[static_cast<std::size_t>(ib)];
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

            const Value* __restrict__ z00_base = t1_0 + z_off;
            const Value* __restrict__ z10_base = t1_1 + z_off;
            const Value* __restrict__ z01_base = t1_2 + z_off;
            const Value* __restrict__ z11_base = t1_3 + z_off;

            Value o0(0.0), o1(0.0), o2(0.0), o3(0.0);

            for (int t = 0; t <= tx0 + 2; ++t) {
                const Value* __restrict__ r00 = z00_base + t * u_stride;
                const Value u_00_00 = hermite_dot_1d<Value>(y00, r00, ty0);
                o0 = simd_fmadd(Value(x11[t]), u_00_00, o0);

                if (t <= tx0 + 1) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value u_01_00 = hermite_dot_1d<Value>(y01, r00, ty0 + 1);
                    const Value u_10_00 = hermite_dot_1d<Value>(y10, r00, ty0 + 1);
                    const Value u_00_10 = hermite_dot_1d<Value>(y00, r10, ty0);
                    const Value u_00_01 = hermite_dot_1d<Value>(y00, r01, ty0);
                    const Value vx10(x10[t]);
                    const Value vx01(x01[t]);
                    o2 += vx01 * u_00_10 - vx10 * u_00_01;
                    o3 += vx10 * u_01_00 - vx01 * u_10_00;
                }

                if (t <= tx0) {
                    const Value* __restrict__ r10 = z10_base + t * u_stride;
                    const Value* __restrict__ r01 = z01_base + t * u_stride;
                    const Value* __restrict__ r11 = z11_base + t * u_stride;
                    const Value u_11_00 = hermite_dot_1d<Value>(y11, r00, ty0 + 2);
                    const Value u_00_11 = hermite_dot_1d<Value>(y00, r11, ty0);
                    const Value u_10_01 = hermite_dot_1d<Value>(y10, r01, ty0 + 1);
                    const Value u_01_10 = hermite_dot_1d<Value>(y01, r10, ty0 + 1);
                    const Value vx00(x00[t]);
                    o0 = simd_fmadd(vx00, u_11_00 + u_00_11, o0);
                    o1 = simd_fmadd(vx00, u_10_01 - u_01_10, o1);
                }
            }

            dst_block4[0 * set + elem] = simd_fmadd(scale_v, o0, dst_block4[0 * set + elem]);
            dst_block4[1 * set + elem] = simd_fmadd(scale_v, o1, dst_block4[1 * set + elem]);
            dst_block4[2 * set + elem] = simd_fmadd(scale_v, o2, dst_block4[2 * set + elem]);
            dst_block4[3 * set + elem] = simd_fmadd(scale_v, o3, dst_block4[3 * set + elem]);
        }
    }
}

inline void normalize_opvop_block4(int la, int lb, std::size_t set, double* block4) noexcept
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
    double* out,
    bool apply_norm)
{
    validate_shell(a);
    validate_shell(b);
    validate_charges(charges, ncharges);
    if (deriv_order < 0 || deriv_order > 2 ||
        a.l + 1 + deriv_order > kMaxAngularMomentum ||
        b.l + 1 + deriv_order > kMaxAngularMomentum) {
        throw am_limit_exceeded("md_1e: opVop derivative exceeds supported angular momentum");
    }

    const int la = a.l;
    const int lb = b.l;
    const int na = ncart(la);
    const int nb = ncart(lb);
    const std::size_t set = static_cast<std::size_t>(na) * nb;
    const std::size_t set4 = 4u * set;
    const std::size_t nderiv =
        (deriv_order == 0) ? 1u
      : (deriv_order == 1) ? (6u + 3u * ncharges)
                           : (21u + 24u * ncharges);
    std::fill_n(out, nderiv * set4, 0.0);
    if (ncharges == 0) return;

    const NormalizedRshOp rsh = NormalizedRshOp::from_scales(v.full, v.erf, v.omega);
    if (rsh.is_zero()) return;

    int X = (la < lb) ? 0 : (la > lb ? 1 : 0);
    if (deriv_order > 0 && la == lb && a.center != b.center) {
        X = (la == 0) ? ((shell_max_exponent(a) >= shell_max_exponent(b)) ? 0 : 1)
                      : ((shell_max_exponent(a) <= shell_max_exponent(b)) ? 0 : 1);
    }
    const int Y = 1 - X;

    OpVopScratch& scr = opvop_scratch();
    scr.op_zeta.clear();
    scr.op_pref.clear();
    scr.op_wa.clear();
    scr.op_wb.clear();
    scr.op_alpha.clear();
    scr.op_beta.clear();
    scr.op_f0.clear();
    scr.op_df1.clear();
    scr.op_df2.clear();

    for_each_primitive_pair(a, b, [&](const PrimitivePair& pair) {
        const std::size_t idx = scr.op_zeta.size();
        scr.op_zeta.push_back(pair.zeta);
        scr.op_pref.push_back((4.0 * kPi * pair.sigma) * pair.scale);
        scr.op_wa.push_back(pair.wa_pos);
        scr.op_wb.push_back(pair.wb_pos);
        scr.op_alpha.push_back(pair.alpha);
        scr.op_beta.push_back(pair.beta);
        scr.op_f0.emplace_back();
        if (deriv_order >= 1) scr.op_df1.emplace_back();
        if (deriv_order >= 2) scr.op_df2.emplace_back();
        for (std::size_t ax = 0; ax < 3; ++ax) {
            build_opvop_1d_axis(
                la, lb, X, deriv_order, pair.alpha, pair.beta, pair.sigma,
                pair.pa[ax], pair.pb[ax],
                scr.op_f0[idx][ax],
                deriv_order >= 1 ? &scr.op_df1[idx][ax] : nullptr,
                deriv_order >= 2 ? &scr.op_df2[idx][ax] : nullptr);
        }
    });

    const std::size_t npairs = scr.op_zeta.size();
    if (npairs == 0) return;

    // Exact distributional Poisson cusp handling for d2 coincident (s|s) + bare point charge.
    PointCharge coin_charges_stk[64];
    const PointCharge* eff_charges = charges;
    std::size_t coin_idx_stk[8];
    std::size_t n_coin = 0;
    if (deriv_order == 2 && la == 0 && lb == 0 && a.center == b.center && !rsh.has_lr) {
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
                if (scr.coin_charges.size() < ncharges) scr.coin_charges.resize(ncharges);
                dst = scr.coin_charges.data();
            }
            std::copy_n(charges, ncharges, dst);
            for (std::size_t k = 0; k < n_coin; ++k) dst[coin_idx_stk[k]].charge = 0.0;
            eff_charges = dst;
        } else {
            n_coin = 0;
        }
    }

    auto shell_set4 = [&](int p, int q) -> double* {
        return out + static_cast<std::size_t>(tri_index(6, p, q)) * set4;
    };
    auto charge_set4 = [&](std::size_t c, int k) -> double* {
        return out + (21 + 24 * c + static_cast<std::size_t>(k)) * set4;
    };

    if (n_coin > 0) {
        bool coin_same_shell = (a.primitives.size() == b.primitives.size());
        if (coin_same_shell) {
            for (std::size_t p = 0; p < a.primitives.size(); ++p) {
                if (a.primitives[p].exponent != b.primitives[p].exponent ||
                    a.primitives[p].coefficient != b.primitives[p].coefficient) {
                    coin_same_shell = false;
                    break;
                }
            }
        }
        for (std::size_t p = 0; p < npairs; ++p) {
            const double prefactor = scr.op_pref[p];
            const double alpha = scr.op_alpha[p];
            const double beta = scr.op_beta[p];
            const double zeta = scr.op_zeta[p];
            const double alpha_X = (X == 0) ? alpha : beta;
            const double alpha_Y = (X == 0) ? beta : alpha;
            const double mu = (alpha * beta) / zeta;
            const double c_xc_diag =
                coin_same_shell ? 0.0 : (4.0 / 3.0) * prefactor * mu * (alpha_Y - alpha_X);
            const double c_xx_diag =
                (8.0 / 3.0) * prefactor * mu * alpha_X * (alpha_X + 5.0 * alpha_Y) / zeta;
            const double c_tau =
                ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * prefactor * alpha * beta;
            double z_tot = 0.0;
            for (std::size_t k = 0; k < n_coin; ++k) {
                const std::size_t c = coin_idx_stk[k];
                const double z_eff = rsh.full_scale * charges[c].charge;
                z_tot += z_eff;
                const double xc_d = z_eff * c_xc_diag;
                const double tau = z_eff * c_tau;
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
        }
    }

    const int L_ext = la + lb + 2 + deriv_order;
    const int u_stride = L_ext + 1;
    const int nherm = num_hermite(L_ext);
    const std::size_t t1_op_sz =
        static_cast<std::size_t>(la + 1) * (lb + 1) *
        static_cast<std::size_t>(u_stride * u_stride);
    const HermiteTables& H = hermite_tables();

    if (scr.r_sum4.size() < npairs * static_cast<std::size_t>(nherm)) {
        scr.r_sum4.resize(npairs * static_cast<std::size_t>(nherm));
    }
    std::fill_n(scr.r_sum4.data(), npairs * static_cast<std::size_t>(nherm), Vec4d(0.0));
    if (scr.t1_s.size() < 4 * t1_op_sz) scr.t1_s.resize(4 * t1_op_sz);

    const std::size_t n_c_blocks = (deriv_order == 0) ? 0u : (deriv_order == 1 ? 3u : 15u);
    if (n_c_blocks > 0 && n_coin < ncharges) {
        if (ncharges >= 8) {
            if (scr.t1_8.size() < 4 * t1_op_sz) scr.t1_8.resize(4 * t1_op_sz);
            if (scr.acc8.size() < n_c_blocks * set4) scr.acc8.resize(n_c_blocks * set4);
        }
        if ((ncharges & 7u) != 0u) {
            if (scr.t1_4.size() < 4 * t1_op_sz) scr.t1_4.resize(4 * t1_op_sz);
            if (scr.acc4.size() < n_c_blocks * set4) scr.acc4.resize(n_c_blocks * set4);
        }
    }

    const bool need_corr = apply_norm && (la >= 2 || lb >= 2);
    const double* const shape_a = need_corr ? cartesian_component_corrections(la) : nullptr;
    const double* const shape_b = need_corr ? cartesian_component_corrections(lb) : nullptr;

    if (n_coin < ncharges) {
        auto run_charge_batch = [&]<SimdReal Vec>(
                                    std::size_t c0, int nvalid,
                                    Vec* __restrict__ t1_buf,
                                    Vec* __restrict__ acc_buf,
                                    Vec* __restrict__ ra_buf,
                                    Vec* __restrict__ rb_buf) {
            const auto pack =
                ChargeBatchPack<Vec>::from_charges(a.center, b.center, eff_charges + c0, nvalid);
            if (n_c_blocks > 0) std::fill_n(acc_buf, n_c_blocks * set4, Vec(0.0));

            for (std::size_t p = 0; p < npairs; ++p) {
                const Vec* R = eval_coulomb_1e_batch_r<Vec>(
                    L_ext, scr.op_zeta[p], scr.op_wa[p], scr.op_wb[p],
                    pack, rsh, H, ra_buf, rb_buf);
                Vec4d* __restrict__ rs = scr.r_sum4.data() + p * static_cast<std::size_t>(nherm);
                if constexpr (std::is_same_v<Vec, Vec8d>) {
                    for (int h = 0; h < nherm; ++h) rs[h] += R[h].lo() + R[h].hi();
                } else {
                    for (int h = 0; h < nherm; ++h) rs[h] += R[h];
                }

                if (deriv_order == 0) continue;

                const double prefactor = scr.op_pref[p];
                const Vec pref_v(prefactor);
                const Vec neg_pref_v(-prefactor);
                const auto& f0 = scr.op_f0[p];
                const auto& df1 = scr.op_df1[p];

                if (deriv_order == 1) {
                    build_opvop_t1z_4<Vec>(la, lb, 0, 0, 1, u_stride, f0[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(
                        la, lb, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v,
                        f0[0], f0[1], t1_buf, t1_op_sz, acc_buf + 0 * set4);
                    contract_opvop_4comp<Vec>(
                        la, lb, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v,
                        f0[0], f0[1], t1_buf, t1_op_sz, acc_buf + 1 * set4);

                    build_opvop_t1z_4<Vec>(la, lb, 0, 1, 0, u_stride, f0[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(
                        la, lb, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v,
                        f0[0], f0[1], t1_buf, t1_op_sz, acc_buf + 2 * set4);
                } else {
                    auto cc_blk = [&](int uv) { return acc_buf + static_cast<std::size_t>(uv) * set4; };
                    auto xc_blk = [&](int ij) { return acc_buf + static_cast<std::size_t>(6 + ij) * set4; };

                    build_opvop_t1z_4<Vec>(la, lb, 0, 0, 2, u_stride, f0[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 2, 0, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(0));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 1, 1, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(1));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 0, 2, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(3));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 1, 0, 1, 0, u_stride, neg_pref_v, df1[0], f0[1], t1_buf, t1_op_sz, xc_blk(0));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 1, 0, 0, 1, u_stride, neg_pref_v, df1[0], f0[1], t1_buf, t1_op_sz, xc_blk(1));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 1, 1, 0, u_stride, neg_pref_v, f0[0], df1[1], t1_buf, t1_op_sz, xc_blk(3));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 1, 0, 1, u_stride, neg_pref_v, f0[0], df1[1], t1_buf, t1_op_sz, xc_blk(4));

                    build_opvop_t1z_4<Vec>(la, lb, 0, 1, 1, u_stride, f0[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 1, 0, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(2));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 0, 1, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(4));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 1, 0, 0, 0, u_stride, neg_pref_v, df1[0], f0[1], t1_buf, t1_op_sz, xc_blk(2));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 1, 0, 0, u_stride, neg_pref_v, f0[0], df1[1], t1_buf, t1_op_sz, xc_blk(5));

                    build_opvop_t1z_4<Vec>(la, lb, 0, 2, 0, u_stride, f0[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 0, 0, u_stride, pref_v, f0[0], f0[1], t1_buf, t1_op_sz, cc_blk(5));

                    build_opvop_t1z_4<Vec>(la, lb, 1, 0, 1, u_stride, df1[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 1, 0, u_stride, neg_pref_v, f0[0], f0[1], t1_buf, t1_op_sz, xc_blk(6));
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 0, 1, u_stride, neg_pref_v, f0[0], f0[1], t1_buf, t1_op_sz, xc_blk(7));

                    build_opvop_t1z_4<Vec>(la, lb, 1, 1, 0, u_stride, df1[2], R, H, t1_buf, t1_op_sz);
                    contract_opvop_4comp<Vec>(la, lb, na, nb, 0, 0, 0, 0, u_stride, neg_pref_v, f0[0], f0[1], t1_buf, t1_op_sz, xc_blk(8));
                }
            }

            if (deriv_order == 1) {
                double* c_ptrs[8];
                for (int lane = 0; lane < nvalid; ++lane) {
                    c_ptrs[lane] = out + (6 + 3 * (c0 + static_cast<std::size_t>(lane))) * set4;
                }
                unpack_simd_sets_to_charges<Vec>(
                    acc_buf, 3 * 4, na, nb, need_corr, shape_a, shape_b, nvalid, c_ptrs, set);
            } else if (deriv_order == 2) {
                double* cc_ptrs[8];
                double* xc_ptrs[8];
                for (int lane = 0; lane < nvalid; ++lane) {
                    const std::size_t c = c0 + static_cast<std::size_t>(lane);
                    cc_ptrs[lane] = charge_set4(c, 18);
                    xc_ptrs[lane] = charge_set4(c, 9 * X);
                }
                unpack_simd_sets_to_charges<Vec>(
                    acc_buf, 6 * 4, na, nb, need_corr, shape_a, shape_b, nvalid, cc_ptrs, set);
                unpack_simd_sets_to_charges<Vec>(
                    acc_buf + 6 * set4, 9 * 4, na, nb, need_corr, shape_a, shape_b, nvalid, xc_ptrs, set);
            }
        };

        std::size_t c0 = 0;
        for (; c0 + 8 <= ncharges; c0 += 8) {
            run_charge_batch.template operator()<Vec8d>(
                c0, 8, scr.t1_8.data(), scr.acc8.data(), scr.r8_a.data(), scr.r8_b.data());
        }
        for (; c0 < ncharges; c0 += 4) {
            const int nv = static_cast<int>(std::min<std::size_t>(4u, ncharges - c0));
            run_charge_batch.template operator()<Vec4d>(
                c0, nv, scr.t1_4.data(), scr.acc4.data(), scr.r4_a.data(), scr.r4_b.data());
        }
    }

    // Shell-only contraction on charge-summed R_sum.
    double* const t1s_buf = scr.t1_s.data();
    double R_buf[kMaxHermite];
    if (n_coin < ncharges) {
        for (std::size_t p = 0; p < npairs; ++p) {
            reduce_r_sum4_to_scalar(
                scr.r_sum4.data() + p * static_cast<std::size_t>(nherm), nherm, R_buf);
            const double prefactor = scr.op_pref[p];
            const auto& f0 = scr.op_f0[p];

            if (deriv_order == 0) {
                build_opvop_t1z_4<double>(la, lb, 0, 0, 0, u_stride, f0[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(
                    la, lb, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                    f0[0], f0[1], t1s_buf, t1_op_sz, out);
            } else if (deriv_order == 1) {
                const auto& df1 = scr.op_df1[p];
                double* const dX_base = out + static_cast<std::size_t>(3 * X) * set4;
                build_opvop_t1z_4<double>(la, lb, 0, 0, 1, u_stride, f0[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(
                    la, lb, na, nb, 1, 0, 0, 0, u_stride, prefactor,
                    df1[0], f0[1], t1s_buf, t1_op_sz, dX_base + 0 * set4);
                contract_opvop_4comp<double>(
                    la, lb, na, nb, 0, 1, 0, 0, u_stride, prefactor,
                    f0[0], df1[1], t1s_buf, t1_op_sz, dX_base + 1 * set4);

                build_opvop_t1z_4<double>(la, lb, 1, 0, 0, u_stride, df1[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(
                    la, lb, na, nb, 0, 0, 0, 0, u_stride, prefactor,
                    f0[0], f0[1], t1s_buf, t1_op_sz, dX_base + 2 * set4);
            } else {
                const auto& df1 = scr.op_df1[p];
                const auto& df2 = scr.op_df2[p];
                build_opvop_t1z_4<double>(la, lb, 0, 0, 2, u_stride, f0[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(la, lb, na, nb, 2, 0, 0, 0, u_stride, prefactor, df2[0], f0[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 0, 3 * X + 0));
                contract_opvop_4comp<double>(la, lb, na, nb, 1, 1, 0, 0, u_stride, prefactor, df1[0], df1[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 0, 3 * X + 1));
                contract_opvop_4comp<double>(la, lb, na, nb, 0, 2, 0, 0, u_stride, prefactor, f0[0], df2[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 1, 3 * X + 1));

                build_opvop_t1z_4<double>(la, lb, 1, 0, 1, u_stride, df1[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(la, lb, na, nb, 1, 0, 0, 0, u_stride, prefactor, df1[0], f0[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 0, 3 * X + 2));
                contract_opvop_4comp<double>(la, lb, na, nb, 0, 1, 0, 0, u_stride, prefactor, f0[0], df1[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 1, 3 * X + 2));

                build_opvop_t1z_4<double>(la, lb, 2, 0, 0, u_stride, df2[2], R_buf, H, t1s_buf, t1_op_sz);
                contract_opvop_4comp<double>(la, lb, na, nb, 0, 0, 0, 0, u_stride, prefactor, f0[0], f0[1], t1s_buf, t1_op_sz, shell_set4(3 * X + 2, 3 * X + 2));
            }
        }
    }

    if (deriv_order == 0) {
        if (need_corr) normalize_opvop_block4(la, lb, set, out);
        return;
    }

    if (deriv_order == 1) {
        double* const dX_base = out + static_cast<std::size_t>(3 * X) * set4;
        double* const dY_base = out + static_cast<std::size_t>(3 * Y) * set4;
        if (need_corr) {
            for (int ax = 0; ax < 3; ++ax) {
                normalize_opvop_block4(la, lb, set, dX_base + static_cast<std::size_t>(ax) * set4);
            }
        }
        for (int ax = 0; ax < 3; ++ax) {
            const double* __restrict__ sx_ptr = dX_base + static_cast<std::size_t>(ax) * set4;
            double* __restrict__ dy_ptr = dY_base + static_cast<std::size_t>(ax) * set4;
            for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] = -sx_ptr[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* __restrict__ sc_ptr =
                    out + (6 + 3 * c + static_cast<std::size_t>(ax)) * set4;
                for (std::size_t k = 0; k < set4; ++k) dy_ptr[k] -= sc_ptr[k];
            }
        }
        return;
    }

    if (need_corr) {
        for (int i = 0; i < 3; ++i) {
            for (int j = i; j < 3; ++j) {
                normalize_opvop_block4(la, lb, set, shell_set4(3 * X + i, 3 * X + j));
            }
        }
    }
    for (std::size_t c = 0; c < ncharges; ++c) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double* __restrict__ xc = charge_set4(c, 9 * X + 3 * i + j);
                const double* __restrict__ cc =
                    charge_set4(c, 18 + tri_index(3, std::min(i, j), std::max(i, j)));
                double* __restrict__ yc = charge_set4(c, 9 * Y + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) yc[k] = -xc[k] - cc[k];
            }
        }
    }

    auto h_ab_slot4 = [&](int ix, int jy) -> double* {
        return (X == 0) ? shell_set4(ix, 3 + jy) : shell_set4(jy, 3 + ix);
    };
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double* __restrict__ h_xy = h_ab_slot4(i, j);
            const double* __restrict__ h_xx =
                shell_set4(3 * X + std::min(i, j), 3 * X + std::max(i, j));
            for (std::size_t k = 0; k < set4; ++k) h_xy[k] = -h_xx[k];
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* __restrict__ xc = charge_set4(c, 9 * X + 3 * i + j);
                for (std::size_t k = 0; k < set4; ++k) h_xy[k] -= xc[k];
            }
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            double* __restrict__ h_yy = shell_set4(3 * Y + i, 3 * Y + j);
            const double* __restrict__ h_xx = shell_set4(3 * X + i, 3 * X + j);
            std::copy_n(h_xx, set4, h_yy);
            for (std::size_t c = 0; c < ncharges; ++c) {
                const double* __restrict__ xc_ij = charge_set4(c, 9 * X + 3 * i + j);
                const double* __restrict__ xc_ji = charge_set4(c, 9 * X + 3 * j + i);
                const double* __restrict__ cc_ij = charge_set4(c, 18 + tri_index(3, i, j));
                for (std::size_t k = 0; k < set4; ++k) {
                    h_yy[k] += (xc_ij[k] + xc_ji[k]) + cc_ij[k];
                }
            }
        }
    }
}

}  // namespace libaoint::engine::md_1e
