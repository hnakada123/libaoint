// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified 3D compact tetrahedral Hermite recurrence tables, scalar/SIMD R_tuv
// evaluation (with closed-form L <= 3 fast paths), primitive-pair E-coefficient
// expansion (d0 and d1), 4-ket-pair SIMD core+Hermite driver, and 3-stage
// ket/bra sum-factorization shared across `md_1e`, `df_2center`, `md_general`,
// and `eri_hermite_ss_deriv`.

#include "engine_types.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint::engine {

inline constexpr int num_tetrahedral_hermite(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

// CCA standard Cartesian index for `(lx, ly = l - lx - lz, lz)`.
inline constexpr int cca_cartesian_index(int l, int lx, int lz) noexcept
{
    const int r = l - lx;
    return (r * (r + 1)) / 2 + lz;
}

// Precomputed compact tetrahedral `(t, u, v)` index, parent recurrence links,
// and optional `+e_i` / `+(e_i + e_j)` derivative shift index tables up to
// `t + u + v <= MaxOrder`.
template <int MaxOrder, bool WithShifts = false>
struct TetrahedralHermiteTables {
    static constexpr int kMaxOrder = MaxOrder;
    static constexpr int kMaxTerms = num_tetrahedral_hermite(MaxOrder);
    static constexpr int kStepT = (MaxOrder + 1) * (MaxOrder + 1);

    std::array<short, kMaxTerms> lower1{};
    std::array<short, kMaxTerms> lower2{};
    std::array<unsigned char, kMaxTerms> axis{};
    std::array<double, kMaxTerms> coef{};
    short index[MaxOrder + 1][MaxOrder + 1][MaxOrder + 1]{};
    short shift1[WithShifts ? 3 : 1][WithShifts ? kMaxTerms : 1]{};
    short shift2[WithShifts ? 6 : 1][WithShifts ? kMaxTerms : 1]{};
};

template <int MaxOrder, bool WithShifts = false>
const TetrahedralHermiteTables<MaxOrder, WithShifts>& tetrahedral_hermite_tables()
{
    static const TetrahedralHermiteTables<MaxOrder, WithShifts> tables = [] {
        TetrahedralHermiteTables<MaxOrder, WithShifts> h{};
        int pos = 0;
        for (int order = 0; order <= MaxOrder; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    h.index[t][u][order - t - u] = static_cast<short>(pos++);
                }
            }
        }
        if constexpr (WithShifts) {
            for (int order = 0; order < MaxOrder; ++order) {
                for (int t = order; t >= 0; --t) {
                    for (int u = order - t; u >= 0; --u) {
                        const int v = order - t - u;
                        const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                        h.shift1[0][p] = h.index[t + 1][u][v];
                        h.shift1[1][p] = h.index[t][u + 1][v];
                        h.shift1[2][p] = h.index[t][u][v + 1];
                        if (order + 2 <= MaxOrder) {
                            h.shift2[0][p] = h.index[t + 2][u][v];
                            h.shift2[1][p] = h.index[t + 1][u + 1][v];
                            h.shift2[2][p] = h.index[t + 1][u][v + 1];
                            h.shift2[3][p] = h.index[t][u + 2][v];
                            h.shift2[4][p] = h.index[t][u + 1][v + 1];
                            h.shift2[5][p] = h.index[t][u][v + 2];
                        }
                    }
                }
            }
        }
        for (int order = 1; order <= MaxOrder; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    const int v = order - t - u;
                    const auto p = static_cast<std::size_t>(h.index[t][u][v]);
                    int ax = 2;
                    int power = v;
                    int low[3] = {t, u, v};
                    if (t > 0) {
                        ax = 0;
                        power = t;
                    } else if (u > 0) {
                        ax = 1;
                        power = u;
                    }
                    low[ax] -= 1;
                    h.axis[p] = static_cast<unsigned char>(ax);
                    h.lower1[p] = h.index[low[0]][low[1]][low[2]];
                    h.coef[p] = static_cast<double>(power - 1);
                    if (power > 1) {
                        low[ax] -= 1;
                        h.lower2[p] = h.index[low[0]][low[1]][low[2]];
                    } else {
                        h.lower2[p] = 0;
                    }
                }
            }
        }
        return h;
    }();
    return tables;
}

// Evaluate compact tetrahedral Hermite integrals `R^0_tuv` (`t + u + v <= L`)
// from `G[m] = R^m_000` (`0 <= m <= L`) using closed-form fast paths for L <= 3
// and ping-pong buffers `buf_a` / `buf_b` for L >= 4 (`double`, `Vec4d`, `Vec8d`).
template <class Value, class Table>
inline Value* eval_tetrahedral_hermite_r(
    int L,
    const Table& H,
    const Value* __restrict__ G,
    const Value* __restrict__ PQ,
    Value* __restrict__ buf_a,
    Value* __restrict__ buf_b) noexcept
{
    const Value px = PQ[0], py = PQ[1], pz = PQ[2];
    if (L <= 0) {
        buf_a[0] = G[0];
        return buf_a;
    }
    if (L == 1) {
        const Value g1 = G[1];
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        return buf_a;
    }
    if (L == 2) {
        const Value g1 = G[1], g2 = G[2];
        const Value pxg2 = px * g2, pyg2 = py * g2, pzg2 = pz * g2;
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        buf_a[4] = simd_fmadd(px, pxg2, g1);
        buf_a[5] = px * pyg2;
        buf_a[6] = px * pzg2;
        buf_a[7] = simd_fmadd(py, pyg2, g1);
        buf_a[8] = py * pzg2;
        buf_a[9] = simd_fmadd(pz, pzg2, g1);
        return buf_a;
    }
    if (L == 3) {
        const Value g1 = G[1], g2 = G[2], g3 = G[3];
        const Value px2g3 = (px * px) * g3;
        const Value py2g3 = (py * py) * g3;
        const Value pz2g3 = (pz * pz) * g3;
        const Value three(3.0);
        buf_a[0] = G[0];
        buf_a[1] = px * g1;
        buf_a[2] = py * g1;
        buf_a[3] = pz * g1;
        buf_a[4] = simd_fmadd(px, px * g2, g1);
        buf_a[5] = (px * py) * g2;
        buf_a[6] = (px * pz) * g2;
        buf_a[7] = simd_fmadd(py, py * g2, g1);
        buf_a[8] = (py * pz) * g2;
        buf_a[9] = simd_fmadd(pz, pz * g2, g1);
        buf_a[10] = px * simd_fmadd(three, g2, px2g3);
        buf_a[11] = py * (px2g3 + g2);
        buf_a[12] = pz * (px2g3 + g2);
        buf_a[13] = px * (py2g3 + g2);
        buf_a[14] = ((px * py) * pz) * g3;
        buf_a[15] = px * (pz2g3 + g2);
        buf_a[16] = py * simd_fmadd(three, g2, py2g3);
        buf_a[17] = pz * (py2g3 + g2);
        buf_a[18] = py * (pz2g3 + g2);
        buf_a[19] = pz * simd_fmadd(three, g2, pz2g3);
        return buf_a;
    }

    Value* cur = buf_a;
    Value* nxt = buf_b;
    cur[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = G[m];
        const int n = num_tetrahedral_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const auto p = static_cast<std::size_t>(h);
            nxt[h] = simd_fmadd(PQ[H.axis[p]], cur[H.lower1[p]],
                                Value(H.coef[p]) * cur[H.lower2[p]]);
        }
        std::swap(cur, nxt);
    }
    return cur;
}

// Transpose 4-lane `Vec4d` Hermite vector `R_v[0..nh_tot-1]` into `nvalid`
// contiguous per-lane buffers `rl[0..nvalid-1][0..nh_tot-1]`.
inline void unpack_hermite_vec4_lanes(
    const Vec4d* __restrict__ R_v,
    int nh_tot,
    int nvalid,
    std::array<std::vector<double>, 4>& R_lanes,
    double* rl[4]) noexcept
{
    for (int lane = 0; lane < 4; ++lane) {
        rl[lane] = R_lanes[static_cast<std::size_t>(lane)].data();
    }
    for (int h = 0; h < nh_tot; ++h) {
        alignas(32) double tmp[4];
        R_v[h].store(tmp);
        for (int lane = 0; lane < nvalid; ++lane) {
            rl[lane][h] = tmp[lane];
        }
    }
}

// Screened primitive-pair Hermite expansion `E[axis][i][j][t]` (optional, for
// bra use), ket-signed `(-1)^t E[axis][i][j][t]` (`E_neg`), and optional
// 1st-derivative `Ed[0..1]` / `Ed_neg[0..1]` tables.
struct HermitePairExpansion {
    int l1 = 0;
    int l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size = 0;   // (l1 + 1) * (l2 + 1) * (l1 + l2 + 1)
    std::size_t axis_size1 = 0;  // (l1 + 1) * (l2 + 1) * (l1 + l2 + 2)
    std::vector<double> p, inv_p, coef;
    std::vector<double> centre;  // 3 per pair
    std::vector<double> E;       // populated when keep_unsigned_e == true
    std::vector<double> E_neg;   // 3 * axis_size per pair, with (-1)^t factor
    std::array<std::vector<double>, 2> Ed, Ed_neg;

    const double* e(std::size_t pair, int axis) const noexcept
    {
        return E.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
    }
    const double* e_neg(std::size_t pair, int axis) const noexcept
    {
        return E_neg.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
    }
    const double* ed(int which, std::size_t pair, int axis) const noexcept
    {
        return Ed[static_cast<std::size_t>(which)].data() +
               (pair * 3 + static_cast<std::size_t>(axis)) * axis_size1;
    }
    const double* ed_neg(int which, std::size_t pair, int axis) const noexcept
    {
        return Ed_neg[static_cast<std::size_t>(which)].data() +
               (pair * 3 + static_cast<std::size_t>(axis)) * axis_size1;
    }
};

inline void build_hermite_pair_expansion(
    const md_eri::Shell& s1,
    const md_eri::Shell& s2,
    double precision,
    bool keep_unsigned_e,
    bool reject_zero_exp_sum,
    HermitePairExpansion& out,
    bool need_d1 = false,
    bool need_d2 = false)
{
    const int l1 = s1.l;
    const int l2 = s2.l;
    const int l1_ext = l1 + (need_d1 ? 1 : 0);
    const int l2_ext = l2 + (need_d2 ? 1 : 0);
    const int nt0 = l1 + l2 + 1;
    const int nt1 = l1 + l2 + 2;
    const int nt_raw = l1_ext + l2_ext + 1;
    const bool has_deriv = need_d1 || need_d2;

    out.l1 = l1;
    out.l2 = l2;
    out.axis_size = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt0);
    out.axis_size1 = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt1);
    out.npair = 0;
    out.p.clear();
    out.inv_p.clear();
    out.coef.clear();
    out.centre.clear();
    out.E.clear();
    out.E_neg.clear();
    for (int w = 0; w < 2; ++w) {
        out.Ed[static_cast<std::size_t>(w)].clear();
        out.Ed_neg[static_cast<std::size_t>(w)].clear();
    }

    const std::array<double, 3> AB{
        s1.center[0] - s2.center[0],
        s1.center[1] - s2.center[1],
        s1.center[2] - s2.center[2],
    };
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    auto at_raw = [l2_ext, nt_raw](int i, int j, int t) noexcept {
        return static_cast<std::size_t>((i * (l2_ext + 1) + j) * nt_raw + t);
    };
    auto at0 = [l2, nt0](int i, int j, int t) noexcept {
        return static_cast<std::size_t>((i * (l2 + 1) + j) * nt0 + t);
    };
    auto at1 = [l2, nt1](int i, int j, int t) noexcept {
        return static_cast<std::size_t>((i * (l2 + 1) + j) * nt1 + t);
    };
    double E_stk[(kGeneralMaxL + 2) * (kGeneralMaxL + 2) * (2 * kGeneralMaxL + 3)];

    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
        double amp1 = 1.0;
        if (need_d1) {
            amp1 = std::max(amp1, 2.0 * pa.exponent);
            if (l1 > 0) amp1 = std::max(amp1, static_cast<double>(l1));
        }
        for (const auto& pb : s2.primitives) {
            const double cb = pb.coefficient;
            const double p = pa.exponent + pb.exponent;
            if (!(p > 0.0)) {
                if (reject_zero_exp_sum) {
                    throw std::invalid_argument(
                        "libaoint: two unit shells cannot form a charge distribution");
                }
                continue;
            }
            if (!std::isfinite(p)) {
                throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
            }
            double amp2 = 1.0;
            if (need_d2) {
                amp2 = std::max(amp2, 2.0 * pb.exponent);
                if (l2 > 0) amp2 = std::max(amp2, static_cast<double>(l2));
            }
            const double inv_p = 1.0 / p;
            const double mu = pa.exponent * pb.exponent * inv_p;
            const double c12 = ca * cb;
            if (!std::isfinite(c12)) {
                throw std::invalid_argument("libaoint: primitive coefficient product overflowed");
            }
            const double exp_ab = (AB2 == 0.0) ? 1.0 : fast_exp_scalar(-mu * AB2);
            if (std::max(amp1, amp2) * std::abs(c12) * exp_ab < precision) continue;

            const std::size_t base0 = out.E_neg.size();
            const std::size_t base1_0 = out.Ed[0].size();
            const std::size_t base1_1 = out.Ed[1].size();
            if (keep_unsigned_e) out.E.resize(base0 + 3 * out.axis_size, 0.0);
            out.E_neg.resize(base0 + 3 * out.axis_size, 0.0);
            if (need_d1) {
                out.Ed[0].resize(base1_0 + 3 * out.axis_size1, 0.0);
                out.Ed_neg[0].resize(base1_0 + 3 * out.axis_size1, 0.0);
            }
            if (need_d2) {
                out.Ed[1].resize(base1_1 + 3 * out.axis_size1, 0.0);
                out.Ed_neg[1].resize(base1_1 + 3 * out.axis_size1, 0.0);
            }
            out.p.push_back(p);
            out.inv_p.push_back(inv_p);
            out.coef.push_back(c12);

            const double inv2p = 0.5 * inv_p;
            for (int axis = 0; axis < 3; ++axis) {
                const auto x = static_cast<std::size_t>(axis);
                const double P = (pa.exponent * s1.center[x] + pb.exponent * s2.center[x]) * inv_p;
                out.centre.push_back(P);
                const double PA = -pb.exponent * inv_p * AB[x];
                const double PB = pa.exponent * inv_p * AB[x];

                double* __restrict__ E_raw =
                    (!has_deriv && keep_unsigned_e)
                        ? (out.E.data() + base0 + x * out.axis_size)
                        : E_stk;
                E_raw[at_raw(0, 0, 0)] =
                    (AB[x] == 0.0) ? 1.0 : fast_exp_scalar(-mu * AB[x] * AB[x]);
                for (int i = 0; i < l1_ext; ++i) {
                    for (int t = 0; t <= i + 1; ++t) {
                        double v = 0.0;
                        if (t > 0) v += inv2p * E_raw[at_raw(i, 0, t - 1)];
                        if (t <= i) v += PA * E_raw[at_raw(i, 0, t)];
                        if (t + 1 <= i) v += static_cast<double>(t + 1) * E_raw[at_raw(i, 0, t + 1)];
                        E_raw[at_raw(i + 1, 0, t)] = v;
                    }
                }
                for (int i = 0; i <= l1_ext; ++i) {
                    for (int j = 0; j < l2_ext; ++j) {
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = 0.0;
                            if (t > 0) v += inv2p * E_raw[at_raw(i, j, t - 1)];
                            if (t <= i + j) v += PB * E_raw[at_raw(i, j, t)];
                            if (t + 1 <= i + j) v += static_cast<double>(t + 1) * E_raw[at_raw(i, j, t + 1)];
                            E_raw[at_raw(i, j + 1, t)] = v;
                        }
                    }
                }

                double* __restrict__ e0 =
                    keep_unsigned_e ? (out.E.data() + base0 + x * out.axis_size) : nullptr;
                double* __restrict__ e0n = out.E_neg.data() + base0 + x * out.axis_size;
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j <= l2; ++j) {
                        for (int t = 0; t <= i + j; ++t) {
                            const double v = E_raw[at_raw(i, j, t)];
                            const std::size_t idx = at0(i, j, t);
                            if (has_deriv && e0 != nullptr) e0[idx] = v;
                            e0n[idx] = ((t & 1) != 0) ? -v : v;
                        }
                    }
                }
                if (need_d1) {
                    double* __restrict__ e1 = out.Ed[0].data() + base1_0 + x * out.axis_size1;
                    double* __restrict__ e1n = out.Ed_neg[0].data() + base1_0 + x * out.axis_size1;
                    const double two_a = 2.0 * pa.exponent;
                    for (int i = 0; i <= l1; ++i) {
                        for (int j = 0; j <= l2; ++j) {
                            for (int t = 0; t <= i + j + 1; ++t) {
                                double v = two_a * E_raw[at_raw(i + 1, j, t)];
                                if (i > 0 && t <= i - 1 + j) {
                                    v -= static_cast<double>(i) * E_raw[at_raw(i - 1, j, t)];
                                }
                                const std::size_t idx = at1(i, j, t);
                                e1[idx] = v;
                                e1n[idx] = ((t & 1) != 0) ? -v : v;
                            }
                        }
                    }
                }
                if (need_d2) {
                    double* __restrict__ e2 = out.Ed[1].data() + base1_1 + x * out.axis_size1;
                    double* __restrict__ e2n = out.Ed_neg[1].data() + base1_1 + x * out.axis_size1;
                    const double two_b = 2.0 * pb.exponent;
                    for (int i = 0; i <= l1; ++i) {
                        for (int j = 0; j <= l2; ++j) {
                            for (int t = 0; t <= i + j + 1; ++t) {
                                double v = two_b * E_raw[at_raw(i, j + 1, t)];
                                if (j > 0 && t <= i + j - 1) {
                                    v -= static_cast<double>(j) * E_raw[at_raw(i, j - 1, t)];
                                }
                                const std::size_t idx = at1(i, j, t);
                                e2[idx] = v;
                                e2n[idx] = ((t & 1) != 0) ? -v : v;
                            }
                        }
                    }
                }
            }
            ++out.npair;
        }
    }
}

// Evaluates core integrals + tetrahedral Hermite `R` across `ket.npair`
// (scalar for `npair == 1 || force_scalar`, 4-lane `Vec4d` chunks otherwise)
// and invokes `on_ket_r(ik, R_ptr)` for each ket primitive pair.
template <class Table, class EvalCore1, class EvalCore4, class OnKetR>
inline void for_each_ket_hermite_r(
    int L,
    double p_exp,
    double P0, double P1, double P2,
    double bra_pref,
    const HermitePairExpansion& ket,
    const Table& H,
    bool force_scalar,
    double* __restrict__ r_a_s,
    double* __restrict__ r_b_s,
    Vec4d* __restrict__ r_a_v,
    Vec4d* __restrict__ r_b_v,
    std::array<std::vector<double>, 4>& R_lanes,
    EvalCore1&& eval_core_1,
    EvalCore4&& eval_core_4,
    OnKetR&& on_ket_r)
{
    if (ket.npair == 1 || force_scalar) {
        double G_stk[Table::kMaxOrder + 1];
        for (std::size_t ik = 0; ik < ket.npair; ++ik) {
            const double q = ket.p[ik];
            const double inv_pq = 1.0 / (p_exp + q);
            const double rho = p_exp * q * inv_pq;
            const double PQ[3] = {
                P0 - ket.centre[3 * ik],
                P1 - ket.centre[3 * ik + 1],
                P2 - ket.centre[3 * ik + 2],
            };
            const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
            const double pref = bra_pref * ket.inv_p[ik] * ket.coef[ik] * std::sqrt(inv_pq);
            eval_core_1(rho, T, pref, G_stk);
            const double* cur = eval_tetrahedral_hermite_r(L, H, G_stk, PQ, r_a_s, r_b_s);
            on_ket_r(ik, cur);
        }
        return;
    }

    const int nh_tot = num_tetrahedral_hermite(L);
    Vec4d G_v_stk[Table::kMaxOrder + 1];
    for (std::size_t ik0 = 0; ik0 < ket.npair; ik0 += 4) {
        const int nvalid = static_cast<int>(std::min<std::size_t>(4, ket.npair - ik0));
        alignas(32) double rho_arr[4];
        alignas(32) double T_arr[4];
        alignas(32) double scale_arr[4];
        alignas(32) double pq_arr[3][4];

        for (int lane = 0; lane < 4; ++lane) {
            const std::size_t ik = ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0);
            const double q = ket.p[ik];
            const double inv_pq = 1.0 / (p_exp + q);
            const double rho = p_exp * q * inv_pq;
            const double dx = P0 - ket.centre[3 * ik];
            const double dy = P1 - ket.centre[3 * ik + 1];
            const double dz = P2 - ket.centre[3 * ik + 2];
            rho_arr[lane] = rho;
            T_arr[lane] = rho * (dx * dx + dy * dy + dz * dz);
            pq_arr[0][lane] = dx;
            pq_arr[1][lane] = dy;
            pq_arr[2][lane] = dz;
            scale_arr[lane] =
                (lane < nvalid)
                    ? (bra_pref * ket.inv_p[ik] * ket.coef[ik] * std::sqrt(inv_pq))
                    : 0.0;
        }

        eval_core_4(
            Vec4d::load(rho_arr), Vec4d::load(T_arr), Vec4d::load(scale_arr), G_v_stk);
        const Vec4d pq_v[3] = {
            Vec4d::load(pq_arr[0]),
            Vec4d::load(pq_arr[1]),
            Vec4d::load(pq_arr[2]),
        };
        Vec4d* cur_v = eval_tetrahedral_hermite_r(L, H, G_v_stk, pq_v, r_a_v, r_b_v);

        double* rl[4];
        unpack_hermite_vec4_lanes(cur_v, nh_tot, nvalid, R_lanes, rl);
        for (int lane = 0; lane < nvalid; ++lane) {
            on_ket_r(ik0 + static_cast<std::size_t>(lane), rl[lane]);
        }
    }
}

// Generalized 3-stage Ket sum-factorization (`z_k -> y_k -> x_k`) with optional
// 1st-derivative axis increment (`ket_d_ax` in `{0, 1, 2}` or `-1` for none)
// and strided multi-block output `Y[h_bra * y_row_stride + y_col_offset + cd]`.
template <class Table>
inline void contract_hermite_ket_3stage_ext(
    int lab_h,
    int lc,
    int ld,
    int ket_d_ax,
    std::size_t y_row_stride,
    std::size_t y_col_offset,
    const double* __restrict__ Ex_neg,
    const double* __restrict__ Ey_neg,
    const double* __restrict__ Ez_neg,
    const double* __restrict__ R,
    const Table& H,
    double* __restrict__ K1,
    double* __restrict__ Y) noexcept
{
    const int dx = (ket_d_ax == 0) ? 1 : 0;
    const int dy = (ket_d_ax == 1) ? 1 : 0;
    const int dz = (ket_d_ax == 2) ? 1 : 0;
    const int L_sub = lab_h + lc + ld + dx + dy + dz;
    const int nt_kx = lc + ld + 1 + dx;
    const int nt_ky = lc + ld + 1 + dy;
    const int nt_kz = lc + ld + 1 + dz;
    const int nd = ncart(ld);
    const int u_stride = L_sub + 1;
    const int tu_stride = u_stride * u_stride;
    double U_ket[Table::kMaxOrder + 1];

    for (int cz = 0; cz <= lc; ++cz) {
        const int lc_rem = lc - cz;
        for (int dz_c = 0; dz_c <= ld; ++dz_c) {
            const int ld_rem = ld - dz_c;
            const int l_xy_ket = lc_rem + ld_rem + dx + dy;
            const int vz_ket = cz + dz_c + dz;
            const double* __restrict__ ez_k = Ez_neg + (cz * (ld + 1) + dz_c) * nt_kz;

            for (int vb = 0; vb <= lab_h; ++vb) {
                const int tu_max = (lab_h - vb) + l_xy_ket;
                double* __restrict__ k1_vb = K1 + static_cast<std::size_t>(vb) * tu_stride;
                for (int T = 0; T <= tu_max; ++T) {
                    double* __restrict__ k1_row = k1_vb + T * u_stride;
                    const int u_lim = tu_max - T;
                    for (int U = 0; U <= u_lim; ++U) {
                        const short* __restrict__ idx_v = H.index[T][U] + vb;
                        double acc = ez_k[0] * R[idx_v[0]];
                        for (int vk = 1; vk <= vz_ket; ++vk) {
                            acc += ez_k[vk] * R[idx_v[vk]];
                        }
                        k1_row[U] = acc;
                    }
                }
            }

            for (int cx = lc_rem; cx >= 0; --cx) {
                const int cy = lc_rem - cx;
                const int ic = cca_cartesian_index(lc, cx, cz);
                for (int dx_c = ld_rem; dx_c >= 0; --dx_c) {
                    const int dy_c = ld_rem - dx_c;
                    const int id = cca_cartesian_index(ld, dx_c, dz_c);
                    const std::size_t col = y_col_offset + static_cast<std::size_t>(ic * nd + id);

                    const int tx_k = cx + dx_c + dx;
                    const int ty_k = cy + dy_c + dy;
                    const double* __restrict__ ex_k = Ex_neg + (cx * (ld + 1) + dx_c) * nt_kx;
                    const double* __restrict__ ey_k = Ey_neg + (cy * (ld + 1) + dy_c) * nt_ky;

                    for (int vb = 0; vb <= lab_h; ++vb) {
                        const double* __restrict__ k1_vb =
                            K1 + static_cast<std::size_t>(vb) * tu_stride;
                        const int ub_lim = lab_h - vb;
                        for (int ub = 0; ub <= ub_lim; ++ub) {
                            const int tb_lim = ub_lim - ub;
                            const int T_lim = tb_lim + tx_k;
                            for (int T = 0; T <= T_lim; ++T) {
                                const double* __restrict__ k1_u = k1_vb + T * u_stride + ub;
                                double acc = ey_k[0] * k1_u[0];
                                for (int uk = 1; uk <= ty_k; ++uk) {
                                    acc += ey_k[uk] * k1_u[uk];
                                }
                                U_ket[T] = acc;
                            }
                            const short* __restrict__ h_tb_col = &H.index[0][ub][vb];
                            for (int tb = 0; tb <= tb_lim; ++tb) {
                                const int h_bra = h_tb_col[tb * Table::kStepT];
                                double val = ex_k[0] * U_ket[tb];
                                for (int tk = 1; tk <= tx_k; ++tk) {
                                    val += ex_k[tk] * U_ket[tb + tk];
                                }
                                Y[static_cast<std::size_t>(h_bra) * y_row_stride + col] += val;
                            }
                        }
                    }
                }
            }
        }
    }
}

template <class Table>
inline void contract_hermite_ket_3stage(
    int l_bra,
    int lc,
    int ld,
    std::size_t ncd,
    const double* __restrict__ Ex_neg,
    const double* __restrict__ Ey_neg,
    const double* __restrict__ Ez_neg,
    const double* __restrict__ R,
    const Table& H,
    double* __restrict__ K1,
    double* __restrict__ Y) noexcept
{
    contract_hermite_ket_3stage_ext(
        l_bra, lc, ld, -1, ncd, 0, Ex_neg, Ey_neg, Ez_neg, R, H, K1, Y);
}

// Generalized 3-stage Bra sum-factorization (`z_b -> y_b -> x_b`) over
// contiguous `[0..row_width-1]` rows (`bra_d_ax` in `{0, 1, 2}` or `-1` for d0).
template <class Table>
inline void contract_hermite_bra_3stage_ext(
    int la,
    int lb,
    int bra_d_ax,
    std::size_t row_width,
    const double* __restrict__ Ex_bra,
    const double* __restrict__ Ey_bra,
    const double* __restrict__ Ez_bra,
    const double* __restrict__ Y,
    const Table& H,
    double* __restrict__ B1,
    double* __restrict__ u_row,
    double* __restrict__ out_buf) noexcept
{
    const int dx = (bra_d_ax == 0) ? 1 : 0;
    const int dy = (bra_d_ax == 1) ? 1 : 0;
    const int dz = (bra_d_ax == 2) ? 1 : 0;
    const int lab_b = la + lb + dx + dy + dz;
    const int nt_bx = la + lb + 1 + dx;
    const int nt_by = la + lb + 1 + dy;
    const int nt_bz = la + lb + 1 + dz;
    const int nb = ncart(lb);
    const int u_b_stride = lab_b + 1;

    for (int az = 0; az <= la; ++az) {
        const int la_rem = la - az;
        for (int bz = 0; bz <= lb; ++bz) {
            const int lb_rem = lb - bz;
            const int l_xy_bra = la_rem + lb_rem + dx + dy;
            const int vz_bra = az + bz + dz;
            const double* __restrict__ ez_b = Ez_bra + (az * (lb + 1) + bz) * nt_bz;

            for (int tb = 0; tb <= l_xy_bra; ++tb) {
                for (int ub = 0; ub <= l_xy_bra - tb; ++ub) {
                    double* __restrict__ b1_row =
                        B1 + static_cast<std::size_t>(tb * u_b_stride + ub) * row_width;
                    const short* __restrict__ idx_v = H.index[tb][ub];
                    const double c0 = ez_b[0];
                    const double* __restrict__ y0 =
                        Y + static_cast<std::size_t>(idx_v[0]) * row_width;
                    for (std::size_t w = 0; w < row_width; ++w) {
                        b1_row[w] = c0 * y0[w];
                    }
                    for (int vb = 1; vb <= vz_bra; ++vb) {
                        const double cv = ez_b[vb];
                        const double* __restrict__ yv =
                            Y + static_cast<std::size_t>(idx_v[vb]) * row_width;
                        for (std::size_t w = 0; w < row_width; ++w) {
                            b1_row[w] += cv * yv[w];
                        }
                    }
                }
            }

            for (int ax = la_rem; ax >= 0; --ax) {
                const int ay = la_rem - ax;
                const int ia = cca_cartesian_index(la, ax, az);
                for (int bx = lb_rem; bx >= 0; --bx) {
                    const int by = lb_rem - bx;
                    const int ib_c = cca_cartesian_index(lb, bx, bz);
                    const std::size_t ab = static_cast<std::size_t>(ia * nb + ib_c);
                    double* __restrict__ dst_row = out_buf + ab * row_width;

                    const int tx_b = ax + bx + dx;
                    const int ty_b = ay + by + dy;
                    const double* __restrict__ ex_b = Ex_bra + (ax * (lb + 1) + bx) * nt_bx;
                    const double* __restrict__ ey_b = Ey_bra + (ay * (lb + 1) + by) * nt_by;

                    for (int tb = 0; tb <= tx_b; ++tb) {
                        const double cx = ex_b[tb];
                        if (cx == 0.0) continue;
                        const double* __restrict__ b1_u0 =
                            B1 + static_cast<std::size_t>(tb * u_b_stride) * row_width;
                        if (ty_b == 0) {
                            const double cxy = cx * ey_b[0];
                            for (std::size_t w = 0; w < row_width; ++w) {
                                dst_row[w] += cxy * b1_u0[w];
                            }
                        } else {
                            const double cy0 = ey_b[0];
                            for (std::size_t w = 0; w < row_width; ++w) {
                                u_row[w] = cy0 * b1_u0[w];
                            }
                            for (int ub = 1; ub <= ty_b; ++ub) {
                                const double cy = ey_b[ub];
                                const double* __restrict__ b1_u =
                                    B1 + static_cast<std::size_t>(tb * u_b_stride + ub) * row_width;
                                for (std::size_t w = 0; w < row_width; ++w) {
                                    u_row[w] += cy * b1_u[w];
                                }
                            }
                            for (std::size_t w = 0; w < row_width; ++w) {
                                dst_row[w] += cx * u_row[w];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Single-column (`ncd == 1`) stack-only 3-stage bra Hermite contraction for
// `(a, b | s, s)` derivatives with arbitrary per-axis derivative shifts `(dx, dy, dz)`.
template <class Table>
inline void contract_hermite_bra_1col(
    int la, int lb,
    int dx, int dy, int dz,
    const double* __restrict__ Ex, int nt_x,
    const double* __restrict__ Ey, int nt_y,
    const double* __restrict__ Ez, int nt_z,
    const double* __restrict__ R,
    const Table& H,
    double* __restrict__ dst_ab) noexcept
{
    const int nb_cart = ncart(lb);
    double B1[Table::kMaxOrder + 1][Table::kMaxOrder + 1];
    for (int az = 0; az <= la; ++az) {
        const int la_rem = la - az;
        for (int bz = 0; bz <= lb; ++bz) {
            const int lb_rem = lb - bz;
            const int l_xy = la_rem + lb_rem + dx + dy;
            const int vz_max = az + bz + dz;
            const double* __restrict__ ez = Ez + (az * (lb + 1) + bz) * nt_z;
            for (int t = 0; t <= l_xy; ++t) {
                for (int u = 0; u <= l_xy - t; ++u) {
                    const short* __restrict__ idx_v = H.index[t][u];
                    double s = ez[0] * R[idx_v[0]];
                    for (int v = 1; v <= vz_max; ++v) s += ez[v] * R[idx_v[v]];
                    B1[t][u] = s;
                }
            }
            for (int ax_p = la_rem; ax_p >= 0; --ax_p) {
                const int ay_p = la_rem - ax_p;
                const int ia = cca_cartesian_index(la, ax_p, az);
                for (int bx_p = lb_rem; bx_p >= 0; --bx_p) {
                    const int by_p = lb_rem - bx_p;
                    const int ib = cca_cartesian_index(lb, bx_p, bz);
                    const int tx_max = ax_p + bx_p + dx;
                    const int ty_max = ay_p + by_p + dy;
                    const double* __restrict__ ex = Ex + (ax_p * (lb + 1) + bx_p) * nt_x;
                    const double* __restrict__ ey = Ey + (ay_p * (lb + 1) + by_p) * nt_y;
                    double val = 0.0;
                    for (int t = 0; t <= tx_max; ++t) {
                        double su = ey[0] * B1[t][0];
                        for (int u = 1; u <= ty_max; ++u) su += ey[u] * B1[t][u];
                        val += ex[t] * su;
                    }
                    dst_ab[ia * nb_cart + ib] += val;
                }
            }
        }
    }
}

}  // namespace libaoint::engine
