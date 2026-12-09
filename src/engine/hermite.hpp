// SPDX-License-Identifier: Apache-2.0

#pragma once

// Unified 3D compact tetrahedral Hermite recurrence tables, scalar/SIMD R_tuv
// evaluation, primitive-pair E-coefficient expansion, and 3-stage ket
// sum-factorization shared across `md_1e.cpp`, `df_2center.cpp`, and
// `md_general.cpp`.

#include "engine_types.hpp"
#include "simd.hpp"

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
// from `G[m] = R^m_000` (`0 <= m <= L`) using two ping-pong buffers `buf_a` and
// `buf_b`.  Works identically for `double`, `Vec4d`, and `Vec8d`.
template <class Value, class Table>
inline Value* eval_tetrahedral_hermite_r(
    int L,
    const Table& H,
    const Value* __restrict__ G,
    const Value* __restrict__ PQ,
    Value* __restrict__ buf_a,
    Value* __restrict__ buf_b) noexcept
{
    Value* cur = buf_a;
    Value* nxt = buf_b;
    cur[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = G[m];
        const int n = num_tetrahedral_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const auto p = static_cast<std::size_t>(h);
            nxt[h] = PQ[H.axis[p]] * cur[H.lower1[p]] + Value(H.coef[p]) * cur[H.lower2[p]];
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
// bra use) and ket-signed `(-1)^t E[axis][i][j][t]` (`E_neg`), shared by
// `md_general.cpp` and 3-centre `df_2center.cpp`.
struct HermitePairExpansion {
    int l1 = 0;
    int l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size = 0;  // (l1 + 1) * (l2 + 1) * (l1 + l2 + 1)
    std::vector<double> p, inv_p, coef;
    std::vector<double> centre;  // 3 per pair
    std::vector<double> E;       // populated when keep_unsigned_e == true
    std::vector<double> E_neg;   // 3 * axis_size per pair, with (-1)^t factor

    const double* e(std::size_t pair, int axis) const noexcept
    {
        return E.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
    }
    const double* e_neg(std::size_t pair, int axis) const noexcept
    {
        return E_neg.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
    }
};

inline void build_hermite_pair_expansion(
    const md_eri::Shell& s1,
    const md_eri::Shell& s2,
    double precision,
    bool keep_unsigned_e,
    bool reject_zero_exp_sum,
    HermitePairExpansion& out)
{
    const int l1 = s1.l;
    const int l2 = s2.l;
    const int nt = l1 + l2 + 1;
    out.l1 = l1;
    out.l2 = l2;
    out.axis_size = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt);
    out.npair = 0;
    out.p.clear();
    out.inv_p.clear();
    out.coef.clear();
    out.centre.clear();
    out.E.clear();
    out.E_neg.clear();

    const std::array<double, 3> AB{
        s1.center[0] - s2.center[0],
        s1.center[1] - s2.center[1],
        s1.center[2] - s2.center[2],
    };
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    auto at = [l2, nt](int i, int j, int t) noexcept {
        return static_cast<std::size_t>((i * (l2 + 1) + j) * nt + t);
    };
    double E_stk[(kGeneralMaxL + 1) * (kGeneralMaxL + 1) * (2 * kGeneralMaxL + 1)];

    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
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
            const double inv_p = 1.0 / p;
            const double mu = pa.exponent * pb.exponent * inv_p;
            const double c12 = ca * cb;
            const double exp_ab = (AB2 == 0.0) ? 1.0 : fast_exp_scalar(-mu * AB2);
            if (std::abs(c12) * exp_ab < precision) continue;

            const std::size_t base = out.E_neg.size();
            if (keep_unsigned_e) out.E.resize(base + 3 * out.axis_size, 0.0);
            out.E_neg.resize(base + 3 * out.axis_size, 0.0);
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

                double* __restrict__ E_dst =
                    keep_unsigned_e ? (out.E.data() + base + x * out.axis_size) : E_stk;
                E_dst[at(0, 0, 0)] =
                    (AB[x] == 0.0) ? 1.0 : fast_exp_scalar(-mu * AB[x] * AB[x]);
                for (int i = 0; i < l1; ++i) {
                    for (int t = 0; t <= i + 1; ++t) {
                        double v = 0.0;
                        if (t > 0) v += inv2p * E_dst[at(i, 0, t - 1)];
                        if (t <= i) v += PA * E_dst[at(i, 0, t)];
                        if (t + 1 <= i) v += (t + 1) * E_dst[at(i, 0, t + 1)];
                        E_dst[at(i + 1, 0, t)] = v;
                    }
                }
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j < l2; ++j) {
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = 0.0;
                            if (t > 0) v += inv2p * E_dst[at(i, j, t - 1)];
                            if (t <= i + j) v += PB * E_dst[at(i, j, t)];
                            if (t + 1 <= i + j) v += (t + 1) * E_dst[at(i, j, t + 1)];
                            E_dst[at(i, j + 1, t)] = v;
                        }
                    }
                }
                double* __restrict__ En = out.E_neg.data() + base + x * out.axis_size;
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j <= l2; ++j) {
                        for (int t = 0; t <= i + j; ++t) {
                            const std::size_t idx = at(i, j, t);
                            const double v = E_dst[idx];
                            En[idx] = ((t & 1) != 0) ? -v : v;
                        }
                    }
                }
            }
            ++out.npair;
        }
    }
}

// 3-stage Ket sum-factorization (`z_k -> y_k -> x_k`):
// Accumulates one primitive pair's compact tetrahedral `R[0..nh_tot-1]` into
// `Y[nh_bra x ncd]`.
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
    const int L = l_bra + lc + ld;
    const int nt_k = lc + ld + 1;
    const int nd = ncart(ld);
    const int u_stride = L + 1;
    const int tu_stride = u_stride * u_stride;
    double U_ket[Table::kMaxOrder + 1];

    for (int cz = 0; cz <= lc; ++cz) {
        const int lc_rem = lc - cz;
        for (int dz = 0; dz <= ld; ++dz) {
            const int ld_rem = ld - dz;
            const int l_xy_ket = lc_rem + ld_rem;
            const int vz_ket = cz + dz;
            const double* __restrict__ ez_k = Ez_neg + (cz * (ld + 1) + dz) * nt_k;

            for (int vb = 0; vb <= l_bra; ++vb) {
                const int tu_max = (l_bra - vb) + l_xy_ket;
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
                for (int dx = ld_rem; dx >= 0; --dx) {
                    const int dy = ld_rem - dx;
                    const int id = cca_cartesian_index(ld, dx, dz);
                    const std::size_t cd = static_cast<std::size_t>(ic * nd + id);

                    const int tx_k = cx + dx;
                    const int ty_k = cy + dy;
                    const double* __restrict__ ex_k = Ex_neg + (cx * (ld + 1) + dx) * nt_k;
                    const double* __restrict__ ey_k = Ey_neg + (cy * (ld + 1) + dy) * nt_k;

                    for (int vb = 0; vb <= l_bra; ++vb) {
                        const double* __restrict__ k1_vb =
                            K1 + static_cast<std::size_t>(vb) * tu_stride;
                        const int ub_lim = l_bra - vb;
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
                                Y[static_cast<std::size_t>(h_bra) * ncd + cd] += val;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::engine
