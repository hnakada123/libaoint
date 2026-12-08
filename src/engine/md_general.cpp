// SPDX-License-Identifier: Apache-2.0
//
// General-kernel two-electron shell-quartet evaluation by the McMurchie-Davidson
// scheme with compact tetrahedral Hermite recurrence, 4-ket-pair AVX2 SIMD core
// integrals, and 3-stage sum-factorization (plus 1D-factorized Gaussian overlap
// for KernelKind::delta).
// Kernel-specific core integrals G_n(rho, T) live in two_body_core.{hpp,cpp}.

#include "md_general.hpp"
#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "simd.hpp"
#include "simd512.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kMaxGenL = 4 * kGeneralMaxL + 2;  // 34 (covers d0/d1/d2 up to kGeneralMaxL)

constexpr int num_gen_hermite(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

constexpr int kMaxGenHermite = num_gen_hermite(kMaxGenL);  // 6545

struct GenHermiteTables {
    std::array<short, kMaxGenHermite> lower1{};
    std::array<short, kMaxGenHermite> lower2{};
    std::array<unsigned char, kMaxGenHermite> axis{};
    std::array<double, kMaxGenHermite> coef{};
    short index[kMaxGenL + 1][kMaxGenL + 1][kMaxGenL + 1]{};
};

const GenHermiteTables& gen_hermite_tables()
{
    static const GenHermiteTables tables = [] {
        GenHermiteTables h{};
        int pos = 0;
        for (int order = 0; order <= kMaxGenL; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    h.index[t][u][order - t - u] = static_cast<short>(pos++);
                }
            }
        }
        for (int order = 1; order <= kMaxGenL; ++order) {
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

inline constexpr int cca_cart_index(int l, int lx, int lz) noexcept
{
    const int r = l - lx;
    return (r * (r + 1)) / 2 + lz;
}

// The primitive pairs of two shells: exponent sum, centre, coefficient and
// the Hermite expansion coefficients E[axis][i][j][t] (and ket-signed
// (-1)^t E[axis][i][j][t]) of each.
struct PairExpansion {
    int l1 = 0, l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size = 0;  // (l1 + 1) (l2 + 1) (l1 + l2 + 1)
    std::vector<double> p, inv_p, coef;
    std::vector<double> centre;  // 3 per pair
    std::vector<double> E;       // 3 * axis_size per pair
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

void build_pair_expansion(const md_eri::Shell& s1, const md_eri::Shell& s2, double precision,
                          PairExpansion& out)
{
    const int l1 = s1.l, l2 = s2.l;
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

    const std::array<double, 3> AB{s1.center[0] - s2.center[0], s1.center[1] - s2.center[1],
                                   s1.center[2] - s2.center[2]};
    const double AB2 = AB[0] * AB[0] + AB[1] * AB[1] + AB[2] * AB[2];
    auto at = [l2, nt](int i, int j, int t) {
        return static_cast<std::size_t>((i * (l2 + 1) + j) * nt + t);
    };
    for (const auto& pa : s1.primitives) {
        const double ca = pa.coefficient;
        for (const auto& pb : s2.primitives) {
            const double cb = pb.coefficient;
            const double p = pa.exponent + pb.exponent;
            if (!(p > 0.0)) {
                throw std::invalid_argument(
                    "libaoint: two unit shells cannot form a charge distribution");
            }
            const double inv_p = 1.0 / p;
            const double mu = pa.exponent * pb.exponent * inv_p;
            const double c12 = ca * cb;
            const double exp_ab = (AB2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-mu * AB2);
            if (std::abs(c12) * exp_ab < precision) continue;

            const std::size_t base = out.E.size();
            out.E.resize(base + 3 * out.axis_size, 0.0);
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
                double* __restrict__ E = out.E.data() + base + x * out.axis_size;
                double* __restrict__ En = out.E_neg.data() + base + x * out.axis_size;
                E[at(0, 0, 0)] =
                    (AB[x] == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-mu * AB[x] * AB[x]);
                for (int i = 0; i < l1; ++i) {
                    for (int t = 0; t <= i + 1; ++t) {
                        double v = 0.0;
                        if (t > 0) v += inv2p * E[at(i, 0, t - 1)];
                        if (t <= i) v += PA * E[at(i, 0, t)];
                        if (t + 1 <= i) v += (t + 1) * E[at(i, 0, t + 1)];
                        E[at(i + 1, 0, t)] = v;
                    }
                }
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j < l2; ++j) {
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = 0.0;
                            if (t > 0) v += inv2p * E[at(i, j, t - 1)];
                            if (t <= i + j) v += PB * E[at(i, j, t)];
                            if (t + 1 <= i + j) v += (t + 1) * E[at(i, j, t + 1)];
                            E[at(i, j + 1, t)] = v;
                        }
                    }
                }
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j <= l2; ++j) {
                        for (int t = 0; t <= i + j; ++t) {
                            const std::size_t idx = at(i, j, t);
                            En[idx] = ((t & 1) != 0) ? -E[idx] : E[idx];
                        }
                    }
                }
            }
            ++out.npair;
        }
    }
}

struct PrimPair4c {
    double zeta;
    double scale;
    double P[3];
};

struct PairExpansionDeriv1 {
    int l1 = 0, l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size0 = 0;  // (l1 + 1) * (l2 + 1) * (l1 + l2 + 1)
    std::size_t axis_size1 = 0;  // (l1 + 1) * (l2 + 1) * (l1 + l2 + 2)
    std::vector<double> p, inv_p, coef;
    std::vector<double> centre;
    std::vector<double> E0, E0_neg;
    std::array<std::vector<double>, 2> Ed, Ed_neg;

    const double* e0(std::size_t pair, int axis) const noexcept
    {
        return E0.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size0;
    }
    const double* e0_neg(std::size_t pair, int axis) const noexcept
    {
        return E0_neg.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size0;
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

struct QuartetScratch {
    PairExpansion bra, ket;
    PairExpansionDeriv1 d1_ab, d1_cd;
    std::vector<double> G, R, Rnext, Y, Y_ket, K1, B1, u_row, block;
    std::vector<double> xl_bra, xl_ket, d1_swap_out;
    std::vector<Vec4d> R_v, Rnext_v;
    std::array<std::vector<double>, 4> R_lanes;
    std::vector<PrimPair4c> delta_bra, delta_ket;
    double delta_I_ax[3][kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
};

QuartetScratch& quartet_scratch()
{
    static thread_local QuartetScratch s;
    return s;
}

void apply_quartet_component_corrections(int la, int lb, int lc, int ld, double* out)
{
    if (la < 2 && lb < 2 && lc < 2 && ld < 2) return;
    const double* na_p = cartesian_component_corrections(la);
    const double* nb_p = cartesian_component_corrections(lb);
    const double* nc_p = cartesian_component_corrections(lc);
    const double* nd_p = cartesian_component_corrections(ld);
    const int na = ncart(la), nb = ncart(lb), nc = ncart(lc), nd = ncart(ld);
    std::size_t idx = 0;
    for (int i = 0; i < na; ++i) {
        const double ca = na_p[i];
        for (int j = 0; j < nb; ++j) {
            const double nij = ca * nb_p[j];
            for (int k = 0; k < nc; ++k) {
                const double nijk = nij * nc_p[k];
                for (int l = 0; l < nd; ++l) out[idx++] *= nijk * nd_p[l];
            }
        }
    }
}

// 3-stage Ket sum-factorization (z_k -> y_k -> x_k):
// Accumulates one primitive pair's tetrahedral R[0..nh_tot-1] into Y[nh_bra x ncd].
inline void contract_ket_3stage(
    int lab, int lc, int ld, std::size_t ncd,
    const double* __restrict__ Ex_neg,
    const double* __restrict__ Ey_neg,
    const double* __restrict__ Ez_neg,
    const double* __restrict__ R,
    const GenHermiteTables& H,
    double* __restrict__ K1,
    double* __restrict__ Y) noexcept
{
    const int L = lab + lc + ld;
    const int nt_k = lc + ld + 1;
    const int nd = ncart(ld);
    const int u_stride = L + 1;
    const int tu_stride = u_stride * u_stride;

    double U_ket[kMaxGenL + 1];

    for (int cz = 0; cz <= lc; ++cz) {
        const int lc_rem = lc - cz;
        for (int dz = 0; dz <= ld; ++dz) {
            const int ld_rem = ld - dz;
            const int l_xy_ket = lc_rem + ld_rem;
            const int vz_ket = cz + dz;
            const double* __restrict__ ez_k = Ez_neg + (cz * (ld + 1) + dz) * nt_k;

            // Stage 1: contract v_k for this (cz, dz) slice into L1-resident K1[vb, T, U]
            for (int vb = 0; vb <= lab; ++vb) {
                const int tu_max = (lab - vb) + l_xy_ket;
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

            // Stages 2 & 3: contract u_k then t_k for all (cx, cy) and (dx, dy) in this slice
            for (int cx = lc_rem; cx >= 0; --cx) {
                const int cy = lc_rem - cx;
                const int ic = cca_cart_index(lc, cx, cz);
                for (int dx = ld_rem; dx >= 0; --dx) {
                    const int dy = ld_rem - dx;
                    const int id = cca_cart_index(ld, dx, dz);
                    const std::size_t cd = static_cast<std::size_t>(ic * nd + id);

                    const int tx_k = cx + dx;
                    const int ty_k = cy + dy;
                    const double* __restrict__ ex_k = Ex_neg + (cx * (ld + 1) + dx) * nt_k;
                    const double* __restrict__ ey_k = Ey_neg + (cy * (ld + 1) + dy) * nt_k;

                    for (int vb = 0; vb <= lab; ++vb) {
                        const double* __restrict__ k1_vb =
                            K1 + static_cast<std::size_t>(vb) * tu_stride;
                        const int ub_lim = lab - vb;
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
                            constexpr int kStepT = (kMaxGenL + 1) * (kMaxGenL + 1);
                            for (int tb = 0; tb <= tb_lim; ++tb) {
                                const int h_bra = h_tb_col[tb * kStepT];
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

void accumulate_quartet(const TwoBodyKernel& kernel, const PairExpansion& bra,
                        const PairExpansion& ket, QuartetScratch& scr, double* out)
{
    const int la = bra.l1, lb = bra.l2;
    const int lc = ket.l1, ld = ket.l2;
    const int lab = la + lb;
    const int lcd = lc + ld;
    const int L = lab + lcd;
    const int nb = ncart(lb);
    const std::size_t ncd = static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));

    const GenHermiteTables& H = gen_hermite_tables();
    const int nh_bra = num_gen_hermite(lab);
    const int nh_tot = num_gen_hermite(L);

    const std::size_t y_size = static_cast<std::size_t>(nh_bra) * ncd;
    if (scr.Y.size() < y_size) scr.Y.resize(y_size);

    const std::size_t k1_size =
        static_cast<std::size_t>(lab + 1) * (L + 1) * (L + 1);
    if (scr.K1.size() < k1_size) scr.K1.resize(k1_size);

    const int u_b_stride = lab + 1;
    const std::size_t b1_size =
        static_cast<std::size_t>(u_b_stride * u_b_stride) * ncd;
    if (scr.B1.size() < b1_size) scr.B1.resize(b1_size);
    if (scr.u_row.size() < ncd) scr.u_row.resize(ncd);

    if (scr.R.size() < static_cast<std::size_t>(nh_tot)) {
        scr.R.resize(static_cast<std::size_t>(nh_tot));
        scr.Rnext.resize(static_cast<std::size_t>(nh_tot));
    }
    if (ket.npair >= 2) {
        const auto nht = static_cast<std::size_t>(nh_tot);
        if (scr.R_v.size() < nht) {
            scr.R_v.resize(nht);
            scr.Rnext_v.resize(nht);
            for (int l = 0; l < 4; ++l) scr.R_lanes[static_cast<std::size_t>(l)].resize(nht);
        }
    }

    const int nt_b = lab + 1;
    double G_stk[kMaxGenL + 1];
    Vec4d G_v_stk[kMaxGenL + 1];

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        std::memset(scr.Y.data(), 0, y_size * sizeof(double));
        const double p = bra.p[ib];
        const double inv_p = bra.inv_p[ib];
        const double bcoef = bra.coef[ib];
        const double P0 = bra.centre[3 * ib];
        const double P1 = bra.centre[3 * ib + 1];
        const double P2 = bra.centre[3 * ib + 2];

        if (ket.npair == 1) {
            const double q = ket.p[0];
            const double inv_pq = 1.0 / (p + q);
            const double rho = p * q * inv_pq;
            const double PQ[3] = {
                P0 - ket.centre[0],
                P1 - ket.centre[1],
                P2 - ket.centre[2],
            };
            const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
            kernel_core_integrals(kernel, rho, T, L, G_stk);
            double scale =
                kTwoPi52 * inv_p * ket.inv_p[0] * std::sqrt(inv_pq) * bcoef * ket.coef[0];
            const double neg2r = -2.0 * rho;
            for (int n = 0; n <= L; ++n) {
                G_stk[n] *= scale;
                scale *= neg2r;
            }

            double* cur = scr.R.data();
            double* nxt = scr.Rnext.data();
            cur[0] = G_stk[L];
            for (int m = L - 1; m >= 0; --m) {
                nxt[0] = G_stk[m];
                const int nh_m = num_gen_hermite(L - m);
                for (int h = 1; h < nh_m; ++h) {
                    const auto hi = static_cast<std::size_t>(h);
                    nxt[h] = PQ[H.axis[hi]] * cur[H.lower1[hi]] + H.coef[hi] * cur[H.lower2[hi]];
                }
                std::swap(cur, nxt);
            }

            contract_ket_3stage(
                lab, lc, ld, ncd,
                ket.e_neg(0, 0), ket.e_neg(0, 1), ket.e_neg(0, 2),
                cur, H, scr.K1.data(), scr.Y.data());
        } else {
            for (std::size_t ik0 = 0; ik0 < ket.npair; ik0 += 4) {
                const int nvalid = static_cast<int>(std::min<std::size_t>(4, ket.npair - ik0));
                alignas(32) double rho_arr[4];
                alignas(32) double T_arr[4];
                alignas(32) double scale_arr[4];
                alignas(32) double pq_arr[3][4];

                for (int lane = 0; lane < 4; ++lane) {
                    const std::size_t ik = ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0);
                    const double q = ket.p[ik];
                    const double inv_pq = 1.0 / (p + q);
                    const double rho = p * q * inv_pq;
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
                            ? (kTwoPi52 * inv_p * ket.inv_p[ik] * std::sqrt(inv_pq) *
                               bcoef * ket.coef[ik])
                            : 0.0;
                }

                const Vec4d rho_v = Vec4d::load(rho_arr);
                const Vec4d T_v = Vec4d::load(T_arr);
                kernel_core_integrals_phmd4(kernel, rho_v, T_v, L, G_v_stk);

                Vec4d fac_v = Vec4d::load(scale_arr);
                const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
                for (int n = 0; n <= L; ++n) {
                    G_v_stk[n] *= fac_v;
                    fac_v *= neg2r_v;
                }

                const Vec4d pq_v[3] = {
                    Vec4d::load(pq_arr[0]),
                    Vec4d::load(pq_arr[1]),
                    Vec4d::load(pq_arr[2]),
                };
                Vec4d* cur_v = scr.R_v.data();
                Vec4d* nxt_v = scr.Rnext_v.data();
                cur_v[0] = G_v_stk[L];
                for (int m = L - 1; m >= 0; --m) {
                    nxt_v[0] = G_v_stk[m];
                    const int nh_m = num_gen_hermite(L - m);
                    for (int h = 1; h < nh_m; ++h) {
                        const auto hi = static_cast<std::size_t>(h);
                        nxt_v[h] = pq_v[H.axis[hi]] * cur_v[H.lower1[hi]] +
                                   Vec4d(H.coef[hi]) * cur_v[H.lower2[hi]];
                    }
                    std::swap(cur_v, nxt_v);
                }

                double* rl[4] = {
                    scr.R_lanes[0].data(), scr.R_lanes[1].data(),
                    scr.R_lanes[2].data(), scr.R_lanes[3].data(),
                };
                for (int h = 0; h < nh_tot; ++h) {
                    alignas(32) double tmp[4];
                    cur_v[h].store(tmp);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        rl[lane][h] = tmp[lane];
                    }
                }

                for (int lane = 0; lane < nvalid; ++lane) {
                    const std::size_t ik = ik0 + static_cast<std::size_t>(lane);
                    contract_ket_3stage(
                        lab, lc, ld, ncd,
                        ket.e_neg(ik, 0), ket.e_neg(ik, 1), ket.e_neg(ik, 2),
                        rl[lane], H, scr.K1.data(), scr.Y.data());
                }
            }
        }

        // 3-stage Bra sum-factorization (z_b -> y_b -> x_b) over contiguous [0..ncd-1] rows.
        const double* __restrict__ Ex_bra = bra.e(ib, 0);
        const double* __restrict__ Ey_bra = bra.e(ib, 1);
        const double* __restrict__ Ez_bra = bra.e(ib, 2);
        const double* __restrict__ Y = scr.Y.data();
        double* __restrict__ B1 = scr.B1.data();
        double* __restrict__ u_row = scr.u_row.data();

        for (int az = 0; az <= la; ++az) {
            const int la_rem = la - az;
            for (int bz = 0; bz <= lb; ++bz) {
                const int lb_rem = lb - bz;
                const int l_xy_bra = la_rem + lb_rem;
                const int vz_bra = az + bz;
                const double* __restrict__ ez_b = Ez_bra + (az * (lb + 1) + bz) * nt_b;

                for (int tb = 0; tb <= l_xy_bra; ++tb) {
                    for (int ub = 0; ub <= l_xy_bra - tb; ++ub) {
                        double* __restrict__ b1_row =
                            B1 + static_cast<std::size_t>(tb * u_b_stride + ub) * ncd;
                        const short* __restrict__ idx_v = H.index[tb][ub];
                        const double c0 = ez_b[0];
                        const double* __restrict__ y0 =
                            Y + static_cast<std::size_t>(idx_v[0]) * ncd;
                        for (std::size_t cd = 0; cd < ncd; ++cd) {
                            b1_row[cd] = c0 * y0[cd];
                        }
                        for (int vb = 1; vb <= vz_bra; ++vb) {
                            const double cv = ez_b[vb];
                            const double* __restrict__ yv =
                                Y + static_cast<std::size_t>(idx_v[vb]) * ncd;
                            for (std::size_t cd = 0; cd < ncd; ++cd) {
                                b1_row[cd] += cv * yv[cd];
                            }
                        }
                    }
                }

                for (int ax = la_rem; ax >= 0; --ax) {
                    const int ay = la_rem - ax;
                    const int ia = cca_cart_index(la, ax, az);
                    for (int bx = lb_rem; bx >= 0; --bx) {
                        const int by = lb_rem - bx;
                        const int ib_c = cca_cart_index(lb, bx, bz);
                        const std::size_t ab = static_cast<std::size_t>(ia * nb + ib_c);
                        double* __restrict__ dst_row = out + ab * ncd;

                        const int tx_b = ax + bx;
                        const int ty_b = ay + by;
                        const double* __restrict__ ex_b = Ex_bra + (ax * (lb + 1) + bx) * nt_b;
                        const double* __restrict__ ey_b = Ey_bra + (ay * (lb + 1) + by) * nt_b;

                        for (int tb = 0; tb <= tx_b; ++tb) {
                            const double cx = ex_b[tb];
                            if (cx == 0.0) continue;
                            const double* __restrict__ b1_u0 =
                                B1 + static_cast<std::size_t>(tb * u_b_stride) * ncd;
                            if (ty_b == 0) {
                                const double cxy = cx * ey_b[0];
                                for (std::size_t cd = 0; cd < ncd; ++cd) {
                                    dst_row[cd] += cxy * b1_u0[cd];
                                }
                            } else {
                                const double cy0 = ey_b[0];
                                for (std::size_t cd = 0; cd < ncd; ++cd) {
                                    u_row[cd] = cy0 * b1_u0[cd];
                                }
                                for (int ub = 1; ub <= ty_b; ++ub) {
                                    const double cy = ey_b[ub];
                                    const double* __restrict__ b1_u =
                                        B1 + static_cast<std::size_t>(tb * u_b_stride + ub) * ncd;
                                    for (std::size_t cd = 0; cd < ncd; ++cd) {
                                        u_row[cd] += cy * b1_u[cd];
                                    }
                                }
                                for (std::size_t cd = 0; cd < ncd; ++cd) {
                                    dst_row[cd] += cx * u_row[cd];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Exact 1D-factorized 4-centre Gaussian overlap for KernelKind::delta:
//   (ab|delta(r12)|cd) = int phi_a(r) phi_b(r) phi_c(r) phi_d(r) d^3r.
void compute_quartet_delta_1d(double delta_coef, double precision,
                              const md_eri::Shell& a, const md_eri::Shell& b,
                              const md_eri::Shell& c, const md_eri::Shell& d,
                              double* __restrict__ out)
{
    const auto& ca = md_eri::cartesian_components(a.l);
    const auto& cb = md_eri::cartesian_components(b.l);
    const auto& cc = md_eri::cartesian_components(c.l);
    const auto& cd = md_eri::cartesian_components(d.l);
    const std::size_t na = ca.size(), nb = cb.size(), nc = cc.size(), nd = cd.size();
    const std::size_t n_total = na * nb * nc * nd;
    std::fill(out, out + n_total, 0.0);
    if (delta_coef == 0.0) return;

    QuartetScratch& scr = quartet_scratch();
    auto& bra_list = scr.delta_bra;
    auto& ket_list = scr.delta_ket;
    auto build_pairs = [precision](const md_eri::Shell& s1, const md_eri::Shell& s2,
                                   std::vector<PrimPair4c>& dst) {
        dst.clear();
        const double dx = s1.center[0] - s2.center[0];
        const double dy = s1.center[1] - s2.center[1];
        const double dz = s1.center[2] - s2.center[2];
        const double ab2 = dx * dx + dy * dy + dz * dz;
        for (const auto& p1 : s1.primitives) {
            for (const auto& p2 : s2.primitives) {
                const double p = p1.exponent + p2.exponent;
                if (!(p > 0.0)) {
                    throw std::invalid_argument(
                        "libaoint: two unit shells cannot form a charge distribution");
                }
                const double inv_p = 1.0 / p;
                const double mu = p1.exponent * p2.exponent * inv_p;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-mu * ab2);
                const double c12 = p1.coefficient * p2.coefficient;
                if (std::abs(c12) * exp_ab < precision) continue;
                PrimPair4c pp{};
                pp.zeta = p;
                pp.scale = c12 * exp_ab;
                for (int k = 0; k < 3; ++k) {
                    const auto ks = static_cast<std::size_t>(k);
                    pp.P[k] = (p1.exponent * s1.center[ks] + p2.exponent * s2.center[ks]) * inv_p;
                }
                dst.push_back(pp);
            }
        }
    };
    build_pairs(a, b, bra_list);
    build_pairs(c, d, ket_list);
    if (bra_list.empty() || ket_list.empty()) return;

    const int la = a.l, lb = b.l, lc = c.l, ld = d.l;
    const int L = la + lb + lc + ld;
    constexpr int kD = kGeneralMaxL + 1;
    constexpr int kMaxM = 4 * kGeneralMaxL + 1;
    auto& I_ax = scr.delta_I_ax;

    auto build_axis_1d = [&](int ax, double seed, double half_inv_g, double W) {
        double M[kMaxM]{};
        M[0] = seed;
        for (int m = 2; m <= L; m += 2) {
            M[m] = static_cast<double>(m - 1) * half_inv_g * M[m - 2];
        }
        const auto axs = static_cast<std::size_t>(ax);
        const double d0 = W - a.center[axs];
        const double d1 = W - b.center[axs];
        const double d2 = W - c.center[axs];
        const double d3 = W - d.center[axs];

        double T1[kD][kMaxM];
        for (int m = 0; m <= L; ++m) T1[0][m] = M[m];
        for (int i0 = 1; i0 <= la; ++i0) {
            for (int m = 0; m <= L - i0; ++m) {
                T1[i0][m] = T1[i0 - 1][m + 1] + d0 * T1[i0 - 1][m];
            }
        }
        const int l_bcd = lb + lc + ld;
        double T2[kD][kMaxM];
        double T3[kD][kMaxM];
        double T4[kMaxM];
        for (int i0 = 0; i0 <= la; ++i0) {
            for (int m = 0; m <= l_bcd; ++m) T2[0][m] = T1[i0][m];
            for (int i1 = 1; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_bcd - i1; ++m) {
                    T2[i1][m] = T2[i1 - 1][m + 1] + d1 * T2[i1 - 1][m];
                }
            }
            const int l_cd = lc + ld;
            for (int i1 = 0; i1 <= lb; ++i1) {
                for (int m = 0; m <= l_cd; ++m) T3[0][m] = T2[i1][m];
                for (int i2 = 1; i2 <= lc; ++i2) {
                    for (int m = 0; m <= l_cd - i2; ++m) {
                        T3[i2][m] = T3[i2 - 1][m + 1] + d2 * T3[i2 - 1][m];
                    }
                }
                for (int i2 = 0; i2 <= lc; ++i2) {
                    for (int m = 0; m <= ld; ++m) T4[m] = T3[i2][m];
                    I_ax[ax][i0][i1][i2][0] = T4[0];
                    for (int i3 = 1; i3 <= ld; ++i3) {
                        for (int m = 0; m <= ld - i3; ++m) {
                            T4[m] = T4[m + 1] + d3 * T4[m];
                        }
                        I_ax[ax][i0][i1][i2][i3] = T4[0];
                    }
                }
            }
        }
    };

    for (const auto& bp : bra_list) {
        for (const auto& kp : ket_list) {
            const double gamma = bp.zeta + kp.zeta;
            const double inv_g = 1.0 / gamma;
            const double rho = bp.zeta * kp.zeta * inv_g;
            const double pq0 = bp.P[0] - kp.P[0];
            const double pq1 = bp.P[1] - kp.P[1];
            const double pq2 = bp.P[2] - kp.P[2];
            const double T = rho * (pq0 * pq0 + pq1 * pq1 + pq2 * pq2);
            if (T > 90.0) continue;
            const double ratio = std::numbers::pi * inv_g;
            const double pref =
                delta_coef * bp.scale * kp.scale * detail_simd512::simd_exp_scalar(-T) *
                ratio * std::sqrt(ratio);
            const double half_inv_g = 0.5 * inv_g;
            build_axis_1d(0, 1.0, half_inv_g, (bp.zeta * bp.P[0] + kp.zeta * kp.P[0]) * inv_g);
            build_axis_1d(1, 1.0, half_inv_g, (bp.zeta * bp.P[1] + kp.zeta * kp.P[1]) * inv_g);
            build_axis_1d(2, pref, half_inv_g, (bp.zeta * bp.P[2] + kp.zeta * kp.P[2]) * inv_g);

            std::size_t dst_idx = 0;
            for (std::size_t i = 0; i < na; ++i) {
                const auto& fai = ca[i];
                for (std::size_t j = 0; j < nb; ++j) {
                    const auto& fbj = cb[j];
                    const auto& ix_ab = I_ax[0][fai.lx][fbj.lx];
                    const auto& iy_ab = I_ax[1][fai.ly][fbj.ly];
                    const auto& iz_ab = I_ax[2][fai.lz][fbj.lz];
                    for (std::size_t k = 0; k < nc; ++k) {
                        const auto& fck = cc[k];
                        const double* ix_abc = ix_ab[fck.lx];
                        const double* iy_abc = iy_ab[fck.ly];
                        const double* iz_abc = iz_ab[fck.lz];
                        for (std::size_t l = 0; l < nd; ++l) {
                            const auto& fdl = cd[l];
                            out[dst_idx++] += ix_abc[fdl.lx] * iy_abc[fdl.ly] * iz_abc[fdl.lz];
                        }
                    }
                }
            }
        }
    }

    apply_quartet_component_corrections(a.l, b.l, c.l, d.l, out);
}

double estimate_3stage_side_cost(int l1, int l2) noexcept
{
    const double n12 = static_cast<double>(ncart(l1)) * static_cast<double>(ncart(l2));
    const double lsum = static_cast<double>(l1 + l2);
    return n12 * (1.0 + 0.65 * lsum + 0.18 * lsum * lsum);
}

}  // namespace

void compute_quartet_general(const TwoBodyKernel& kernel, double precision,
                             const md_eri::Shell& a, const md_eri::Shell& b,
                             const md_eri::Shell& c, const md_eri::Shell& d, double* out)
{
    const int lmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    if (lmax > kGeneralMaxL || std::min(std::min(a.l, b.l), std::min(c.l, d.l)) < 0) {
        throw std::length_error("libaoint: shell angular momentum exceeds the engine limit " +
                                std::to_string(kGeneralMaxL));
    }
    if (kernel.terms.size() == 1 && kernel.terms[0].kind == KernelKind::delta) {
        compute_quartet_delta_1d(kernel.terms[0].coef, precision, a, b, c, d, out);
        return;
    }
    const std::size_t na = static_cast<std::size_t>(ncart(a.l));
    const std::size_t nb = static_cast<std::size_t>(ncart(b.l));
    const std::size_t nc = static_cast<std::size_t>(ncart(c.l));
    const std::size_t nd = static_cast<std::size_t>(ncart(d.l));
    const std::size_t nab = na * nb, ncd = nc * nd;
    std::fill(out, out + nab * ncd, 0.0);

    QuartetScratch& scr = quartet_scratch();
    build_pair_expansion(a, b, precision, scr.bra);
    build_pair_expansion(c, d, precision, scr.ket);
    if (scr.bra.npair == 0 || scr.ket.npair == 0 || kernel.terms.empty()) return;

    // Put the cheaper angular side on ket (inside the primitive-quartet loop),
    // accounting for 4-lane SIMD batching over ket.npair.
    const auto hermite_count = [](int l) { return (l + 1.0) * (l + 2.0) * (l + 3.0) / 6.0; };
    const double kb = static_cast<double>(scr.bra.npair);
    const double kk = static_cast<double>(scr.ket.npair);
    const double nq_no = kb * ((kk >= 2.0) ? (0.45 * kk + 0.55) : kk);
    const double nq_sw = kk * ((kb >= 2.0) ? (0.45 * kb + 0.55) : kb);
    const double c_ab = estimate_3stage_side_cost(a.l, b.l);
    const double c_cd = estimate_3stage_side_cost(c.l, d.l);
    const double cost = nq_no * hermite_count(a.l + b.l) * c_cd +
                        kb * c_ab * static_cast<double>(ncd);
    const double cost_swapped = nq_sw * hermite_count(c.l + d.l) * c_ab +
                                kk * c_cd * static_cast<double>(nab);
    if (cost <= cost_swapped) {
        accumulate_quartet(kernel, scr.bra, scr.ket, scr, out);
    } else {
        scr.block.assign(nab * ncd, 0.0);
        accumulate_quartet(kernel, scr.ket, scr.bra, scr, scr.block.data());
        for (std::size_t ab = 0; ab < nab; ++ab) {
            for (std::size_t k = 0; k < ncd; ++k) out[ab * ncd + k] = scr.block[k * nab + ab];
        }
    }
    apply_quartet_component_corrections(a.l, b.l, c.l, d.l, out);
}

namespace {

void build_pair_expansion_deriv1(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    bool need_d1, bool need_d2, double precision,
    PairExpansionDeriv1& out)
{
    const int l1 = s1.l, l2 = s2.l;
    const int l1_ext = l1 + (need_d1 ? 1 : 0);
    const int l2_ext = l2 + (need_d2 ? 1 : 0);
    const int nt_raw = l1_ext + l2_ext + 1;
    const int nt0 = l1 + l2 + 1;
    const int nt1 = l1 + l2 + 2;

    out.l1 = l1;
    out.l2 = l2;
    out.axis_size0 = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt0);
    out.axis_size1 = static_cast<std::size_t>((l1 + 1) * (l2 + 1) * nt1);
    out.npair = 0;
    out.p.clear();
    out.inv_p.clear();
    out.coef.clear();
    out.centre.clear();
    out.E0.clear();
    out.E0_neg.clear();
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

    double E_raw[(kGeneralMaxL + 2) * (kGeneralMaxL + 2) * (2 * kGeneralMaxL + 3)];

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
                throw std::invalid_argument(
                    "libaoint: two unit shells cannot form a charge distribution");
            }
            double amp2 = 1.0;
            if (need_d2) {
                amp2 = std::max(amp2, 2.0 * pb.exponent);
                if (l2 > 0) amp2 = std::max(amp2, static_cast<double>(l2));
            }
            const double inv_p = 1.0 / p;
            const double mu = pa.exponent * pb.exponent * inv_p;
            const double c12 = ca * cb;
            const double exp_ab = (AB2 == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-mu * AB2);
            if (std::max(amp1, amp2) * std::abs(c12) * exp_ab < precision) continue;

            const std::size_t base0 = out.E0.size();
            const std::size_t base1_0 = out.Ed[0].size();
            const std::size_t base1_1 = out.Ed[1].size();
            out.E0.resize(base0 + 3 * out.axis_size0, 0.0);
            out.E0_neg.resize(base0 + 3 * out.axis_size0, 0.0);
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

                E_raw[at_raw(0, 0, 0)] =
                    (AB[x] == 0.0) ? 1.0 : detail_simd512::simd_exp_scalar(-mu * AB[x] * AB[x]);
                for (int i = 0; i < l1_ext; ++i) {
                    for (int t = 0; t <= i + 1; ++t) {
                        double v = 0.0;
                        if (t > 0) v += inv2p * E_raw[at_raw(i, 0, t - 1)];
                        if (t <= i) v += PA * E_raw[at_raw(i, 0, t)];
                        if (t + 1 <= i) v += (t + 1) * E_raw[at_raw(i, 0, t + 1)];
                        E_raw[at_raw(i + 1, 0, t)] = v;
                    }
                }
                for (int i = 0; i <= l1_ext; ++i) {
                    for (int j = 0; j < l2_ext; ++j) {
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = 0.0;
                            if (t > 0) v += inv2p * E_raw[at_raw(i, j, t - 1)];
                            if (t <= i + j) v += PB * E_raw[at_raw(i, j, t)];
                            if (t + 1 <= i + j) v += (t + 1) * E_raw[at_raw(i, j, t + 1)];
                            E_raw[at_raw(i, j + 1, t)] = v;
                        }
                    }
                }

                double* __restrict__ e0 = out.E0.data() + base0 + x * out.axis_size0;
                double* __restrict__ e0n = out.E0_neg.data() + base0 + x * out.axis_size0;
                for (int i = 0; i <= l1; ++i) {
                    for (int j = 0; j <= l2; ++j) {
                        for (int t = 0; t <= i + j; ++t) {
                            const double v = E_raw[at_raw(i, j, t)];
                            const std::size_t idx = at0(i, j, t);
                            e0[idx] = v;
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

inline void contract_ket_3stage_ext(
    int lab_h, int lc, int ld, int ket_d_ax,
    std::size_t ncd, std::size_t y_row_stride, std::size_t y_col_offset,
    const double* __restrict__ Ex_neg,
    const double* __restrict__ Ey_neg,
    const double* __restrict__ Ez_neg,
    const double* __restrict__ R,
    const GenHermiteTables& H,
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

    double U_ket[kMaxGenL + 1];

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
                const int ic = cca_cart_index(lc, cx, cz);
                for (int dx_c = ld_rem; dx_c >= 0; --dx_c) {
                    const int dy_c = ld_rem - dx_c;
                    const int id = cca_cart_index(ld, dx_c, dz_c);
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
                            constexpr int kStepT = (kMaxGenL + 1) * (kMaxGenL + 1);
                            for (int tb = 0; tb <= tb_lim; ++tb) {
                                const int h_bra = h_tb_col[tb * kStepT];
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

inline void contract_bra_3stage_ext(
    int la, int lb, int bra_d_ax, std::size_t row_width,
    const double* __restrict__ Ex_bra,
    const double* __restrict__ Ey_bra,
    const double* __restrict__ Ez_bra,
    const double* __restrict__ Y,
    const GenHermiteTables& H,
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
                const int ia = cca_cart_index(la, ax, az);
                for (int bx = lb_rem; bx >= 0; --bx) {
                    const int by = lb_rem - bx;
                    const int ib_c = cca_cart_index(lb, bx, bz);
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

struct GenD1BlockReq {
    int which_shell;  // 0 or 1 within side
    int axis;         // 0, 1, or 2
    double* dst_out;
};

void accumulate_quartet_deriv1(
    const TwoBodyKernel& kernel,
    const PairExpansionDeriv1& bra,
    const PairExpansionDeriv1& ket,
    const GenD1BlockReq* bra_reqs, int n_bra_blk,
    const GenD1BlockReq* ket_reqs, int n_ket_blk,
    QuartetScratch& scr)
{
    const int la = bra.l1, lb = bra.l2;
    const int lc = ket.l1, ld = ket.l2;
    const int lab = la + lb;
    const int lcd = lc + ld;
    const int L_ext = lab + lcd + 1;
    const std::size_t nab =
        static_cast<std::size_t>(ncart(la)) * static_cast<std::size_t>(ncart(lb));
    const std::size_t ncd =
        static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));
    const std::size_t n_cart = nab * ncd;

    const GenHermiteTables& H = gen_hermite_tables();
    const int nh_bra0 = num_gen_hermite(lab);
    const int nh_bra1 = num_gen_hermite(lab + 1);
    const int nh_tot = num_gen_hermite(L_ext);

    const std::size_t y_base_size =
        (n_bra_blk > 0) ? (static_cast<std::size_t>(nh_bra1) * ncd) : 0u;
    if (scr.Y.size() < y_base_size) scr.Y.resize(y_base_size);

    const std::size_t ket_row_w = static_cast<std::size_t>(n_ket_blk) * ncd;
    const std::size_t y_ket_size = static_cast<std::size_t>(nh_bra0) * ket_row_w;
    if (scr.Y_ket.size() < y_ket_size) scr.Y_ket.resize(y_ket_size);

    const std::size_t max_row_w = std::max(ncd, ket_row_w);
    const std::size_t k1_size =
        static_cast<std::size_t>(lab + 2) * (L_ext + 1) * (L_ext + 1);
    if (scr.K1.size() < k1_size) scr.K1.resize(k1_size);

    const std::size_t b1_size =
        static_cast<std::size_t>((lab + 2) * (lab + 2)) * max_row_w;
    if (scr.B1.size() < b1_size) scr.B1.resize(b1_size);
    if (scr.u_row.size() < max_row_w) scr.u_row.resize(max_row_w);

    if (scr.R.size() < static_cast<std::size_t>(nh_tot)) {
        scr.R.resize(static_cast<std::size_t>(nh_tot));
        scr.Rnext.resize(static_cast<std::size_t>(nh_tot));
    }
    if (ket.npair >= 2) {
        const auto nht = static_cast<std::size_t>(nh_tot);
        if (scr.R_v.size() < nht) {
            scr.R_v.resize(nht);
            scr.Rnext_v.resize(nht);
            for (int l = 0; l < 4; ++l) scr.R_lanes[static_cast<std::size_t>(l)].resize(nht);
        }
    }

    scr.xl_bra.assign(static_cast<std::size_t>(n_bra_blk) * n_cart, 0.0);
    scr.xl_ket.assign(nab * ket_row_w, 0.0);

    double G_stk[kMaxGenL + 1];
    Vec4d G_v_stk[kMaxGenL + 1];

    auto run_ket_contractions = [&](std::size_t ik, const double* R_ptr) noexcept {
        const double* kx0 = ket.e0_neg(ik, 0);
        const double* ky0 = ket.e0_neg(ik, 1);
        const double* kz0 = ket.e0_neg(ik, 2);
        if (n_bra_blk > 0) {
            contract_ket_3stage_ext(
                lab + 1, lc, ld, -1, ncd, ncd, 0,
                kx0, ky0, kz0, R_ptr, H, scr.K1.data(), scr.Y.data());
        }
        for (int kb = 0; kb < n_ket_blk; ++kb) {
            const auto& req = ket_reqs[kb];
            const double* kx = (req.axis == 0) ? ket.ed_neg(req.which_shell, ik, 0) : kx0;
            const double* ky = (req.axis == 1) ? ket.ed_neg(req.which_shell, ik, 1) : ky0;
            const double* kz = (req.axis == 2) ? ket.ed_neg(req.which_shell, ik, 2) : kz0;
            contract_ket_3stage_ext(
                lab, lc, ld, req.axis,
                ncd, ket_row_w, static_cast<std::size_t>(kb) * ncd,
                kx, ky, kz, R_ptr, H, scr.K1.data(), scr.Y_ket.data());
        }
    };

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        if (y_base_size > 0) std::memset(scr.Y.data(), 0, y_base_size * sizeof(double));
        if (y_ket_size > 0) std::memset(scr.Y_ket.data(), 0, y_ket_size * sizeof(double));

        const double p = bra.p[ib];
        const double inv_p = bra.inv_p[ib];
        const double bcoef = bra.coef[ib];
        const double P0 = bra.centre[3 * ib];
        const double P1 = bra.centre[3 * ib + 1];
        const double P2 = bra.centre[3 * ib + 2];

        if (ket.npair == 1) {
            const double q = ket.p[0];
            const double inv_pq = 1.0 / (p + q);
            const double rho = p * q * inv_pq;
            const double PQ[3] = {
                P0 - ket.centre[0],
                P1 - ket.centre[1],
                P2 - ket.centre[2],
            };
            const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
            kernel_core_integrals(kernel, rho, T, L_ext, G_stk);
            double scale =
                kTwoPi52 * inv_p * ket.inv_p[0] * std::sqrt(inv_pq) * bcoef * ket.coef[0];
            const double neg2r = -2.0 * rho;
            for (int n = 0; n <= L_ext; ++n) {
                G_stk[n] *= scale;
                scale *= neg2r;
            }

            double* cur = scr.R.data();
            double* nxt = scr.Rnext.data();
            cur[0] = G_stk[L_ext];
            for (int m = L_ext - 1; m >= 0; --m) {
                nxt[0] = G_stk[m];
                const int nh_m = num_gen_hermite(L_ext - m);
                for (int h = 1; h < nh_m; ++h) {
                    const auto hi = static_cast<std::size_t>(h);
                    nxt[h] = PQ[H.axis[hi]] * cur[H.lower1[hi]] + H.coef[hi] * cur[H.lower2[hi]];
                }
                std::swap(cur, nxt);
            }
            run_ket_contractions(0, cur);
        } else {
            for (std::size_t ik0 = 0; ik0 < ket.npair; ik0 += 4) {
                const int nvalid = static_cast<int>(std::min<std::size_t>(4, ket.npair - ik0));
                alignas(32) double rho_arr[4];
                alignas(32) double T_arr[4];
                alignas(32) double scale_arr[4];
                alignas(32) double pq_arr[3][4];

                for (int lane = 0; lane < 4; ++lane) {
                    const std::size_t ik =
                        ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0);
                    const double q = ket.p[ik];
                    const double inv_pq = 1.0 / (p + q);
                    const double rho = p * q * inv_pq;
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
                            ? (kTwoPi52 * inv_p * ket.inv_p[ik] * std::sqrt(inv_pq) *
                               bcoef * ket.coef[ik])
                            : 0.0;
                }

                const Vec4d rho_v = Vec4d::load(rho_arr);
                const Vec4d T_v = Vec4d::load(T_arr);
                kernel_core_integrals_phmd4(kernel, rho_v, T_v, L_ext, G_v_stk);

                Vec4d fac_v = Vec4d::load(scale_arr);
                const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
                for (int n = 0; n <= L_ext; ++n) {
                    G_v_stk[n] *= fac_v;
                    fac_v *= neg2r_v;
                }

                const Vec4d pq_v[3] = {
                    Vec4d::load(pq_arr[0]),
                    Vec4d::load(pq_arr[1]),
                    Vec4d::load(pq_arr[2]),
                };
                Vec4d* cur_v = scr.R_v.data();
                Vec4d* nxt_v = scr.Rnext_v.data();
                cur_v[0] = G_v_stk[L_ext];
                for (int m = L_ext - 1; m >= 0; --m) {
                    nxt_v[0] = G_v_stk[m];
                    const int nh_m = num_gen_hermite(L_ext - m);
                    for (int h = 1; h < nh_m; ++h) {
                        const auto hi = static_cast<std::size_t>(h);
                        nxt_v[h] = pq_v[H.axis[hi]] * cur_v[H.lower1[hi]] +
                                   Vec4d(H.coef[hi]) * cur_v[H.lower2[hi]];
                    }
                    std::swap(cur_v, nxt_v);
                }

                double* rl[4] = {
                    scr.R_lanes[0].data(), scr.R_lanes[1].data(),
                    scr.R_lanes[2].data(), scr.R_lanes[3].data(),
                };
                for (int h = 0; h < nh_tot; ++h) {
                    alignas(32) double tmp[4];
                    cur_v[h].store(tmp);
                    for (int lane = 0; lane < nvalid; ++lane) {
                        rl[lane][h] = tmp[lane];
                    }
                }
                for (int lane = 0; lane < nvalid; ++lane) {
                    run_ket_contractions(ik0 + static_cast<std::size_t>(lane), rl[lane]);
                }
            }
        }

        const double* bx0 = bra.e0(ib, 0);
        const double* by0 = bra.e0(ib, 1);
        const double* bz0 = bra.e0(ib, 2);
        for (int bb = 0; bb < n_bra_blk; ++bb) {
            const auto& req = bra_reqs[bb];
            const double* bx = (req.axis == 0) ? bra.ed(req.which_shell, ib, 0) : bx0;
            const double* by = (req.axis == 1) ? bra.ed(req.which_shell, ib, 1) : by0;
            const double* bz = (req.axis == 2) ? bra.ed(req.which_shell, ib, 2) : bz0;
            contract_bra_3stage_ext(
                la, lb, req.axis, ncd, bx, by, bz,
                scr.Y.data(), H, scr.B1.data(), scr.u_row.data(),
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart);
        }
        if (n_ket_blk > 0) {
            contract_bra_3stage_ext(
                la, lb, -1, ket_row_w, bx0, by0, bz0,
                scr.Y_ket.data(), H, scr.B1.data(), scr.u_row.data(),
                scr.xl_ket.data());
        }
    }
}

}  // namespace

void compute_quartet_general_deriv1(
    const TwoBodyKernel& kernel,
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out)
{
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const int lmax = std::max(std::max(la, lb), std::max(lc, ld));
    if (lmax > kGeneralMaxL || std::min(std::min(la, lb), std::min(lc, ld)) < 0) {
        throw std::length_error("libaoint: shell angular momentum exceeds the engine limit " +
                                std::to_string(kGeneralMaxL));
    }
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) == 0) continue;
        if (shells[static_cast<std::size_t>(c)]->l + 1 > kGeneralMaxL) {
            throw std::length_error(
                "libaoint: ERI derivative of angular momentum " +
                std::to_string(shells[static_cast<std::size_t>(c)]->l) +
                " requires l+1 support beyond the engine limit " +
                std::to_string(kGeneralMaxL));
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    auto zero_requested = [&]() {
        for (int c = 0; c < 4; ++c) {
            if ((eval_mask & (1u << c)) == 0) continue;
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
        }
    };

    GenD1BlockReq ab_reqs[6]{};
    GenD1BlockReq cd_reqs[6]{};
    int n_ab_blk = 0, n_cd_blk = 0;
    bool need_d[4]{false, false, false, false};

    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) == 0) continue;
        if (is_unit_shell(*shells[static_cast<std::size_t>(c)])) {
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
            continue;
        }
        for (int ax = 0; ax < 3; ++ax) {
            double* p = out[static_cast<std::size_t>(3 * c + ax)];
            if (p == nullptr) continue;
            need_d[c] = true;
            if (c < 2) {
                ab_reqs[n_ab_blk++] = {c, ax, p};
            } else {
                cd_reqs[n_cd_blk++] = {c - 2, ax, p};
            }
        }
    }
    if (n_ab_blk == 0 && n_cd_blk == 0) return;
    if (kernel.terms.empty()) {
        zero_requested();
        return;
    }

    QuartetScratch& scr = quartet_scratch();
    build_pair_expansion_deriv1(
        *shells[0], *shells[1], need_d[0], need_d[1], config.precision, scr.d1_ab);
    build_pair_expansion_deriv1(
        *shells[2], *shells[3], need_d[2], need_d[3], config.precision, scr.d1_cd);
    if (scr.d1_ab.npair == 0 || scr.d1_cd.npair == 0) {
        zero_requested();
        return;
    }

    const auto hermite_count = [](int l) { return (l + 1.0) * (l + 2.0) * (l + 3.0) / 6.0; };
    const std::size_t nab_cart =
        static_cast<std::size_t>(ncart(la)) * static_cast<std::size_t>(ncart(lb));
    const std::size_t ncd_cart =
        static_cast<std::size_t>(ncart(lc)) * static_cast<std::size_t>(ncart(ld));
    const double kb = static_cast<double>(scr.d1_ab.npair);
    const double kk = static_cast<double>(scr.d1_cd.npair);
    const double nq_no = kb * ((kk >= 2.0) ? (0.45 * kk + 0.55) : kk);
    const double nq_sw = kk * ((kb >= 2.0) ? (0.45 * kb + 0.55) : kb);
    const double c_ab = estimate_3stage_side_cost(la, lb);
    const double c_cd = estimate_3stage_side_cost(lc, ld);

    const double ket_mult_no =
        (n_ab_blk > 0 ? hermite_count(la + lb + 1) : 0.0) +
        static_cast<double>(n_cd_blk) * hermite_count(la + lb);
    const double ket_mult_sw =
        (n_cd_blk > 0 ? hermite_count(lc + ld + 1) : 0.0) +
        static_cast<double>(n_ab_blk) * hermite_count(lc + ld);
    const double cost_no =
        nq_no * ket_mult_no * c_cd +
        kb * c_ab * static_cast<double>((n_ab_blk + n_cd_blk) * ncd_cart);
    const double cost_sw =
        nq_sw * ket_mult_sw * c_ab +
        kk * c_cd * static_cast<double>((n_ab_blk + n_cd_blk) * nab_cart);

    const bool swapped = (cost_sw < cost_no);
    if (!swapped) {
        accumulate_quartet_deriv1(
            kernel, scr.d1_ab, scr.d1_cd,
            ab_reqs, n_ab_blk, cd_reqs, n_cd_blk, scr);

        const std::array<int, 4> l_arr{la, lb, lc, ld};
        const std::size_t n_cart = nab_cart * ncd_cart;
        for (int bb = 0; bb < n_ab_blk; ++bb) {
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart,
                ab_reqs[bb].dst_out);
        }
        if (n_cd_blk > 0) {
            if (scr.block.size() < n_cart) scr.block.resize(n_cart);
            const std::size_t ket_row_w = static_cast<std::size_t>(n_cd_blk) * ncd_cart;
            for (int kb_i = 0; kb_i < n_cd_blk; ++kb_i) {
                for (std::size_t ab = 0; ab < nab_cart; ++ab) {
                    std::memcpy(
                        scr.block.data() + ab * ncd_cart,
                        scr.xl_ket.data() + ab * ket_row_w + static_cast<std::size_t>(kb_i) * ncd_cart,
                        ncd_cart * sizeof(double));
                }
                apply_global_xl_transform_to_modes(
                    l_arr, config.axis_modes, config.prescale,
                    scr.block.data(), cd_reqs[kb_i].dst_out);
            }
        }
    } else {
        accumulate_quartet_deriv1(
            kernel, scr.d1_cd, scr.d1_ab,
            cd_reqs, n_cd_blk, ab_reqs, n_ab_blk, scr);

        const std::array<int, 4> l_sw{lc, ld, la, lb};
        const std::array<ShellAxisMode, 4> modes_sw{
            config.axis_modes[2], config.axis_modes[3],
            config.axis_modes[0], config.axis_modes[1],
        };
        const std::size_t out_ab =
            static_cast<std::size_t>(out_dims[0]) * static_cast<std::size_t>(out_dims[1]);
        const std::size_t out_cd =
            static_cast<std::size_t>(out_dims[2]) * static_cast<std::size_t>(out_dims[3]);
        if (scr.d1_swap_out.size() < out_size) scr.d1_swap_out.resize(out_size);
        const std::size_t n_cart = ncd_cart * nab_cart;

        auto finish_swapped = [&](const double* xl_cdab, double* final_dst) {
            apply_global_xl_transform_to_modes(
                l_sw, modes_sw, config.prescale, xl_cdab, scr.d1_swap_out.data());
            const double* __restrict__ s = scr.d1_swap_out.data();
            for (std::size_t ab = 0; ab < out_ab; ++ab) {
                double* __restrict__ drow = final_dst + ab * out_cd;
                for (std::size_t cd = 0; cd < out_cd; ++cd) {
                    drow[cd] = s[cd * out_ab + ab];
                }
            }
        };

        for (int bb = 0; bb < n_cd_blk; ++bb) {
            finish_swapped(
                scr.xl_bra.data() + static_cast<std::size_t>(bb) * n_cart,
                cd_reqs[bb].dst_out);
        }
        if (n_ab_blk > 0) {
            if (scr.block.size() < n_cart) scr.block.resize(n_cart);
            const std::size_t ket_row_w = static_cast<std::size_t>(n_ab_blk) * nab_cart;
            for (int kb_i = 0; kb_i < n_ab_blk; ++kb_i) {
                for (std::size_t cd = 0; cd < ncd_cart; ++cd) {
                    std::memcpy(
                        scr.block.data() + cd * nab_cart,
                        scr.xl_ket.data() + cd * ket_row_w + static_cast<std::size_t>(kb_i) * nab_cart,
                        nab_cart * sizeof(double));
                }
                finish_swapped(scr.block.data(), ab_reqs[kb_i].dst_out);
            }
        }
    }
}

}  // namespace libaoint::engine
