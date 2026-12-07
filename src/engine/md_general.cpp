// SPDX-License-Identifier: Apache-2.0
//
// General-kernel two-electron shell-quartet evaluation by the McMurchie-Davidson
// scheme (plus 1D-factorized Gaussian overlap for KernelKind::delta).
// Kernel-specific core integrals G_n(rho, T) live in core_yukawa.cpp.

#include "md_general.hpp"
#include "math_tables.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace gtoint::engine {

namespace {

// One term of the Hermite expansion of a product of two Cartesian
// functions: Hermite indices (t, u, v) and where its coefficient
// E_x E_y E_z is found in the tables of a primitive pair.
struct ProductTerm {
    int t, u, v;
    int ex, ey, ez;
    double sign;  // (-1)^(t+u+v)
};

struct PairStructure {
    bool ready = false;
    std::vector<ProductTerm> terms;
    std::vector<std::size_t> first;  // per function pair, into terms; size npair + 1
};

// Terms of all function pairs of shells (l1, l2).  E tables are indexed
// [(i * (l2 + 1) + j) * (l1 + l2 + 1) + t].
const PairStructure& pair_structure(int l1, int l2)
{
    static thread_local std::array<std::array<PairStructure, kGeneralMaxL + 1>, kGeneralMaxL + 1>
        cache;
    PairStructure& s = cache[static_cast<std::size_t>(l1)][static_cast<std::size_t>(l2)];
    if (s.ready) return s;
    const int nt = l1 + l2 + 1;
    const auto& c1 = md_eri::cartesian_components(l1);
    const auto& c2 = md_eri::cartesian_components(l2);
    for (const auto& f1 : c1) {
        for (const auto& f2 : c2) {
            s.first.push_back(s.terms.size());
            const int bx = (f1.lx * (l2 + 1) + f2.lx) * nt;
            const int by = (f1.ly * (l2 + 1) + f2.ly) * nt;
            const int bz = (f1.lz * (l2 + 1) + f2.lz) * nt;
            for (int t = 0; t <= f1.lx + f2.lx; ++t) {
                for (int u = 0; u <= f1.ly + f2.ly; ++u) {
                    for (int v = 0; v <= f1.lz + f2.lz; ++v) {
                        s.terms.push_back({t, u, v, bx + t, by + u, bz + v,
                                           ((t + u + v) % 2 == 0) ? 1.0 : -1.0});
                    }
                }
            }
        }
    }
    s.first.push_back(s.terms.size());
    s.ready = true;
    return s;
}

// The primitive pairs of two shells: exponent sum, centre, coefficient and
// the Hermite expansion coefficients E[axis][i][j][t] of each.
struct PairExpansion {
    int l1 = 0, l2 = 0;
    std::size_t npair = 0;
    std::size_t axis_size = 0;  // (l1 + 1) (l2 + 1) (l1 + l2 + 1)
    std::vector<double> p, coef;
    std::vector<double> centre;  // 3 per pair
    std::vector<double> E;       // 3 * axis_size per pair

    const double* e(std::size_t pair, int axis) const
    {
        return E.data() + (pair * 3 + static_cast<std::size_t>(axis)) * axis_size;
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
    out.coef.clear();
    out.centre.clear();
    out.E.clear();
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
                    "gtoint: two unit shells cannot form a charge distribution");
            }
            const double mu = pa.exponent * pb.exponent / p;
            if (std::abs(ca * cb) * std::exp(-mu * AB2) < precision) continue;
            const std::size_t base = out.E.size();
            out.E.resize(base + 3 * out.axis_size, 0.0);
            out.p.push_back(p);
            out.coef.push_back(ca * cb);
            const double inv2p = 0.5 / p;
            for (int axis = 0; axis < 3; ++axis) {
                const auto x = static_cast<std::size_t>(axis);
                const double P = (pa.exponent * s1.center[x] + pb.exponent * s2.center[x]) / p;
                out.centre.push_back(P);
                const double PA = -pb.exponent / p * AB[x];
                const double PB = pa.exponent / p * AB[x];
                double* E = out.E.data() + base + x * out.axis_size;
                E[at(0, 0, 0)] = std::exp(-mu * AB[x] * AB[x]);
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
            }
            ++out.npair;
        }
    }
}

struct QuartetScratch {
    PairExpansion bra, ket;
    std::vector<double> G, R, Rnext, Y, w, block;
    std::vector<std::size_t> bra_offset, ket_offset, bra_hermite;
    std::vector<int> hermite_index;
};

QuartetScratch& quartet_scratch()
{
    static thread_local QuartetScratch s;
    return s;
}

// R_tuv for t + u + v <= L, stored at [(t * (L + 1) + u) * (L + 1) + v], from
// base[n] = R^n_000.
void build_hermite_integrals(int L, const double* base, const double* PQ, std::vector<double>& R,
                             std::vector<double>& next)
{
    const std::size_t S = static_cast<std::size_t>(L) + 1;
    const std::size_t size = S * S * S;
    if (R.size() < size) {
        R.resize(size);
        next.resize(size);
    }
    auto at = [S](int t, int u, int v) {
        return (static_cast<std::size_t>(t) * S + static_cast<std::size_t>(u)) * S +
               static_cast<std::size_t>(v);
    };
    double* cur = R.data();
    double* nxt = next.data();
    cur[0] = base[L];
    for (int n = L - 1; n >= 0; --n) {
        const int order = L - n;
        nxt[0] = base[n];
        for (int v = 0; v < order; ++v) {
            nxt[at(0, 0, v + 1)] = PQ[2] * cur[at(0, 0, v)] + (v > 0 ? v * cur[at(0, 0, v - 1)] : 0.0);
        }
        for (int u = 0; u < order; ++u) {
            for (int v = 0; u + v < order; ++v) {
                nxt[at(0, u + 1, v)] =
                    PQ[1] * cur[at(0, u, v)] + (u > 0 ? u * cur[at(0, u - 1, v)] : 0.0);
            }
        }
        for (int t = 0; t < order; ++t) {
            for (int u = 0; t + u < order; ++u) {
                for (int v = 0; t + u + v < order; ++v) {
                    nxt[at(t + 1, u, v)] =
                        PQ[0] * cur[at(t, u, v)] + (t > 0 ? t * cur[at(t - 1, u, v)] : 0.0);
                }
            }
        }
        std::swap(cur, nxt);
    }
    if (cur != R.data()) R.swap(next);
}

void apply_quartet_component_corrections(int la, int lb, int lc, int ld, double* out)
{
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

void accumulate_quartet(const TwoBodyKernel& kernel, const PairExpansion& bra,
                        const PairExpansion& ket, QuartetScratch& scr, double* out)
{
    const int lab = bra.l1 + bra.l2;
    const int lcd = ket.l1 + ket.l2;
    const int L = lab + lcd;
    const std::size_t S = static_cast<std::size_t>(L) + 1;
    const PairStructure& sb = pair_structure(bra.l1, bra.l2);
    const PairStructure& sk = pair_structure(ket.l1, ket.l2);
    const std::size_t nab = sb.first.size() - 1;
    const std::size_t ncd = sk.first.size() - 1;

    const std::size_t side = static_cast<std::size_t>(lab) + 1;
    scr.hermite_index.assign(side * side * side, -1);
    scr.bra_offset.clear();
    for (int t = 0; t <= lab; ++t) {
        for (int u = 0; t + u <= lab; ++u) {
            for (int v = 0; t + u + v <= lab; ++v) {
                scr.hermite_index[(static_cast<std::size_t>(t) * side + static_cast<std::size_t>(u)) *
                                      side + static_cast<std::size_t>(v)] =
                    static_cast<int>(scr.bra_offset.size());
                scr.bra_offset.push_back((static_cast<std::size_t>(t) * S +
                                          static_cast<std::size_t>(u)) * S +
                                         static_cast<std::size_t>(v));
            }
        }
    }
    const std::size_t nh = scr.bra_offset.size();
    scr.bra_hermite.resize(sb.terms.size());
    for (std::size_t i = 0; i < sb.terms.size(); ++i) {
        const ProductTerm& term = sb.terms[i];
        scr.bra_hermite[i] = static_cast<std::size_t>(
            scr.hermite_index[(static_cast<std::size_t>(term.t) * side +
                               static_cast<std::size_t>(term.u)) * side +
                              static_cast<std::size_t>(term.v)]);
    }
    scr.ket_offset.resize(sk.terms.size());
    for (std::size_t i = 0; i < sk.terms.size(); ++i) {
        const ProductTerm& term = sk.terms[i];
        scr.ket_offset[i] = (static_cast<std::size_t>(term.t) * S +
                             static_cast<std::size_t>(term.u)) * S +
                            static_cast<std::size_t>(term.v);
    }
    scr.G.resize(static_cast<std::size_t>(L) + 1);
    scr.Y.resize(nh * ncd);
    scr.w.resize(std::max(sb.terms.size(), sk.terms.size()));
    const double two_pi_52 = 2.0 * std::pow(std::numbers::pi, 2.5);

    for (std::size_t ib = 0; ib < bra.npair; ++ib) {
        std::fill(scr.Y.begin(), scr.Y.end(), 0.0);
        const double p = bra.p[ib];
        for (std::size_t ik = 0; ik < ket.npair; ++ik) {
            const double q = ket.p[ik];
            const double rho = p * q / (p + q);
            const double PQ[3] = {bra.centre[3 * ib] - ket.centre[3 * ik],
                                  bra.centre[3 * ib + 1] - ket.centre[3 * ik + 1],
                                  bra.centre[3 * ib + 2] - ket.centre[3 * ik + 2]};
            const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
            kernel_core_integrals(kernel, rho, T, L, scr.G.data());
            double scale = two_pi_52 / (p * q * std::sqrt(p + q)) * bra.coef[ib] * ket.coef[ik];
            for (int n = 0; n <= L; ++n) {
                scr.G[static_cast<std::size_t>(n)] *= scale;
                scale *= -2.0 * rho;
            }
            build_hermite_integrals(L, scr.G.data(), PQ, scr.R, scr.Rnext);
            const double* R = scr.R.data();

            const double* Ex = ket.e(ik, 0);
            const double* Ey = ket.e(ik, 1);
            const double* Ez = ket.e(ik, 2);
            for (std::size_t i = 0; i < sk.terms.size(); ++i) {
                const ProductTerm& term = sk.terms[i];
                scr.w[i] = term.sign * Ex[term.ex] * Ey[term.ey] * Ez[term.ez];
            }
            const double* w = scr.w.data();
            const std::size_t* offset = scr.ket_offset.data();
            for (std::size_t h = 0; h < nh; ++h) {
                const double* Rh = R + scr.bra_offset[h];
                double* Yh = scr.Y.data() + h * ncd;
                for (std::size_t cd = 0; cd < ncd; ++cd) {
                    double sum = 0.0;
                    for (std::size_t i = sk.first[cd]; i < sk.first[cd + 1]; ++i) {
                        sum += w[i] * Rh[offset[i]];
                    }
                    Yh[cd] += sum;
                }
            }
        }
        const double* Ex = bra.e(ib, 0);
        const double* Ey = bra.e(ib, 1);
        const double* Ez = bra.e(ib, 2);
        for (std::size_t ab = 0; ab < nab; ++ab) {
            double* row = out + ab * ncd;
            for (std::size_t i = sb.first[ab]; i < sb.first[ab + 1]; ++i) {
                const ProductTerm& term = sb.terms[i];
                const double e = Ex[term.ex] * Ey[term.ey] * Ez[term.ez];
                const double* Yh = scr.Y.data() + scr.bra_hermite[i] * ncd;
                for (std::size_t cd = 0; cd < ncd; ++cd) row[cd] += e * Yh[cd];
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

    struct PrimPair4c {
        double zeta;
        double scale;
        double P[3];
    };
    static thread_local std::vector<PrimPair4c> bra_list, ket_list;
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
                        "gtoint: two unit shells cannot form a charge distribution");
                }
                const double inv_p = 1.0 / p;
                const double mu = p1.exponent * p2.exponent * inv_p;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-mu * ab2);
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
    static thread_local double I_ax[3][kD][kD][kD][kD];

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
                delta_coef * bp.scale * kp.scale * std::exp(-T) * ratio * std::sqrt(ratio);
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

}  // namespace

void compute_quartet_general(const TwoBodyKernel& kernel, double precision,
                             const md_eri::Shell& a, const md_eri::Shell& b,
                             const md_eri::Shell& c, const md_eri::Shell& d, double* out)
{
    const int lmax = std::max(std::max(a.l, b.l), std::max(c.l, d.l));
    if (lmax > kGeneralMaxL || std::min(std::min(a.l, b.l), std::min(c.l, d.l)) < 0) {
        throw std::length_error("gtoint: shell angular momentum exceeds the engine limit " +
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

    // The side that is transformed inside the loop over primitive quartets
    // costs (Hermite functions of the other side) x (its terms) each time:
    // put the cheaper combination there ((ab|cd) = (cd|ab)).
    const auto hermite_count = [](int l) { return (l + 1.0) * (l + 2.0) * (l + 3.0) / 6.0; };
    const double nquartets = static_cast<double>(scr.bra.npair) * static_cast<double>(scr.ket.npair);
    const double terms_ab = static_cast<double>(pair_structure(a.l, b.l).terms.size());
    const double terms_cd = static_cast<double>(pair_structure(c.l, d.l).terms.size());
    const double cost = nquartets * hermite_count(a.l + b.l) * terms_cd +
                        static_cast<double>(scr.bra.npair) * terms_ab * static_cast<double>(ncd);
    const double cost_swapped =
        nquartets * hermite_count(c.l + d.l) * terms_ab +
        static_cast<double>(scr.ket.npair) * terms_cd * static_cast<double>(nab);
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

}  // namespace gtoint::engine
