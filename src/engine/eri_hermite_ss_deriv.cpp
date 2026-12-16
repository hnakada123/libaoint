// SPDX-License-Identifier: Apache-2.0

#include "eri_hermite_ss_deriv.hpp"

#include "axis_transform.hpp"
#include "hermite.hpp"
#include "math_tables.hpp"
#include "md_eri_simd.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>

namespace libaoint::engine::detail {

namespace {

constexpr int kMaxSsHOrder = 6;  // lab <= 4, deriv_order <= 2
using SsHermiteTables = TetrahedralHermiteTables<kMaxSsHOrder, true>;

const SsHermiteTables& ss_hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxSsHOrder, true>();
}

inline constexpr int hermite_pair_shift2_idx(int i, int j) noexcept
{
    if (i > j) {
        const int t = i;
        i = j;
        j = t;
    }
    return (i == 0) ? j : ((i == 1) ? (2 + j) : 5);
}

struct SsSideContext {
    int orig[4]{0, 1, 2, 3};
    const md_eri::Shell* A = nullptr;
    const md_eri::Shell* B = nullptr;
    const md_eri::Shell* C = nullptr;
    const md_eri::Shell* D = nullptr;
    bool ab_has_unit = false;
    bool cd_has_unit = false;
    int la = 0;
    int lb = 0;
    int lab = 0;
};

bool init_ss_side_context(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    SsSideContext& ctx) noexcept
{
    const bool bra_has_unit = is_unit_shell(*shells[0]) || is_unit_shell(*shells[1]);
    const bool ket_has_unit = is_unit_shell(*shells[2]) || is_unit_shell(*shells[3]);
    const int n_units =
        (is_unit_shell(*shells[0]) ? 1 : 0) + (is_unit_shell(*shells[1]) ? 1 : 0) +
        (is_unit_shell(*shells[2]) ? 1 : 0) + (is_unit_shell(*shells[3]) ? 1 : 0);
    if (n_units >= 2) return false;

    const bool ket_ss = (shells[2]->l == 0 && shells[3]->l == 0);
    const bool bra_ss = (shells[0]->l == 0 && shells[1]->l == 0);
    if (!ket_ss && !bra_ss) return false;

    const std::size_t k01 = shells[0]->primitives.size() * shells[1]->primitives.size();
    const std::size_t k23 = shells[2]->primitives.size() * shells[3]->primitives.size();
    const bool swap_sides =
        ket_ss ? (bra_ss && (ket_has_unit ? (!bra_has_unit || k01 > k23)
                                          : (!bra_has_unit && k01 > k23)))
               : true;

    ctx.orig[0] = swap_sides ? 2 : 0;
    ctx.orig[1] = swap_sides ? 3 : 1;
    ctx.orig[2] = swap_sides ? 0 : 2;
    ctx.orig[3] = swap_sides ? 1 : 3;
    ctx.A = shells[static_cast<std::size_t>(ctx.orig[0])];
    ctx.B = shells[static_cast<std::size_t>(ctx.orig[1])];
    ctx.C = shells[static_cast<std::size_t>(ctx.orig[2])];
    ctx.D = shells[static_cast<std::size_t>(ctx.orig[3])];
    ctx.ab_has_unit = is_unit_shell(*ctx.A) || is_unit_shell(*ctx.B);
    ctx.cd_has_unit = is_unit_shell(*ctx.C) || is_unit_shell(*ctx.D);
    ctx.la = ctx.A->l;
    ctx.lb = ctx.B->l;
    ctx.lab = ctx.la + ctx.lb;
    if (ctx.lab > 4) return false;
    if (config.kernel == nullptr) {
        if (n_units == 1) {
            if (ctx.lab != 0) return false;
        } else {
            if (ctx.lab != 0 || k01 < 4u || k23 < 4u) return false;
        }
    }
    return true;
}

void fill_ss_pairs_from_phmd(
    const md_eri::Shell& s1, const md_eri::Shell& s2,
    int deriv_order, double precision,
    std::vector<SsPrimPair>& out)
{
    out.clear();
    const bool u1 = is_unit_shell(s1);
    const bool u2 = is_unit_shell(s2);
    if (u1 && u2) return;
    double phmd_prec = 0.0;
    if (precision > 0.0) {
        double em1 = 0.0, em2 = 0.0;
        if (!u1) {
            for (const auto& p : s1.primitives) em1 = std::max(em1, p.exponent);
        }
        if (!u2) {
            for (const auto& p : s2.primitives) em2 = std::max(em2, p.exponent);
        }
        const double emax = std::max(em1, em2);
        const int l_sum = s1.l + s2.l;
        const double amp =
            (deriv_order == 1)
                ? std::max(1.0, 2.0 * emax + static_cast<double>(l_sum))
                : std::max(1.0, 4.0 * emax * emax + 2.0 * emax +
                                    static_cast<double>(l_sum * l_sum + 1));
        phmd_prec = precision / amp;
    }
    if (u1 || u2) {
        const md_eri::Shell& rs = u1 ? s2 : s1;
        out.reserve(rs.primitives.size());
        const bool single = (rs.primitives.size() == 1u && rs.single_prim_inv_exp > 0.0);
        for (const auto& pr : rs.primitives) {
            if (!(pr.exponent > 0.0) || !(std::abs(pr.coefficient) >= phmd_prec)) continue;
            const double inv_z = single ? rs.single_prim_inv_exp : (1.0 / pr.exponent);
            SsPrimPair dst;
            dst.alpha = u1 ? 0.0 : pr.exponent;
            dst.beta = u1 ? pr.exponent : 0.0;
            dst.zeta = pr.exponent;
            dst.inv_zeta = inv_z;
            dst.w1 = u1 ? 0.0 : 1.0;
            dst.two_mu = 0.0;
            dst.scale_over_zeta = pr.coefficient * inv_z;
            dst.P[0] = rs.center[0];
            dst.P[1] = rs.center[1];
            dst.P[2] = rs.center[2];
            out.push_back(dst);
        }
        return;
    }
    const auto pool = phmd_pool(s1, s2, nullptr, nullptr, phmd_prec);
    if (pool.empty()) return;
    out.resize(pool.size());
    const double a0 = s1.center[0], a1 = s1.center[1], a2 = s1.center[2];
    const double ba0 = s2.center[0] - a0;
    const double ba1 = s2.center[1] - a1;
    const double ba2 = s2.center[2] - a2;
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const PrimPairD& pp = pool[i];
        const double w2 = pp.exj_over_zeta;
        const double w1 = 1.0 - w2;
        const double alpha = pp.zeta * w1;
        const double beta = pp.zeta * w2;
        SsPrimPair& dst = out[i];
        dst.alpha = alpha;
        dst.beta = beta;
        dst.zeta = pp.zeta;
        dst.inv_zeta = pp.inv_zeta;
        dst.w1 = w1;
        dst.two_mu = 2.0 * alpha * w2;
        dst.scale_over_zeta = pp.scale_norm_over_zeta;
        dst.P[0] = a0 + w2 * ba0;
        dst.P[1] = a1 + w2 * ba1;
        dst.P[2] = a2 + w2 * ba2;
    }
}

std::size_t pack_ket_simd4(
    std::span<const SsPrimPair> ket_span,
    SsKetSimd4* stk_buf,
    std::size_t stk_cap,
    std::vector<SsKetSimd4>& heap_buf,
    const SsKetSimd4*& out_ptr)
{
    const std::size_t nk = ket_span.size();
    const std::size_t nchunks = (nk + 3u) / 4u;
    SsKetSimd4* dst = stk_buf;
    if (nchunks > stk_cap) {
        if (heap_buf.size() < nchunks) heap_buf.resize(nchunks);
        dst = heap_buf.data();
    }
    for (std::size_t c = 0; c < nchunks; ++c) {
        const std::size_t ik0 = c * 4u;
        const int nvalid = static_cast<int>(std::min<std::size_t>(4u, nk - ik0));
        const auto& k0 = ket_span[ik0 + 0];
        const auto& k1 = ket_span[ik0 + static_cast<std::size_t>(1 < nvalid ? 1 : 0)];
        const auto& k2 = ket_span[ik0 + static_cast<std::size_t>(2 < nvalid ? 2 : 0)];
        const auto& k3 = ket_span[ik0 + static_cast<std::size_t>(3 < nvalid ? 3 : 0)];
        dst[c].eta = Vec4d::make(k0.zeta, k1.zeta, k2.zeta, k3.zeta);
        dst[c].ket_pf = Vec4d::make(
            kTwoPi52 * k0.scale_over_zeta,
            (nvalid > 1) ? (kTwoPi52 * k1.scale_over_zeta) : 0.0,
            (nvalid > 2) ? (kTwoPi52 * k2.scale_over_zeta) : 0.0,
            (nvalid > 3) ? (kTwoPi52 * k3.scale_over_zeta) : 0.0);
        dst[c].wC = Vec4d::make(k0.w1, k1.w1, k2.w1, k3.w1);
        dst[c].two_mu = Vec4d::make(k0.two_mu, k1.two_mu, k2.two_mu, k3.two_mu);
        dst[c].Q0 = Vec4d::make(k0.P[0], k1.P[0], k2.P[0], k3.P[0]);
        dst[c].Q1 = Vec4d::make(k0.P[1], k1.P[1], k2.P[1], k3.P[1]);
        dst[c].Q2 = Vec4d::make(k0.P[2], k1.P[2], k2.P[2], k3.P[2]);
    }
    out_ptr = dst;
    return nchunks;
}

// Unified 4-lane SIMD ket weighted-Hermite moment accumulator for d1 and d2
// across all `0 <= lab <= 4` (leveraging closed-form `L_tot <= 3` in
// `eval_tetrahedral_hermite_r`).
void accum_ket_ss_moments(
    const SsPrimPair& bp,
    const SsKetSimd4* ket_v,
    std::size_t nchunks,
    int L_tot,
    const SsHermiteTables& H,
    const PhmdCoreParams& core,
    double* S0,   int n_S0,
    double* Sw,   int n_Sw,
    double* Sw2,  int n_Sw2,
    double* Smu,  int n_Smu,
    double* Smuw, int n_Smuw,
    double* Smu2, int n_Smu2) noexcept
{
    constexpr int kMaxTerms = SsHermiteTables::kMaxTerms;  // 84
    Vec4d R_buf_a[kMaxTerms], R_buf_b[kMaxTerms];
    Vec4d S0_v[kMaxTerms], Sw_v[kMaxTerms], Sw2_v[kMaxTerms];
    Vec4d Smu_v[56], Smuw_v[56], Smu2_v[35];

    for (int h = 0; h < n_S0; ++h)   S0_v[h]   = Vec4d(0.0);
    for (int h = 0; h < n_Sw; ++h)   Sw_v[h]   = Vec4d(0.0);
    for (int h = 0; h < n_Sw2; ++h)  Sw2_v[h]  = Vec4d(0.0);
    for (int h = 0; h < n_Smu; ++h)  Smu_v[h]  = Vec4d(0.0);
    for (int h = 0; h < n_Smuw; ++h) Smuw_v[h] = Vec4d(0.0);
    for (int h = 0; h < n_Smu2; ++h) Smu2_v[h] = Vec4d(0.0);

    const Vec4d zeta_v(bp.zeta);
    const Vec4d bsc_v(bp.scale_over_zeta);
    const Vec4d P0_v(bp.P[0]), P1_v(bp.P[1]), P2_v(bp.P[2]);

    for (std::size_t c = 0; c < nchunks; ++c) {
        const auto& kv = ket_v[c];
        const Vec4d inv_ze = Vec4d(1.0) / (zeta_v + kv.eta);
        const Vec4d rho_v = (zeta_v * kv.eta) * inv_ze;
        const Vec4d pq_v[3] = {P0_v - kv.Q0, P1_v - kv.Q1, P2_v - kv.Q2};
        const Vec4d T_v = rho_v * (pq_v[0] * pq_v[0] + pq_v[1] * pq_v[1] + pq_v[2] * pq_v[2]);

        Vec4d F_v[kMaxSsHOrder + 1];
        boys_func_maybe_lr_phmd(T_v, rho_v, L_tot, F_v, core);
        Vec4d fac = (kv.ket_pf * bsc_v) * phmd_sqrt(inv_ze);
        const Vec4d neg2r = Vec4d(-2.0) * rho_v;
        for (int m = 0; m <= L_tot; ++m) {
            F_v[m] *= fac;
            fac *= neg2r;
        }

        const Vec4d* R_v = eval_tetrahedral_hermite_r(L_tot, H, F_v, pq_v, R_buf_a, R_buf_b);
        for (int h = 0; h < n_S0; ++h)  S0_v[h] += R_v[h];
        for (int h = 0; h < n_Sw; ++h)  Sw_v[h] += kv.wC * R_v[h];
        if (n_Sw2 > 0) {
            const Vec4d wC2 = kv.wC * kv.wC;
            for (int h = 0; h < n_Sw2; ++h) Sw2_v[h] += wC2 * R_v[h];
        }
        if (n_Smu > 0) {
            for (int h = 0; h < n_Smu; ++h) Smu_v[h] += kv.two_mu * R_v[h];
        }
        if (n_Smuw > 0) {
            const Vec4d tmuw = kv.two_mu * kv.wC;
            for (int h = 0; h < n_Smuw; ++h) Smuw_v[h] += tmuw * R_v[h];
        }
        if (n_Smu2 > 0) {
            const Vec4d tmu2 = kv.two_mu * kv.two_mu;
            for (int h = 0; h < n_Smu2; ++h) Smu2_v[h] += tmu2 * R_v[h];
        }
    }

    for (int h = 0; h < n_S0; ++h)   S0[h]   = hsum(S0_v[h]);
    for (int h = 0; h < n_Sw; ++h)   Sw[h]   = hsum(Sw_v[h]);
    for (int h = 0; h < n_Sw2; ++h)  Sw2[h]  = hsum(Sw2_v[h]);
    for (int h = 0; h < n_Smu; ++h)  Smu[h]  = hsum(Smu_v[h]);
    for (int h = 0; h < n_Smuw; ++h) Smuw[h] = hsum(Smuw_v[h]);
    for (int h = 0; h < n_Smu2; ++h) Smu2[h] = hsum(Smu2_v[h]);
}

// Builds 1st ket derivative vector `K` (`s_ket == 2` for C, `s_ket == 3` for D)
// of length `nh` (`1` for `(ss|ss)`, `nh_0` for d1, `nh_1` for d2 bra-ket).
inline void build_ket_ss_d1(
    int s_ket, int ax, int nh,
    bool same_CD, const double CD[3],
    const SsHermiteTables& H,
    const double* S0, const double* Sw, const double* Smu,
    double* __restrict__ out_K) noexcept
{
    const short* sh1 = H.shift1[ax];
    if (s_ket == 2) {
        if (same_CD) {
            for (int h = 0; h < nh; ++h) out_K[h] = -Sw[sh1[h]];
        } else {
            const double mcd = -CD[ax];
            for (int h = 0; h < nh; ++h) out_K[h] = mcd * Smu[h] - Sw[sh1[h]];
        }
    } else {
        if (same_CD) {
            for (int h = 0; h < nh; ++h) out_K[h] = -(S0[sh1[h]] - Sw[sh1[h]]);
        } else {
            const double pcd = CD[ax];
            for (int h = 0; h < nh; ++h) out_K[h] = pcd * Smu[h] - (S0[sh1[h]] - Sw[sh1[h]]);
        }
    }
}

// Builds 2nd ket derivative vector `K` (`(s1_ket, s2_ket)` in `{(2,2), (2,3), (3,3)}`)
// of length `nh` (`1` for `(ss|ss)`, `nh_0` for `lab >= 1`).
inline void build_ket_ss_d2(
    int s1_ket, int s2_ket, int i, int j, int nh,
    bool same_CD, const double CD[3],
    const SsHermiteTables& H,
    const double* S0, const double* Sw, const double* Sw2,
    const double* Smu, const double* Smuw, const double* Smu2,
    double* __restrict__ out_K) noexcept
{
    const short* sh_i = H.shift1[i];
    const short* sh_j = H.shift1[j];
    const short* sh_ij = H.shift2[hermite_pair_shift2_idx(i, j)];
    const bool diag = (i == j);
    const double cd_ij = CD[i] * CD[j];

    if (s1_ket == 2 && s2_ket == 2) {
        if (same_CD) {
            for (int h = 0; h < nh; ++h) out_K[h] = Sw2[sh_ij[h]] - (diag ? Smu[h] : 0.0);
        } else {
            for (int h = 0; h < nh; ++h) {
                out_K[h] = cd_ij * Smu2[h] - (diag ? Smu[h] : 0.0) +
                           CD[i] * Smuw[sh_j[h]] + CD[j] * Smuw[sh_i[h]] + Sw2[sh_ij[h]];
            }
        }
    } else if (s1_ket == 2 && s2_ket == 3) {
        if (same_CD) {
            for (int h = 0; h < nh; ++h) {
                const int sij = sh_ij[h];
                out_K[h] = (Sw[sij] - Sw2[sij]) + (diag ? Smu[h] : 0.0);
            }
        } else {
            for (int h = 0; h < nh; ++h) {
                const int sj = sh_j[h], si = sh_i[h], sij = sh_ij[h];
                out_K[h] = -cd_ij * Smu2[h] + (diag ? Smu[h] : 0.0) +
                           CD[i] * (Smu[sj] - Smuw[sj]) - CD[j] * Smuw[si] +
                           (Sw[sij] - Sw2[sij]);
            }
        }
    } else {
        if (same_CD) {
            for (int h = 0; h < nh; ++h) {
                const int sij = sh_ij[h];
                out_K[h] = (S0[sij] - 2.0 * Sw[sij] + Sw2[sij]) - (diag ? Smu[h] : 0.0);
            }
        } else {
            for (int h = 0; h < nh; ++h) {
                const int sj = sh_j[h], si = sh_i[h], sij = sh_ij[h];
                out_K[h] = cd_ij * Smu2[h] - (diag ? Smu[h] : 0.0) -
                           CD[i] * (Smu[sj] - Smuw[sj]) - CD[j] * (Smu[si] - Smuw[si]) +
                           (S0[sij] - 2.0 * Sw[sij] + Sw2[sij]);
            }
        }
    }
}

void build_bra_ss_e_tables(
    const md_eri::Shell& A,
    const md_eri::Shell& B,
    const SsPrimPair& bp,
    int dA_max, int dB_max,
    bool need_AA, bool need_AB, bool need_BB,
    double (&E0)[3][25 * 5],
    double (&EA)[3][25 * 6],
    double (&EB)[3][25 * 6],
    double (*EAA)[25 * 7],
    double (*EAB)[25 * 7],
    double (*EBB)[25 * 7]) noexcept
{
    const int la = A.l, lb = B.l, lab = la + lb;
    const int l1_ext = la + dA_max;
    const int l2_ext = lb + dB_max;
    const int nt0 = lab + 1;
    const int nt1 = lab + 2;
    const int nt2 = lab + 3;
    const double inv2p = 0.5 * bp.inv_zeta;
    const double two_a = 2.0 * bp.alpha;
    const double two_b = 2.0 * bp.beta;
    const double four_a2 = two_a * two_a;
    const double four_ab = two_a * two_b;
    const double four_b2 = two_b * two_b;

    for (int ax = 0; ax < 3; ++ax) {
        const auto axs = static_cast<std::size_t>(ax);
        const double PA = bp.P[ax] - A.center[axs];
        const double PB = bp.P[ax] - B.center[axs];
        double E_raw[7][7][13];
        E_raw[0][0][0] = 1.0;
        for (int i = 0; i < l1_ext; ++i) {
            for (int t = 0; t <= i + 1; ++t) {
                double v = (t > 0) ? (inv2p * E_raw[i][0][t - 1]) : 0.0;
                if (t <= i) v += PA * E_raw[i][0][t];
                if (t + 1 <= i) v += static_cast<double>(t + 1) * E_raw[i][0][t + 1];
                E_raw[i + 1][0][t] = v;
            }
        }
        for (int i = 0; i <= l1_ext; ++i) {
            for (int j = 0; j < l2_ext; ++j) {
                for (int t = 0; t <= i + j + 1; ++t) {
                    double v = (t > 0) ? (inv2p * E_raw[i][j][t - 1]) : 0.0;
                    if (t <= i + j) v += PB * E_raw[i][j][t];
                    if (t + 1 <= i + j) v += static_cast<double>(t + 1) * E_raw[i][j][t + 1];
                    E_raw[i][j + 1][t] = v;
                }
            }
        }
        for (int i = 0; i <= la; ++i) {
            for (int j = 0; j <= lb; ++j) {
                const int ij = i * (lb + 1) + j;
                const int b0 = ij * nt0;
                const int b1 = ij * nt1;
                const int b2 = ij * nt2;
                for (int t = 0; t <= i + j; ++t) E0[ax][b0 + t] = E_raw[i][j][t];
                if (dA_max >= 1) {
                    for (int t = 0; t <= i + j + 1; ++t) {
                        double v = (t <= i + 1 + j) ? (two_a * E_raw[i + 1][j][t]) : 0.0;
                        if (i > 0 && t <= i - 1 + j) {
                            v -= static_cast<double>(i) * E_raw[i - 1][j][t];
                        }
                        EA[ax][b1 + t] = v;
                    }
                }
                if (dB_max >= 1) {
                    for (int t = 0; t <= i + j + 1; ++t) {
                        double v = (t <= i + j + 1) ? (two_b * E_raw[i][j + 1][t]) : 0.0;
                        if (j > 0 && t <= i + j - 1) {
                            v -= static_cast<double>(j) * E_raw[i][j - 1][t];
                        }
                        EB[ax][b1 + t] = v;
                    }
                }
                if (need_AA) {
                    for (int t = 0; t <= i + j + 2; ++t) {
                        double v = (t <= i + 2 + j) ? (four_a2 * E_raw[i + 2][j][t]) : 0.0;
                        if (t <= i + j) {
                            v -= two_a * static_cast<double>(2 * i + 1) * E_raw[i][j][t];
                        }
                        if (i >= 2 && t <= i - 2 + j) {
                            v += static_cast<double>(i * (i - 1)) * E_raw[i - 2][j][t];
                        }
                        EAA[ax][b2 + t] = v;
                    }
                }
                if (need_AB) {
                    for (int t = 0; t <= i + j + 2; ++t) {
                        double v = (t <= i + 2 + j) ? (four_ab * E_raw[i + 1][j + 1][t]) : 0.0;
                        if (j >= 1 && t <= i + j) {
                            v -= two_a * static_cast<double>(j) * E_raw[i + 1][j - 1][t];
                        }
                        if (i >= 1 && t <= i + j) {
                            v -= two_b * static_cast<double>(i) * E_raw[i - 1][j + 1][t];
                        }
                        if (i >= 1 && j >= 1 && t <= i + j - 2) {
                            v += static_cast<double>(i * j) * E_raw[i - 1][j - 1][t];
                        }
                        EAB[ax][b2 + t] = v;
                    }
                }
                if (need_BB) {
                    for (int t = 0; t <= i + j + 2; ++t) {
                        double v = (t <= i + j + 2) ? (four_b2 * E_raw[i][j + 2][t]) : 0.0;
                        if (t <= i + j) {
                            v -= two_b * static_cast<double>(2 * j + 1) * E_raw[i][j][t];
                        }
                        if (j >= 2 && t <= i + j - 2) {
                            v += static_cast<double>(j * (j - 1)) * E_raw[i][j - 2][t];
                        }
                        EBB[ax][b2 + t] = v;
                    }
                }
            }
        }
    }
}

void finish_ss_side_blocks(
    const QuartetConfig& config,
    const SsSideContext& ctx,
    int nblocks,
    std::size_t out_size,
    double* const* block_ptrs,
    SsSideDerivScratch& scr)
{
    if (ctx.lab == 0) {
        for (int blk = 0; blk < nblocks; ++blk) {
            block_ptrs[blk][0] = config.prescale * scr.cart_acc[static_cast<std::size_t>(blk)];
        }
        return;
    }
    const std::array<int, 4> l_4d{ctx.la, ctx.lb, 0, 0};
    const std::array<ShellAxisMode, 4> modes_4d{
        config.axis_modes[static_cast<std::size_t>(ctx.orig[0])],
        config.axis_modes[static_cast<std::size_t>(ctx.orig[1])],
        ShellAxisMode::uniform_cartesian,
        ShellAxisMode::uniform_cartesian,
    };
    if (scr.batch_out.size() < static_cast<std::size_t>(nblocks) * out_size) {
        scr.batch_out.resize(static_cast<std::size_t>(nblocks) * out_size);
    }
    apply_global_xl_transform_batch_to_modes(
        l_4d, modes_4d, nblocks, config.prescale, scr.cart_acc.data(), scr.batch_out.data());
    for (int blk = 0; blk < nblocks; ++blk) {
        std::memcpy(
            block_ptrs[blk],
            scr.batch_out.data() + static_cast<std::size_t>(blk) * out_size,
            out_size * sizeof(double));
    }
}

}  // namespace

bool try_compute_hermite_ss_side_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out,
    SsSideDerivScratch& scr)
{
    if (eval_mask == 0) return true;
    SsSideContext ctx;
    if (!init_ss_side_context(config, shells, ctx)) return false;

    const md_eri::Shell& A = *ctx.A;
    const md_eri::Shell& B = *ctx.B;
    const md_eri::Shell& C = *ctx.C;
    const md_eri::Shell& D = *ctx.D;

    bool need_c[4]{};
    int block_idx[4][3];
    double* block_ptrs[12]{};
    int nblocks = 0;
    for (int s = 0; s < 4; ++s) {
        const int o = ctx.orig[s];
        for (int ax = 0; ax < 3; ++ax) {
            block_idx[s][ax] = -1;
            if ((eval_mask & (1u << o)) == 0) continue;
            double* p = out[static_cast<std::size_t>(3 * o + ax)];
            if (p != nullptr) {
                block_idx[s][ax] = nblocks;
                block_ptrs[nblocks++] = p;
                need_c[s] = true;
            }
        }
    }
    if (nblocks == 0) return true;

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(ctx.la, config.axis_modes[static_cast<std::size_t>(ctx.orig[0])])) *
        static_cast<std::size_t>(axis_output_dim(ctx.lb, config.axis_modes[static_cast<std::size_t>(ctx.orig[1])]));
    auto zero_all = [&]() {
        for (int b = 0; b < nblocks; ++b) std::fill_n(block_ptrs[b], out_size, 0.0);
    };

    if (config.kernel != nullptr && config.kernel->terms.empty()) {
        zero_all();
        return true;
    }

    phmd_pool_cache().begin();
    fill_ss_pairs_from_phmd(A, B, 1, config.precision, scr.bra_buf);
    if (scr.bra_buf.empty()) {
        zero_all();
        return true;
    }
    fill_ss_pairs_from_phmd(C, D, 1, config.precision, scr.ket_buf);
    if (scr.ket_buf.empty()) {
        zero_all();
        return true;
    }

    SsKetSimd4 ket_stk[32];
    const SsKetSimd4* ket_v = nullptr;
    const std::size_t nchunks = pack_ket_simd4(scr.ket_buf, ket_stk, 32u, scr.ket_simd_heap, ket_v);

    const PhmdCoreParams core = make_phmd_core_params(config);
    const double AB[3] = {
        ctx.ab_has_unit ? 0.0 : (A.center[0] - B.center[0]),
        ctx.ab_has_unit ? 0.0 : (A.center[1] - B.center[1]),
        ctx.ab_has_unit ? 0.0 : (A.center[2] - B.center[2]),
    };
    const double CD[3] = {
        ctx.cd_has_unit ? 0.0 : (C.center[0] - D.center[0]),
        ctx.cd_has_unit ? 0.0 : (C.center[1] - D.center[1]),
        ctx.cd_has_unit ? 0.0 : (C.center[2] - D.center[2]),
    };
    const bool same_CD = ctx.cd_has_unit || (CD[0] == 0.0 && CD[1] == 0.0 && CD[2] == 0.0);
    const bool need_ket = need_c[2] || need_c[3];

    const auto& H = ss_hermite_tables();
    const int la = ctx.la, lb = ctx.lb, lab = ctx.lab;
    const int L_tot = lab + 1;
    const int nh_0 = num_tetrahedral_hermite(lab);
    const int nh_tot = num_tetrahedral_hermite(L_tot);
    const int nAB = ncart(la) * ncart(lb);

    scr.cart_acc.assign(static_cast<std::size_t>(nblocks) * static_cast<std::size_t>(nAB), 0.0);
    const int n_S0 = (need_c[0] || need_c[1] || need_c[3]) ? nh_tot : 0;
    const int n_Sw = need_ket ? nh_tot : 0;
    const int n_Smu = (need_ket && !same_CD) ? nh_0 : 0;

    double S0[56]{}, Sw[56]{}, Smu[35]{};
    double E0[3][25 * 5], EA[3][25 * 6], EB[3][25 * 6];
    const int nt0 = lab + 1, nt1 = lab + 2;

    for (const auto& bp : scr.bra_buf) {
        accum_ket_ss_moments(
            bp, ket_v, nchunks, L_tot, H, core,
            S0, n_S0, Sw, n_Sw, nullptr, 0, Smu, n_Smu, nullptr, 0, nullptr, 0);

        if (lab == 0) {
            double* const dst_c = scr.cart_acc.data();
            const double g[2][3] = {
                {-bp.two_mu * AB[0], -bp.two_mu * AB[1], -bp.two_mu * AB[2]},
                { bp.two_mu * AB[0],  bp.two_mu * AB[1],  bp.two_mu * AB[2]},
            };
            const double w[2] = {bp.w1, 1.0 - bp.w1};
            for (int s = 0; s < 2; ++s) {
                if (!need_c[s]) continue;
                for (int ax = 0; ax < 3; ++ax) {
                    const int blk = block_idx[s][ax];
                    if (blk >= 0) dst_c[blk] += g[s][ax] * S0[0] + w[s] * S0[1 + ax];
                }
            }
            for (int s = 2; s < 4; ++s) {
                if (!need_c[s]) continue;
                for (int ax = 0; ax < 3; ++ax) {
                    const int blk = block_idx[s][ax];
                    if (blk < 0) continue;
                    double k0 = 0.0;
                    build_ket_ss_d1(s, ax, 1, same_CD, CD, H, S0, Sw, Smu, &k0);
                    dst_c[blk] += k0;
                }
            }
            continue;
        }

        build_bra_ss_e_tables(
            A, B, bp,
            need_c[0] ? 1 : 0, need_c[1] ? 1 : 0,
            false, false, false,
            E0, EA, EB, nullptr, nullptr, nullptr);

        for (int s = 0; s < 2; ++s) {
            if (!need_c[s]) continue;
            const auto& Ed = (s == 0) ? EA : EB;
            for (int ax = 0; ax < 3; ++ax) {
                const int blk = block_idx[s][ax];
                if (blk < 0) continue;
                contract_hermite_bra_1col(
                    la, lb,
                    ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                    ax == 0 ? Ed[0] : E0[0], ax == 0 ? nt1 : nt0,
                    ax == 1 ? Ed[1] : E0[1], ax == 1 ? nt1 : nt0,
                    ax == 2 ? Ed[2] : E0[2], ax == 2 ? nt1 : nt0,
                    S0, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
            }
        }
        for (int s = 2; s < 4; ++s) {
            if (!need_c[s]) continue;
            double K[35];
            for (int ax = 0; ax < 3; ++ax) {
                const int blk = block_idx[s][ax];
                if (blk < 0) continue;
                build_ket_ss_d1(s, ax, nh_0, same_CD, CD, H, S0, Sw, Smu, K);
                contract_hermite_bra_1col(
                    la, lb, 0, 0, 0,
                    E0[0], nt0, E0[1], nt0, E0[2], nt0,
                    K, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
            }
        }
    }

    finish_ss_side_blocks(config, ctx, nblocks, out_size, block_ptrs, scr);
    return true;
}

bool try_compute_hermite_ss_side_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 144>& out,
    SsSideDerivScratch& scr)
{
    if (eval_mask == 0) return true;
    SsSideContext ctx;
    if (!init_ss_side_context(config, shells, ctx)) return false;

    const md_eri::Shell& A = *ctx.A;
    const md_eri::Shell& B = *ctx.B;
    const md_eri::Shell& C = *ctx.C;
    const md_eri::Shell& D = *ctx.D;

    bool need_pair[4][4]{};
    int block_idx[12][12];
    for (int p = 0; p < 12; ++p)
        for (int q = 0; q < 12; ++q) block_idx[p][q] = -1;

    double* block_ptrs[78]{};
    int nblocks = 0;
    for (int s1 = 0; s1 < 4; ++s1) {
        const int o1 = ctx.orig[s1];
        if ((eval_mask & (1u << o1)) == 0) continue;
        for (int s2 = s1; s2 < 4; ++s2) {
            const int o2 = ctx.orig[s2];
            if ((eval_mask & (1u << o2)) == 0) continue;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                for (int ax2 = (s1 == s2 ? ax1 : 0); ax2 < 3; ++ax2) {
                    int p_o = 3 * o1 + ax1;
                    int q_o = 3 * o2 + ax2;
                    if (p_o > q_o) std::swap(p_o, q_o);
                    double* dst = out[static_cast<std::size_t>(p_o * 12 + q_o)];
                    if (dst != nullptr) {
                        block_idx[3 * s1 + ax1][3 * s2 + ax2] = nblocks;
                        block_ptrs[nblocks++] = dst;
                        need_pair[s1][s2] = true;
                    }
                }
            }
        }
    }
    if (nblocks == 0) return true;

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(ctx.la, config.axis_modes[static_cast<std::size_t>(ctx.orig[0])])) *
        static_cast<std::size_t>(axis_output_dim(ctx.lb, config.axis_modes[static_cast<std::size_t>(ctx.orig[1])]));
    auto zero_all = [&]() {
        for (int b = 0; b < nblocks; ++b) std::fill_n(block_ptrs[b], out_size, 0.0);
    };

    if (config.kernel != nullptr && config.kernel->terms.empty()) {
        zero_all();
        return true;
    }

    phmd_pool_cache().begin();
    fill_ss_pairs_from_phmd(A, B, 2, config.precision, scr.bra_buf);
    if (scr.bra_buf.empty()) {
        zero_all();
        return true;
    }
    fill_ss_pairs_from_phmd(C, D, 2, config.precision, scr.ket_buf);
    if (scr.ket_buf.empty()) {
        zero_all();
        return true;
    }

    SsKetSimd4 ket_stk[32];
    const SsKetSimd4* ket_v = nullptr;
    const std::size_t nchunks = pack_ket_simd4(scr.ket_buf, ket_stk, 32u, scr.ket_simd_heap, ket_v);

    const PhmdCoreParams core = make_phmd_core_params(config);
    const double AB[3] = {
        ctx.ab_has_unit ? 0.0 : (A.center[0] - B.center[0]),
        ctx.ab_has_unit ? 0.0 : (A.center[1] - B.center[1]),
        ctx.ab_has_unit ? 0.0 : (A.center[2] - B.center[2]),
    };
    const double CD[3] = {
        ctx.cd_has_unit ? 0.0 : (C.center[0] - D.center[0]),
        ctx.cd_has_unit ? 0.0 : (C.center[1] - D.center[1]),
        ctx.cd_has_unit ? 0.0 : (C.center[2] - D.center[2]),
    };
    const bool same_CD = ctx.cd_has_unit || (CD[0] == 0.0 && CD[1] == 0.0 && CD[2] == 0.0);

    const bool any_bra_bra = need_pair[0][0] || need_pair[0][1] || need_pair[1][1];
    const bool any_bra_ket_s[2] = {
        need_pair[0][2] || need_pair[1][2],
        need_pair[0][3] || need_pair[1][3],
    };
    const bool any_bra_ket = any_bra_ket_s[0] || any_bra_ket_s[1];
    const bool any_ket_ket = need_pair[2][2] || need_pair[2][3] || need_pair[3][3];
    const bool any_ket = any_bra_ket || any_ket_ket;

    const auto& H = ss_hermite_tables();
    const int la = ctx.la, lb = ctx.lb, lab = ctx.lab;
    const int L_tot = lab + 2;
    const int nh_0 = num_tetrahedral_hermite(lab);
    const int nh_1 = num_tetrahedral_hermite(lab + 1);
    const int nh_2 = num_tetrahedral_hermite(L_tot);
    const int nAB = ncart(la) * ncart(lb);

    scr.cart_acc.assign(static_cast<std::size_t>(nblocks) * static_cast<std::size_t>(nAB), 0.0);

    const int n_S0   = (any_bra_bra || any_bra_ket_s[1] || need_pair[3][3]) ? nh_2 : 0;
    const int n_Sw   = (any_bra_ket || need_pair[2][3] || need_pair[3][3]) ? nh_2 : 0;
    const int n_Sw2  = any_ket_ket ? nh_2 : 0;
    const int n_Smu  = ((!same_CD && any_ket) || any_ket_ket) ? (same_CD ? nh_0 : nh_1) : 0;
    const int n_Smuw = (!same_CD && any_ket_ket) ? nh_1 : 0;
    const int n_Smu2 = (!same_CD && any_ket_ket) ? nh_0 : 0;

    const int dA_max = need_pair[0][0] ? 2
                     : ((need_pair[0][1] || need_pair[0][2] || need_pair[0][3]) ? 1 : 0);
    const int dB_max = need_pair[1][1] ? 2
                     : ((need_pair[0][1] || need_pair[1][2] || need_pair[1][3]) ? 1 : 0);
    const int nt0 = lab + 1, nt1 = lab + 2, nt2 = lab + 3;

    double S0[84]{}, Sw[84]{}, Sw2[84]{}, Smu[56]{}, Smuw[56]{}, Smu2[35]{};
    double E0[3][25 * 5], EA[3][25 * 6], EB[3][25 * 6];
    double EAA[3][25 * 7], EAB[3][25 * 7], EBB[3][25 * 7];

    for (const auto& bp : scr.bra_buf) {
        accum_ket_ss_moments(
            bp, ket_v, nchunks, L_tot, H, core,
            S0, n_S0, Sw, n_Sw, Sw2, n_Sw2, Smu, n_Smu, Smuw, n_Smuw, Smu2, n_Smu2);

        if (lab == 0) {
            double* const dst_c = scr.cart_acc.data();
            const double g[2][3] = {
                {-bp.two_mu * AB[0], -bp.two_mu * AB[1], -bp.two_mu * AB[2]},
                { bp.two_mu * AB[0],  bp.two_mu * AB[1],  bp.two_mu * AB[2]},
            };
            const double w[2] = {bp.w1, 1.0 - bp.w1};

            for (int s1 = 0; s1 < 2; ++s1) {
                for (int s2 = s1; s2 < 2; ++s2) {
                    if (!need_pair[s1][s2]) continue;
                    const double sign12 = (s1 == s2) ? 1.0 : -1.0;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = (s1 == s2 ? i : 0); j < 3; ++j) {
                            const int blk = block_idx[3 * s1 + i][3 * s2 + j];
                            if (blk < 0) continue;
                            const int sij = 4 + hermite_pair_shift2_idx(i, j);
                            dst_c[blk] +=
                                (g[s1][i] * g[s2][j] - sign12 * (i == j ? bp.two_mu : 0.0)) * S0[0] +
                                g[s1][i] * w[s2] * S0[1 + j] +
                                w[s1] * g[s2][j] * S0[1 + i] +
                                (w[s1] * w[s2]) * S0[sij];
                        }
                    }
                }
            }
            for (int sk = 2; sk < 4; ++sk) {
                if (!any_bra_ket_s[sk - 2]) continue;
                double K1[3][4];
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    build_ket_ss_d1(sk, ax2, 4, same_CD, CD, H, S0, Sw, Smu, K1[ax2]);
                }
                for (int s1 = 0; s1 < 2; ++s1) {
                    if (!need_pair[s1][sk]) continue;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int blk = block_idx[3 * s1 + i][3 * sk + j];
                            if (blk >= 0) dst_c[blk] += g[s1][i] * K1[j][0] + w[s1] * K1[j][1 + i];
                        }
                    }
                }
            }
            for (int s1 = 2; s1 < 4; ++s1) {
                for (int s2 = s1; s2 < 4; ++s2) {
                    if (!need_pair[s1][s2]) continue;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = (s1 == s2 ? i : 0); j < 3; ++j) {
                            const int blk = block_idx[3 * s1 + i][3 * s2 + j];
                            if (blk < 0) continue;
                            double k2 = 0.0;
                            build_ket_ss_d2(
                                s1, s2, i, j, 1, same_CD, CD, H,
                                S0, Sw, Sw2, Smu, Smuw, Smu2, &k2);
                            dst_c[blk] += k2;
                        }
                    }
                }
            }
            continue;
        }

        build_bra_ss_e_tables(
            A, B, bp, dA_max, dB_max,
            need_pair[0][0], need_pair[0][1], need_pair[1][1],
            E0, EA, EB, EAA, EAB, EBB);

        // 1) Bra-Bra blocks (AA, AB, BB) against S0.
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = s1; s2 < 2; ++s2) {
                if (!need_pair[s1][s2]) continue;
                const auto& E_d1 = (s1 == 0) ? EA : EB;
                const auto& E_d2 = (s2 == 0) ? EA : EB;
                const auto& E_same = (s1 == 0 && s2 == 0) ? EAA : ((s1 == 1) ? EBB : EAB);
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    for (int ax2 = (s1 == s2 ? ax1 : 0); ax2 < 3; ++ax2) {
                        const int blk = block_idx[3 * s1 + ax1][3 * s2 + ax2];
                        if (blk < 0) continue;
                        int dx[3]{0, 0, 0};
                        const double* Ep[3]{E0[0], E0[1], E0[2]};
                        int nt_p[3]{nt0, nt0, nt0};
                        if (ax1 == ax2) {
                            dx[ax1] = 2;
                            Ep[ax1] = E_same[ax1];
                            nt_p[ax1] = nt2;
                        } else {
                            dx[ax1] = 1;
                            dx[ax2] = 1;
                            Ep[ax1] = E_d1[ax1];
                            Ep[ax2] = E_d2[ax2];
                            nt_p[ax1] = nt1;
                            nt_p[ax2] = nt1;
                        }
                        contract_hermite_bra_1col(
                            la, lb, dx[0], dx[1], dx[2],
                            Ep[0], nt_p[0], Ep[1], nt_p[1], Ep[2], nt_p[2],
                            S0, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }

        // 2) Bra-Ket cross blocks (AC, BC, AD, BD).
        for (int sk = 2; sk < 4; ++sk) {
            if (!any_bra_ket_s[sk - 2]) continue;
            double K1[3][56];
            for (int ax2 = 0; ax2 < 3; ++ax2) {
                build_ket_ss_d1(sk, ax2, nh_1, same_CD, CD, H, S0, Sw, Smu, K1[ax2]);
            }
            for (int s1 = 0; s1 < 2; ++s1) {
                if (!need_pair[s1][sk]) continue;
                const auto& Ed = (s1 == 0) ? EA : EB;
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    for (int ax2 = 0; ax2 < 3; ++ax2) {
                        const int blk = block_idx[3 * s1 + ax1][3 * sk + ax2];
                        if (blk < 0) continue;
                        contract_hermite_bra_1col(
                            la, lb,
                            ax1 == 0 ? 1 : 0, ax1 == 1 ? 1 : 0, ax1 == 2 ? 1 : 0,
                            ax1 == 0 ? Ed[0] : E0[0], ax1 == 0 ? nt1 : nt0,
                            ax1 == 1 ? Ed[1] : E0[1], ax1 == 1 ? nt1 : nt0,
                            ax1 == 2 ? Ed[2] : E0[2], ax1 == 2 ? nt1 : nt0,
                            K1[ax2], H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }

        // 3) Ket-Ket blocks (CC, CD, DD) against E0.
        for (int s1 = 2; s1 < 4; ++s1) {
            for (int s2 = s1; s2 < 4; ++s2) {
                if (!need_pair[s1][s2]) continue;
                double K2[35];
                for (int i = 0; i < 3; ++i) {
                    for (int j = (s1 == s2 ? i : 0); j < 3; ++j) {
                        const int blk = block_idx[3 * s1 + i][3 * s2 + j];
                        if (blk < 0) continue;
                        build_ket_ss_d2(
                            s1, s2, i, j, nh_0, same_CD, CD, H,
                            S0, Sw, Sw2, Smu, Smuw, Smu2, K2);
                        contract_hermite_bra_1col(
                            la, lb, 0, 0, 0,
                            E0[0], nt0, E0[1], nt0, E0[2], nt0,
                            K2, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }
    }

    finish_ss_side_blocks(config, ctx, nblocks, out_size, block_ptrs, scr);
    return true;
}

}  // namespace libaoint::engine::detail
