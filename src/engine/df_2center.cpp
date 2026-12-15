// SPDX-License-Identifier: Apache-2.0

#include "df_2center.hpp"

#include "axis_transform.hpp"
#include "boys_eval.hpp"
#include "boys_exact_simd.hpp"
#include "engine_scratch.hpp"
#include "hermite.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "simd.hpp"
#include "two_body_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

constexpr int kMaxDfL = 3 * kGeneralMaxL;      // 24 (covers 2c d0-d2 and 3c d0 up to l=8)
constexpr int kMaxDfSlots = 96;                // max Hermite slots for l <= 8 (<= 95)
constexpr int kMaxDfDim = 48;                  // max output dim for l <= 8 (ncart(8) = 45)
constexpr int kMaxDfSpCount = kGeneralMaxL / 2 + 1;  // 5

constexpr int kMaxDfHermite = num_tetrahedral_hermite(kMaxDfL);  // 2925
constexpr int kMaxDfSimdHermite = num_tetrahedral_hermite(kBoysMaxM);  // 816

using Df2cHermiteTables = TetrahedralHermiteTables<kMaxDfL>;

const Df2cHermiteTables& df2c_hermite_tables()
{
    return tetrahedral_hermite_tables<kMaxDfL>();
}

struct SingleCenterHermiteShell {
    int dim_out = 1;
    int min_sp = 0;
    int num_sp = 1;
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sp_idx;
        unsigned int h_off;
    };
    std::vector<TuvSlot> tuv_slots;
    // CSR row -> slot contractions (bra and ket share identical sparsity)
    std::vector<int> row_ptr;
    std::vector<unsigned short> col_slot;
    std::vector<double> bra_coef;
    std::vector<double> ket_coef;
};

const SingleCenterHermiteShell& single_center_hermite_shell(int l, ShellAxisMode mode)
{
    static const auto all_tables = [] {
        std::array<std::array<SingleCenterHermiteShell, 4>, kGeneralMaxL + 1> tbl{};
        double e1d[kGeneralMaxL + 1][kGeneralMaxL + 1]{};
        e1d[0][0] = 1.0;
        for (int i = 0; i < kGeneralMaxL; ++i) {
            for (int t = 0; t <= i + 1; ++t) {
                double val = 0.0;
                if (t > 0) val += e1d[i][t - 1];
                if (t + 1 <= i) val += static_cast<double>(t + 1) * e1d[i][t + 1];
                e1d[i + 1][t] = val;
            }
        }

        const auto& ftab = fused_transform_tables();
        const ShellAxisMode modes[4] = {
            ShellAxisMode::uniform_cartesian,
            ShellAxisMode::xl_cartesian,
            ShellAxisMode::pure_standard,
            ShellAxisMode::pure_gaussian,
        };
        for (int am = 0; am <= kGeneralMaxL; ++am) {
            const int nc = ncart(am);
            std::vector<std::array<int, 3>> comps;
            for (int lx = am; lx >= 0; --lx) {
                for (int ly = am - lx; ly >= 0; --ly) {
                    comps.push_back({lx, ly, am - lx - ly});
                }
            }
            for (int mi = 0; mi < 4; ++mi) {
                const ShellAxisMode m = modes[mi];
                auto& sh = tbl[static_cast<std::size_t>(am)][static_cast<std::size_t>(mi)];
                sh.dim_out = axis_output_dim(am, m);
                sh.row_ptr.resize(static_cast<std::size_t>(sh.dim_out + 1), 0);

                int slot_of_tuv[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
                for (int a = 0; a <= am; ++a)
                    for (int b = 0; b <= am; ++b)
                        for (int c = 0; c <= am; ++c) slot_of_tuv[a][b][c] = -1;

                for (int row = 0; row < sh.dim_out; ++row) {
                    sh.row_ptr[static_cast<std::size_t>(row)] =
                        static_cast<int>(sh.col_slot.size());
                    double acc[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1]{};
                    for (int c = 0; c < nc; ++c) {
                        double w = 0.0;
                        if (m == ShellAxisMode::xl_cartesian) {
                            w = (row == c) ? 1.0 : 0.0;
                        } else if (m == ShellAxisMode::uniform_cartesian) {
                            w = (row == c)
                                    ? ftab.corr[static_cast<std::size_t>(am)][static_cast<std::size_t>(c)]
                                    : 0.0;
                        } else if (m == ShellAxisMode::pure_standard) {
                            w = (am == 0)
                                    ? 1.0
                                    : ftab.dense_std[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        } else {
                            w = (am == 0)
                                    ? 1.0
                                    : ftab.dense_gauss[static_cast<std::size_t>(am)][static_cast<std::size_t>(row * nc + c)];
                        }
                        if (w == 0.0) continue;
                        const int lx = comps[static_cast<std::size_t>(c)][0];
                        const int ly = comps[static_cast<std::size_t>(c)][1];
                        const int lz = comps[static_cast<std::size_t>(c)][2];
                        for (int t = lx & 1; t <= lx; t += 2) {
                            const double wt = w * e1d[lx][t];
                            for (int u = ly & 1; u <= ly; u += 2) {
                                const double wtu = wt * e1d[ly][u];
                                for (int v = lz & 1; v <= lz; v += 2) {
                                    acc[t][u][v] += wtu * e1d[lz][v];
                                }
                            }
                        }
                    }
                    for (int t = 0; t <= am; ++t) {
                        for (int u = 0; t + u <= am; ++u) {
                            for (int v = 0; t + u + v <= am; ++v) {
                                const double val = acc[t][u][v];
                                if (std::abs(val) < 1.0e-15) continue;
                                const auto sp = static_cast<unsigned char>((am + t + u + v) / 2);
                                int sl = slot_of_tuv[t][u][v];
                                if (sl < 0) {
                                    sl = static_cast<int>(sh.tuv_slots.size());
                                    slot_of_tuv[t][u][v] = sl;
                                    const unsigned int hoff =
                                        static_cast<unsigned int>(
                                            (t * (kMaxDfL + 1) + u) * (kMaxDfL + 1) + v);
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp,
                                        hoff});
                                }
                                const double ksign = (((t + u + v) & 1) != 0) ? -1.0 : 1.0;
                                sh.col_slot.push_back(static_cast<unsigned short>(sl));
                                sh.bra_coef.push_back(val);
                                sh.ket_coef.push_back(ksign * val);
                            }
                        }
                    }
                }
                sh.row_ptr[static_cast<std::size_t>(sh.dim_out)] =
                    static_cast<int>(sh.col_slot.size());

                if (sh.tuv_slots.empty()) {
                    sh.min_sp = 0;
                    sh.num_sp = 1;
                } else {
                    int lo = am, hi = 0;
                    for (const auto& sl : sh.tuv_slots) {
                        lo = std::min(lo, static_cast<int>(sl.sp_idx));
                        hi = std::max(hi, static_cast<int>(sl.sp_idx));
                    }
                    sh.min_sp = lo;
                    sh.num_sp = hi - lo + 1;
                    for (auto& sl : sh.tuv_slots) {
                        sl.sp_idx = static_cast<unsigned char>(sl.sp_idx - lo);
                    }
                }
            }
        }
        return tbl;
    }();
    if (l < 0 || l > kGeneralMaxL) {
        throw std::out_of_range("libaoint: single_center_hermite_shell angular momentum out of range");
    }
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
}

inline void eval_boys_df(double T, int L, double* F) noexcept
{
    if (L < 0) return;
    if (std::isnan(T)) [[unlikely]] {
        for (int m = 0; m <= L; ++m) F[m] = T;
        return;
    }
    if (T < 0.0) T = 0.0;
    if (L <= kBoysMaxM) [[likely]] {
        boys_func_exact_scalar(T, L, F);
    } else {
        boys_core_integrals(T, L, F);
    }
}

inline const double* build_df2c_hermite_scalar(
    int L,
    const double* __restrict__ G,
    const double* __restrict__ PQ,
    const Df2cHermiteTables& H,
    double* __restrict__ r_a,
    double* __restrict__ r_b) noexcept
{
    const double px = PQ[0], py = PQ[1], pz = PQ[2];
    if (L == 0) {
        r_a[0] = G[0];
        return r_a;
    }
    if (L == 1) {
        const double g1 = G[1];
        r_a[0] = G[0];
        r_a[1] = px * g1;
        r_a[2] = py * g1;
        r_a[3] = pz * g1;
        return r_a;
    }
    if (L == 2) {
        const double g1 = G[1], g2 = G[2];
        const double pxg2 = px * g2, pyg2 = py * g2, pzg2 = pz * g2;
        r_a[0] = G[0];
        r_a[1] = px * g1;
        r_a[2] = py * g1;
        r_a[3] = pz * g1;
        r_a[4] = px * pxg2 + g1;
        r_a[5] = px * pyg2;
        r_a[6] = px * pzg2;
        r_a[7] = py * pyg2 + g1;
        r_a[8] = py * pzg2;
        r_a[9] = pz * pzg2 + g1;
        return r_a;
    }
    if (L == 3) {
        const double g1 = G[1], g2 = G[2], g3 = G[3];
        const double px2g3 = (px * px) * g3, py2g3 = (py * py) * g3, pz2g3 = (pz * pz) * g3;
        r_a[0] = G[0];
        r_a[1] = px * g1;
        r_a[2] = py * g1;
        r_a[3] = pz * g1;
        r_a[4] = px * (px * g2) + g1;
        r_a[5] = (px * py) * g2;
        r_a[6] = (px * pz) * g2;
        r_a[7] = py * (py * g2) + g1;
        r_a[8] = (py * pz) * g2;
        r_a[9] = pz * (pz * g2) + g1;
        r_a[10] = px * (px2g3 + 3.0 * g2);
        r_a[11] = py * (px2g3 + g2);
        r_a[12] = pz * (px2g3 + g2);
        r_a[13] = px * (py2g3 + g2);
        r_a[14] = (px * py * pz) * g3;
        r_a[15] = px * (pz2g3 + g2);
        r_a[16] = py * (py2g3 + 3.0 * g2);
        r_a[17] = pz * (py2g3 + g2);
        r_a[18] = py * (pz2g3 + g2);
        r_a[19] = pz * (pz2g3 + 3.0 * g2);
        return r_a;
    }
    return eval_tetrahedral_hermite_r(L, H, G, PQ, r_a, r_b);
}

inline double pow_half_inv(double coef, double inv, int min_sp) noexcept
{
    double pref = coef * inv;
    const double h = 0.5 * inv;
    switch (min_sp) {
    case 0: return pref;
    case 1: return pref * h;
    case 2: { const double h2 = h * h; return pref * h2; }
    case 3: { const double h2 = h * h; return pref * (h2 * h); }
    case 4: { const double h2 = h * h; return pref * (h2 * h2); }
    default:
        for (int k = 0; k < min_sp; ++k) pref *= h;
        return pref;
    }
}

// Lean-stack (< 14 KiB) fast path for uncontracted 1x1 harmonic DF 2-centre
// d0 integrals (`nblocks == 1`, `L <= kBoysMaxM`, `single_sp == true`).
bool try_df2c_uncontracted_d0_fast(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    const Df2cShiftBlock& blk)
{
    if (config.kernel != nullptr || P.primitives.size() != 1u || Q.primitives.size() != 1u) {
        return false;
    }
    const int L = P.l + Q.l + blk.dt + blk.du + blk.dv;
    if (L < 0 || L > kBoysMaxM) return false;

    const auto& pa = P.primitives[0];
    const auto& qb = Q.primitives[0];
    if (!(pa.exponent > 0.0) || !(qb.exponent > 0.0)) return false;

    // Ultra-fast (s | s) d0 closed form without table lookups.
    if (L == 0 && P.l == 0 && Q.l == 0) {
        if (blk.dst == nullptr) return true;
        if (std::abs(pa.coefficient) < config.precision ||
            std::abs(qb.coefficient) < config.precision ||
            blk.scale == 0.0) {
            blk.dst[0] = 0.0;
            return true;
        }
        double full_scale = config.full_scale;
        double erf_scale = config.erf_scale;
        double omega = config.omega;
        const bool plain_coul = (erf_scale == 0.0 && full_scale == 1.0);
        const double omega2 = plain_coul ? 0.0 : normalize_rsh_scales(full_scale, erf_scale, omega);
        const bool has_full = (full_scale != 0.0);
        const bool has_lr = (erf_scale != 0.0 && omega2 > 0.0);
        if (!has_full && !has_lr) {
            blk.dst[0] = 0.0;
            return true;
        }
        const double invP = (P.single_prim_inv_exp > 0.0) ? P.single_prim_inv_exp : (1.0 / pa.exponent);
        const double invQ = (Q.single_prim_inv_exp > 0.0) ? Q.single_prim_inv_exp : (1.0 / qb.exponent);
        const double inv_ze = 1.0 / (pa.exponent + qb.exponent);
        const double rho = (pa.exponent * qb.exponent) * inv_ze;
        const double dx = P.center[0] - Q.center[0];
        const double dy = P.center[1] - Q.center[1];
        const double dz = P.center[2] - Q.center[2];
        const double T = rho * (dx * dx + dy * dy + dz * dz);
        double f0 = 0.0;
        double f_tmp = 0.0;
        if (has_full) {
            eval_boys_df(T, 0, &f_tmp);
            f0 += full_scale * f_tmp;
        }
        if (has_lr) {
            const double theta2 = omega2 / (omega2 + rho);
            eval_boys_df(theta2 * T, 0, &f_tmp);
            f0 += (erf_scale * std::sqrt(theta2)) * f_tmp;
        }
        const double pref =
            kTwoPi52 * (pa.coefficient * invP) * (qb.coefficient * invQ) * std::sqrt(inv_ze);
        blk.dst[0] = blk.scale * pref * f0;
        return true;
    }

    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    if (shP.num_sp != 1 || shQ.num_sp != 1) return false;
    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    if (nSlotP > 48 || nSlotQ > 48 || dimQ > 20) return false;

    if (blk.dst == nullptr) return true;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;
    if (std::abs(pa.coefficient) < config.precision ||
        std::abs(qb.coefficient) < config.precision ||
        blk.scale == 0.0) {
        std::fill_n(blk.dst, out_size, 0.0);
        return true;
    }

    double full_scale = config.full_scale;
    double erf_scale = config.erf_scale;
    double omega = config.omega;
    const bool plain_coul = (erf_scale == 0.0 && full_scale == 1.0);
    const double omega2 = plain_coul ? 0.0 : normalize_rsh_scales(full_scale, erf_scale, omega);
    const bool has_full = (full_scale != 0.0);
    const bool has_lr = (erf_scale != 0.0 && omega2 > 0.0);
    if (!has_full && !has_lr) {
        std::fill_n(blk.dst, out_size, 0.0);
        return true;
    }

    const double invP = (P.single_prim_inv_exp > 0.0) ? P.single_prim_inv_exp : (1.0 / pa.exponent);
    const double invQ = (Q.single_prim_inv_exp > 0.0) ? Q.single_prim_inv_exp : (1.0 / qb.exponent);
    const double prefP = pow_half_inv(pa.coefficient, invP, shP.min_sp);
    const double prefQ = pow_half_inv(qb.coefficient, invQ, shQ.min_sp);
    const double inv_ze = 1.0 / (pa.exponent + qb.exponent);
    const double rho = (pa.exponent * qb.exponent) * inv_ze;
    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
    const double base_pref = kTwoPi52 * prefP * prefQ * std::sqrt(inv_ze);

    double G[kBoysMaxM + 1];
    if (plain_coul) [[likely]] {
        eval_boys_df(T, L, G);
    } else {
        for (int m = 0; m <= L; ++m) G[m] = 0.0;
        double F_tmp[kBoysMaxM + 1];
        if (has_full) {
            eval_boys_df(T, L, F_tmp);
            for (int m = 0; m <= L; ++m) G[m] += full_scale * F_tmp[m];
        }
        if (has_lr) {
            const double theta2 = omega2 / (omega2 + rho);
            eval_boys_df(theta2 * T, L, F_tmp);
            double s = erf_scale * std::sqrt(theta2);
            for (int m = 0; m <= L; ++m) {
                G[m] += s * F_tmp[m];
                s *= theta2;
            }
        }
    }
    double fac = base_pref;
    const double neg2r = -2.0 * rho;
    for (int m = 0; m <= L; ++m) {
        G[m] *= fac;
        fac *= neg2r;
    }

    const auto& H = df2c_hermite_tables();
    double r_a[kMaxDfSimdHermite];
    double r_b[kMaxDfSimdHermite];
    const double* __restrict__ R = build_df2c_hermite_scalar(L, G, PQ, H, r_a, r_b);

    const int* __restrict__ p_rptr = shP.row_ptr.data();
    const unsigned short* __restrict__ p_slot = shP.col_slot.data();
    const double* __restrict__ p_bcoef = shP.bra_coef.data();
    const int* __restrict__ q_rptr = shQ.row_ptr.data();
    const unsigned short* __restrict__ q_slot = shQ.col_slot.data();
    const double* __restrict__ q_kcoef = shQ.ket_coef.data();
    const auto* __restrict__ p_slots = shP.tuv_slots.data();
    const auto* __restrict__ q_slots = shQ.tuv_slots.data();
    const short* __restrict__ H_flat = &H.index[blk.dt][blk.du][blk.dv];

    double mid_buf[48 * 20];
    Vec4d ket_v4[48];
    double ket_s[48];

    int sp = 0;
    for (; sp + 4 <= nSlotP; sp += 4) {
        const short* __restrict__ h0 = H_flat + p_slots[sp + 0].h_off;
        const short* __restrict__ h1 = H_flat + p_slots[sp + 1].h_off;
        const short* __restrict__ h2 = H_flat + p_slots[sp + 2].h_off;
        const short* __restrict__ h3 = H_flat + p_slots[sp + 3].h_off;
        for (int sq = 0; sq < nSlotQ; ++sq) {
            const unsigned int qoff = q_slots[sq].h_off;
            ket_v4[sq] = Vec4d::make(R[h0[qoff]], R[h1[qoff]], R[h2[qoff]], R[h3[qoff]]);
        }
        double* __restrict__ m0 = mid_buf + static_cast<std::size_t>(sp + 0) * dimQ;
        double* __restrict__ m1 = mid_buf + static_cast<std::size_t>(sp + 1) * dimQ;
        double* __restrict__ m2 = mid_buf + static_cast<std::size_t>(sp + 2) * dimQ;
        double* __restrict__ m3 = mid_buf + static_cast<std::size_t>(sp + 3) * dimQ;
        for (int rq = 0; rq < dimQ; ++rq) {
            const int kb = q_rptr[rq];
            const int ke = q_rptr[rq + 1];
            Vec4d acc(0.0);
            for (int k = kb; k < ke; ++k) {
                acc = vec4_fmadd(Vec4d(q_kcoef[k]), ket_v4[q_slot[k]], acc);
            }
            alignas(32) double lanes[4];
            acc.store(lanes);
            m0[rq] = lanes[0];
            m1[rq] = lanes[1];
            m2[rq] = lanes[2];
            m3[rq] = lanes[3];
        }
    }
    for (; sp < nSlotP; ++sp) {
        const short* __restrict__ h0 = H_flat + p_slots[sp].h_off;
        for (int sq = 0; sq < nSlotQ; ++sq) {
            ket_s[sq] = R[h0[q_slots[sq].h_off]];
        }
        double* __restrict__ mrow = mid_buf + static_cast<std::size_t>(sp) * dimQ;
        for (int rq = 0; rq < dimQ; ++rq) {
            double acc = 0.0;
            const int ke = q_rptr[rq + 1];
            for (int k = q_rptr[rq]; k < ke; ++k) {
                acc += q_kcoef[k] * ket_s[q_slot[k]];
            }
            mrow[rq] = acc;
        }
    }

    double* __restrict__ dst = blk.dst;
    const double bscale = blk.scale;
    for (int rp = 0; rp < dimP; ++rp) {
        double* __restrict__ drow = dst + static_cast<std::size_t>(rp) * dimQ;
        const int kb = p_rptr[rp];
        const int ke = p_rptr[rp + 1];
        if (kb == ke) {
            for (int rq = 0; rq < dimQ; ++rq) drow[rq] = 0.0;
            continue;
        }
        const double c0 = bscale * p_bcoef[kb];
        const double* __restrict__ m0 = mid_buf + static_cast<std::size_t>(p_slot[kb]) * dimQ;
        int rq = 0;
        if (dimQ >= 4) {
            const Vec4d vc0(c0);
            for (; rq + 4 <= dimQ; rq += 4) {
                Vec4d acc = vc0 * Vec4d::loadu(m0 + rq);
                for (int k = kb + 1; k < ke; ++k) {
                    const Vec4d vck(bscale * p_bcoef[k]);
                    const double* __restrict__ mk =
                        mid_buf + static_cast<std::size_t>(p_slot[k]) * dimQ;
                    acc = vec4_fmadd(vck, Vec4d::loadu(mk + rq), acc);
                }
                acc.storeu(drow + rq);
            }
        }
        for (; rq < dimQ; ++rq) {
            double acc = c0 * m0[rq];
            for (int k = kb + 1; k < ke; ++k) {
                acc += (bscale * p_bcoef[k]) *
                       mid_buf[static_cast<std::size_t>(p_slot[k]) * dimQ + rq];
            }
            drow[rq] = acc;
        }
    }
    return true;
}

// Lean-stack (< 22 KiB) fast path for uncontracted 1x1 harmonic DF 2-centre
// d1/d2 blocks (`nblocks >= 2`, `L <= kBoysMaxM`, `single_sp == true`).
bool try_df2c_uncontracted_multi_fast(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks)
{
    if (nblocks < 2 || nblocks > 24 || config.kernel != nullptr ||
        P.primitives.size() != 1u || Q.primitives.size() != 1u) {
        return false;
    }
    const int L = P.l + Q.l + deriv_order;
    if (L < 0 || L > kBoysMaxM) return false;

    for (int b = 1; b < nblocks; ++b) {
        if (blocks[b].dst == nullptr) continue;
        for (int b0 = 0; b0 < b; ++b0) {
            if (blocks[b0].dst == blocks[b].dst) return false;
        }
    }

    const auto& pa = P.primitives[0];
    const auto& qb = Q.primitives[0];
    if (!(pa.exponent > 0.0) || !(qb.exponent > 0.0)) return false;

    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    if (shP.num_sp != 1 || shQ.num_sp != 1) return false;
    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t mid_sz = static_cast<std::size_t>(nSlotP) * dimQ;
    if (nSlotP > 48 || nSlotQ > 48 || mid_sz > 640u) return false;

    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;
    if (std::abs(pa.coefficient) < config.precision ||
        std::abs(qb.coefficient) < config.precision) {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
        return true;
    }

    double full_scale = config.full_scale;
    double erf_scale = config.erf_scale;
    double omega = config.omega;
    const bool plain_coul = (erf_scale == 0.0 && full_scale == 1.0);
    const double omega2 = plain_coul ? 0.0 : normalize_rsh_scales(full_scale, erf_scale, omega);
    const bool has_full = (full_scale != 0.0);
    const bool has_lr = (erf_scale != 0.0 && omega2 > 0.0);
    if (!has_full && !has_lr) {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
        return true;
    }

    int uniq_idx[24]{};
    int n_uniq = 0;
    int dup_blk[24]{};
    int dup_src[24]{};
    int n_dup = 0;
    for (int b = 0; b < nblocks; ++b) {
        const auto& blk = blocks[b];
        if (blk.dst == nullptr) continue;
        if (blk.scale == 0.0) {
            std::fill_n(blk.dst, out_size, 0.0);
            continue;
        }
        int found = -1;
        for (int u = 0; u < n_uniq; ++u) {
            const auto& ub = blocks[uniq_idx[u]];
            if (ub.dt == blk.dt && ub.du == blk.du && ub.dv == blk.dv) {
                found = uniq_idx[u];
                break;
            }
        }
        if (found >= 0) {
            dup_blk[n_dup] = b;
            dup_src[n_dup] = found;
            ++n_dup;
        } else {
            uniq_idx[n_uniq++] = b;
        }
    }
    if (n_uniq == 0) return true;
    if (n_uniq == 1) {
        if (!try_df2c_uncontracted_d0_fast(config, P, Q, blocks[uniq_idx[0]])) return false;
        for (int d = 0; d < n_dup; ++d) {
            const auto& blk = blocks[dup_blk[d]];
            const auto& ref = blocks[dup_src[d]];
            const double ratio = blk.scale / ref.scale;
            for (std::size_t k = 0; k < out_size; ++k) blk.dst[k] = ratio * ref.dst[k];
        }
        return true;
    }

    const double invP = (P.single_prim_inv_exp > 0.0) ? P.single_prim_inv_exp : (1.0 / pa.exponent);
    const double invQ = (Q.single_prim_inv_exp > 0.0) ? Q.single_prim_inv_exp : (1.0 / qb.exponent);
    const double prefP = pow_half_inv(pa.coefficient, invP, shP.min_sp);
    const double prefQ = pow_half_inv(qb.coefficient, invQ, shQ.min_sp);
    const double inv_ze = 1.0 / (pa.exponent + qb.exponent);
    const double rho = (pa.exponent * qb.exponent) * inv_ze;
    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
    const double base_pref = kTwoPi52 * prefP * prefQ * std::sqrt(inv_ze);

    double G[kBoysMaxM + 1];
    if (plain_coul) [[likely]] {
        eval_boys_df(T, L, G);
    } else {
        for (int m = 0; m <= L; ++m) G[m] = 0.0;
        double F_tmp[kBoysMaxM + 1];
        if (has_full) {
            eval_boys_df(T, L, F_tmp);
            for (int m = 0; m <= L; ++m) G[m] += full_scale * F_tmp[m];
        }
        if (has_lr) {
            const double theta2 = omega2 / (omega2 + rho);
            eval_boys_df(theta2 * T, L, F_tmp);
            double s = erf_scale * std::sqrt(theta2);
            for (int m = 0; m <= L; ++m) {
                G[m] += s * F_tmp[m];
                s *= theta2;
            }
        }
    }
    double fac = base_pref;
    const double neg2r = -2.0 * rho;
    for (int m = 0; m <= L; ++m) {
        G[m] *= fac;
        fac *= neg2r;
    }

    const auto& H = df2c_hermite_tables();
    double r_a[kMaxDfSimdHermite];
    double r_b[kMaxDfSimdHermite];
    const double* __restrict__ R = build_df2c_hermite_scalar(L, G, PQ, H, r_a, r_b);

    const int* __restrict__ p_rptr = shP.row_ptr.data();
    const unsigned short* __restrict__ p_slot = shP.col_slot.data();
    const double* __restrict__ p_bcoef = shP.bra_coef.data();
    const int* __restrict__ q_rptr = shQ.row_ptr.data();
    const unsigned short* __restrict__ q_slot = shQ.col_slot.data();
    const double* __restrict__ q_kcoef = shQ.ket_coef.data();
    const auto* __restrict__ p_slots = shP.tuv_slots.data();
    const auto* __restrict__ q_slots = shQ.tuv_slots.data();

    Vec4d mid_v[640];
    Vec4d ket_v[48];

    for (int u0 = 0; u0 < n_uniq; u0 += 4) {
        const int clen = std::min(4, n_uniq - u0);
        const Df2cShiftBlock* cb[4];
        alignas(32) double sc_arr[4]{};
        const short* h_blk[4];
        for (int l = 0; l < 4; ++l) {
            const int bi = uniq_idx[u0 + (l < clen ? l : 0)];
            cb[l] = &blocks[bi];
            sc_arr[l] = (l < clen) ? cb[l]->scale : 0.0;
            h_blk[l] = &H.index[cb[l]->dt][cb[l]->du][cb[l]->dv];
        }
        const Vec4d scale_v = Vec4d::load(sc_arr);

        for (int sp = 0; sp < nSlotP; ++sp) {
            const unsigned int poff = p_slots[sp].h_off;
            const short* __restrict__ hp0 = h_blk[0] + poff;
            const short* __restrict__ hp1 = h_blk[1] + poff;
            const short* __restrict__ hp2 = h_blk[2] + poff;
            const short* __restrict__ hp3 = h_blk[3] + poff;
            for (int sq = 0; sq < nSlotQ; ++sq) {
                const unsigned int qoff = q_slots[sq].h_off;
                ket_v[sq] = Vec4d::make(R[hp0[qoff]], R[hp1[qoff]], R[hp2[qoff]], R[hp3[qoff]]);
            }
            Vec4d* __restrict__ mrow = mid_v + static_cast<std::size_t>(sp) * dimQ;
            for (int rq = 0; rq < dimQ; ++rq) {
                Vec4d acc(0.0);
                const int ke = q_rptr[rq + 1];
                for (int k = q_rptr[rq]; k < ke; ++k) {
                    acc = vec4_fmadd(Vec4d(q_kcoef[k]), ket_v[q_slot[k]], acc);
                }
                mrow[rq] = acc;
            }
        }

        for (int rp = 0; rp < dimP; ++rp) {
            const int kb = p_rptr[rp];
            const int ke = p_rptr[rp + 1];
            const std::size_t roff = static_cast<std::size_t>(rp) * dimQ;
            if (kb == ke) {
                for (int l = 0; l < clen; ++l) std::fill_n(cb[l]->dst + roff, dimQ, 0.0);
                continue;
            }
            for (int rq = 0; rq < dimQ; ++rq) {
                Vec4d acc = Vec4d(p_bcoef[kb]) * mid_v[static_cast<std::size_t>(p_slot[kb]) * dimQ + rq];
                for (int k = kb + 1; k < ke; ++k) {
                    acc = vec4_fmadd(Vec4d(p_bcoef[k]),
                                     mid_v[static_cast<std::size_t>(p_slot[k]) * dimQ + rq], acc);
                }
                alignas(32) double vals[4];
                (acc * scale_v).store(vals);
                for (int l = 0; l < clen; ++l) {
                    cb[l]->dst[roff + static_cast<std::size_t>(rq)] = vals[l];
                }
            }
        }
    }

    for (int d = 0; d < n_dup; ++d) {
        const auto& blk = blocks[dup_blk[d]];
        const auto& ref = blocks[dup_src[d]];
        double* __restrict__ dst = blk.dst;
        const double* __restrict__ src = ref.dst;
        const double ratio = blk.scale / ref.scale;
        if (ratio == 1.0) {
            std::memcpy(dst, src, out_size * sizeof(double));
        } else if (ratio == -1.0) {
            for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
        } else {
            for (std::size_t k = 0; k < out_size; ++k) dst[k] = ratio * src[k];
        }
    }
    return true;
}

PHMD_NOINLINE void compute_df_2center_blocks_general(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks)
{
    if (nblocks <= 0) return;
    if (P.l < 0 || P.l > kGeneralMaxL || Q.l < 0 || Q.l > kGeneralMaxL || deriv_order < 0) {
        throw std::length_error(
            "libaoint: 2-center ERI angular momentum out of supported range");
    }
    const int L = P.l + Q.l + deriv_order;
    if (L > kMaxDfL) {
        throw std::length_error(
            "libaoint: 2-center ERI total Hermite order out of supported range");
    }

    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;

    const bool has_kernel = (config.kernel != nullptr);
    double full_scale = config.full_scale;
    double erf_scale = config.erf_scale;
    double omega = config.omega;
    const double omega2 = has_kernel ? 0.0 : normalize_rsh_scales(full_scale, erf_scale, omega);
    const bool has_full = (!has_kernel && full_scale != 0.0);
    const bool has_lr = (!has_kernel && erf_scale != 0.0 && omega2 > 0.0);
    if (!has_kernel && !has_full && !has_lr) {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
        return;
    }

    struct Prim1c {
        double exp;
        double pref_sp0;
        double rel_pow[kMaxDfSpCount];
    };
    Prim1c primP[64], primQ[64];
    std::vector<Prim1c> primP_vec, primQ_vec;
    Prim1c* p_list = primP;
    Prim1c* q_list = primQ;
    int nP = 0, nQ = 0;
    if (P.primitives.size() > 64) {
        primP_vec.resize(P.primitives.size());
        p_list = primP_vec.data();
    }
    if (Q.primitives.size() > 64) {
        primQ_vec.resize(Q.primitives.size());
        q_list = primQ_vec.data();
    }
    for (const auto& pr : P.primitives) {
        if (!(pr.exponent > 0.0) || std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        const double half_inv = 0.5 * inv;
        double pref = pr.coefficient * inv;
        for (int k = 0; k < shP.min_sp; ++k) pref *= half_inv;
        auto& dst_p = p_list[nP++];
        dst_p.exp = pr.exponent;
        dst_p.pref_sp0 = pref;
        dst_p.rel_pow[0] = 1.0;
        for (int k = 1; k < shP.num_sp; ++k) dst_p.rel_pow[k] = dst_p.rel_pow[k - 1] * half_inv;
    }
    for (const auto& pr : Q.primitives) {
        if (!(pr.exponent > 0.0) || std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        const double half_inv = 0.5 * inv;
        double pref = pr.coefficient * inv;
        for (int k = 0; k < shQ.min_sp; ++k) pref *= half_inv;
        auto& dst_q = q_list[nQ++];
        dst_q.exp = pr.exponent;
        dst_q.pref_sp0 = pref;
        dst_q.rel_pow[0] = 1.0;
        for (int k = 1; k < shQ.num_sp; ++k) dst_q.rel_pow[k] = dst_q.rel_pow[k - 1] * half_inv;
    }
    if (nP == 0 || nQ == 0) {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
        return;
    }

    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double PQ2 = PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2];

    const auto& H = df2c_hermite_tables();
    const int nHerm = num_tetrahedral_hermite(L);
    const int num_sp_P = shP.num_sp;
    const int num_sp_Q = shQ.num_sp;
    const int num_sp_pairs = num_sp_P * num_sp_Q;
    const bool single_sp = (num_sp_pairs == 1);
    const int nPairs = nP * nQ;

    double r_a[kMaxDfHermite];
    double r_b[kMaxDfHermite];
    const double* R_contracted = nullptr;

    struct MultiSpScratch {
        std::vector<double> r_sp;
        std::vector<Vec4d> r_sp_v;
        std::vector<Vec4d> mid_v;
    };
    auto& mscr = engine_scratch_slot<ScratchSlot::Df2cMultiSp, MultiSpScratch>();

    if (nPairs == 1) {
        const auto& pp = p_list[0];
        const auto& pq = q_list[0];
        const double inv_ze = 1.0 / (pp.exp + pq.exp);
        const double rho = pp.exp * pq.exp * inv_ze;
        const double T = rho * PQ2;
        const double base_pref = kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze);

        double G[kMaxDfL + 1]{};
        double F_tmp[kMaxDfL + 1];
        if (has_kernel) {
            kernel_core_integrals(*config.kernel, rho, T, L, G);
        } else {
            if (has_full) {
                eval_boys_df(T, L, F_tmp);
                for (int m = 0; m <= L; ++m) G[m] += full_scale * F_tmp[m];
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                eval_boys_df(theta2 * T, L, F_tmp);
                double s = erf_scale * std::sqrt(theta2);
                for (int m = 0; m <= L; ++m) {
                    G[m] += s * F_tmp[m];
                    s *= theta2;
                }
            }
        }
        double fac = base_pref;
        const double neg2r = -2.0 * rho;
        for (int m = 0; m <= L; ++m) {
            G[m] *= fac;
            fac *= neg2r;
        }

        const double* cur = build_df2c_hermite_scalar(L, G, PQ, H, r_a, r_b);
        if (single_sp) {
            R_contracted = cur;
        } else {
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (mscr.r_sp.size() < total_h) mscr.r_sp.resize(total_h);
            double* dst_sp = mscr.r_sp.data();
            for (int kp = 0; kp < num_sp_P; ++kp) {
                const double wp = pp.rel_pow[kp];
                for (int kq = 0; kq < num_sp_Q; ++kq) {
                    const double w = wp * pq.rel_pow[kq];
                    double* slice = dst_sp + static_cast<std::size_t>(kp * num_sp_Q + kq) * nHerm;
                    for (int h = 0; h < nHerm; ++h) slice[h] = w * cur[h];
                }
            }
            R_contracted = dst_sp;
        }
    } else if (!has_kernel && L <= kBoysMaxM) {
        // 4-pair AVX2 SIMD batching across primitive pairs (ip, iq).
        Vec4d r_va[kMaxDfSimdHermite];
        Vec4d r_vb[kMaxDfSimdHermite];
        Vec4d r_acc_single[kMaxDfSimdHermite];
        Vec4d* r_acc_v = nullptr;
        if (single_sp) {
            for (int h = 0; h < nHerm; ++h) r_acc_single[h] = Vec4d(0.0);
            r_acc_v = r_acc_single;
        } else {
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (mscr.r_sp_v.size() < total_h) mscr.r_sp_v.resize(total_h);
            r_acc_v = mscr.r_sp_v.data();
            for (std::size_t i = 0; i < total_h; ++i) r_acc_v[i] = Vec4d(0.0);
        }

        const Vec4d pq_v[3] = {Vec4d(PQ[0]), Vec4d(PQ[1]), Vec4d(PQ[2])};

        int batch_ip[4]{}, batch_iq[4]{};
        int lane = 0;

        auto flush_batch = [&](int nvalid) {
            alignas(32) double rho_arr[4];
            alignas(32) double T_arr[4];
            alignas(32) double pref_arr[4];

            for (int l = 0; l < 4; ++l) {
                const int idx = (l < nvalid) ? l : 0;
                const auto& pp = p_list[batch_ip[idx]];
                const auto& pq = q_list[batch_iq[idx]];
                const double inv_ze = 1.0 / (pp.exp + pq.exp);
                const double rho = pp.exp * pq.exp * inv_ze;
                rho_arr[l] = rho;
                T_arr[l] = rho * PQ2;
                pref_arr[l] = (l < nvalid)
                                  ? (kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze))
                                  : 0.0;
            }

            Vec4d G_v[kBoysMaxM + 1];
            eval_rsh_boys_scaled_vec4(
                L, Vec4d::load(rho_arr), Vec4d::load(T_arr), Vec4d::load(pref_arr),
                has_full, full_scale, has_lr, erf_scale, omega2, G_v);

            Vec4d* cur_v = eval_tetrahedral_hermite_r(L, H, G_v, pq_v, r_va, r_vb);

            if (single_sp) {
                for (int h = 0; h < nHerm; ++h) r_acc_v[h] += cur_v[h];
            } else {
                for (int kp = 0; kp < num_sp_P; ++kp) {
                    for (int kq = 0; kq < num_sp_Q; ++kq) {
                        alignas(32) double w_arr[4]{};
                        for (int l = 0; l < nvalid; ++l) {
                            w_arr[l] = p_list[batch_ip[l]].rel_pow[kp] *
                                       q_list[batch_iq[l]].rel_pow[kq];
                        }
                        const Vec4d w_v = Vec4d::load(w_arr);
                        Vec4d* slice = r_acc_v + static_cast<std::size_t>(kp * num_sp_Q + kq) * nHerm;
                        for (int h = 0; h < nHerm; ++h) slice[h] += w_v * cur_v[h];
                    }
                }
            }
        };

        for (int ip = 0; ip < nP; ++ip) {
            for (int iq = 0; iq < nQ; ++iq) {
                batch_ip[lane] = ip;
                batch_iq[lane] = iq;
                if (++lane == 4) {
                    flush_batch(4);
                    lane = 0;
                }
            }
        }
        if (lane > 0) flush_batch(lane);

        if (single_sp) {
            for (int h = 0; h < nHerm; ++h) r_a[h] = hsum(r_acc_v[h]);
            R_contracted = r_a;
        } else {
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (mscr.r_sp.size() < total_h) mscr.r_sp.resize(total_h);
            double* dst_sp = mscr.r_sp.data();
            for (std::size_t i = 0; i < total_h; ++i) dst_sp[i] = hsum(r_acc_v[i]);
            R_contracted = dst_sp;
        }
    } else {
        // Multi-pair general kernel or L > kBoysMaxM scalar accumulation.
        const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
        if (mscr.r_sp.size() < total_h) mscr.r_sp.resize(total_h);
        double* dst_sp = mscr.r_sp.data();
        std::memset(dst_sp, 0, total_h * sizeof(double));

        for (int ip = 0; ip < nP; ++ip) {
            const auto& pp = p_list[ip];
            for (int iq = 0; iq < nQ; ++iq) {
                const auto& pq = q_list[iq];
                const double inv_ze = 1.0 / (pp.exp + pq.exp);
                const double rho = pp.exp * pq.exp * inv_ze;
                const double T = rho * PQ2;
                const double base_pref = kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze);

                double G[kMaxDfL + 1]{};
                double F_tmp[kMaxDfL + 1];
                if (has_kernel) {
                    kernel_core_integrals(*config.kernel, rho, T, L, G);
                } else {
                    if (has_full) {
                        eval_boys_df(T, L, F_tmp);
                        for (int m = 0; m <= L; ++m) G[m] += full_scale * F_tmp[m];
                    }
                    if (has_lr) {
                        const double theta2 = omega2 / (omega2 + rho);
                        eval_boys_df(theta2 * T, L, F_tmp);
                        double s = erf_scale * std::sqrt(theta2);
                        for (int m = 0; m <= L; ++m) {
                            G[m] += s * F_tmp[m];
                            s *= theta2;
                        }
                    }
                }
                double fac = base_pref;
                const double neg2r = -2.0 * rho;
                for (int m = 0; m <= L; ++m) {
                    G[m] *= fac;
                    fac *= neg2r;
                }

                const double* cur = build_df2c_hermite_scalar(L, G, PQ, H, r_a, r_b);
                if (single_sp) {
                    for (int h = 0; h < nHerm; ++h) dst_sp[h] += cur[h];
                } else {
                    for (int kp = 0; kp < num_sp_P; ++kp) {
                        const double wp = pp.rel_pow[kp];
                        for (int kq = 0; kq < num_sp_Q; ++kq) {
                            const double w = wp * pq.rel_pow[kq];
                            double* slice =
                                dst_sp + static_cast<std::size_t>(kp * num_sp_Q + kq) * nHerm;
                            for (int h = 0; h < nHerm; ++h) slice[h] += w * cur[h];
                        }
                    }
                }
            }
        }
        R_contracted = dst_sp;
    }

    // Check whether all destination pointers are distinct (always true for
    // Engine and Evaluator; guarded so hypothetical aliased callers accumulate).
    bool distinct_dsts = true;
    for (int b = 1; b < nblocks && distinct_dsts; ++b) {
        if (blocks[b].dst == nullptr) continue;
        for (int b0 = 0; b0 < b; ++b0) {
            if (blocks[b0].dst == blocks[b].dst) {
                distinct_dsts = false;
                break;
            }
        }
    }
    if (!distinct_dsts) {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
    }

    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    const int* __restrict__ p_rptr = shP.row_ptr.data();
    const unsigned short* __restrict__ p_slot = shP.col_slot.data();
    const double* __restrict__ p_bcoef = shP.bra_coef.data();
    const int* __restrict__ q_rptr = shQ.row_ptr.data();
    const unsigned short* __restrict__ q_slot = shQ.col_slot.data();
    const double* __restrict__ q_kcoef = shQ.ket_coef.data();

    double mid_buf[kMaxDfSlots * kMaxDfDim];
    double ket_val[kMaxDfSlots];

    if (distinct_dsts && nblocks >= 2) {
        int uniq_idx[24]{};
        int n_uniq = 0;
        int dup_blk[24]{};
        int dup_src[24]{};
        int n_dup = 0;

        for (int b = 0; b < nblocks; ++b) {
            const auto& blk = blocks[b];
            if (blk.dst == nullptr) continue;
            if (blk.scale == 0.0) {
                std::fill_n(blk.dst, out_size, 0.0);
                continue;
            }
            int found = -1;
            for (int u = 0; u < n_uniq; ++u) {
                const auto& ub = blocks[uniq_idx[u]];
                if (ub.dt == blk.dt && ub.du == blk.du && ub.dv == blk.dv) {
                    found = uniq_idx[u];
                    break;
                }
            }
            if (found >= 0) {
                dup_blk[n_dup] = b;
                dup_src[n_dup] = found;
                ++n_dup;
            } else if (n_uniq < 24) {
                uniq_idx[n_uniq++] = b;
            }
        }

        if (n_uniq >= 2 && (n_uniq + n_dup <= 24)) {
            const std::size_t mid_sz = static_cast<std::size_t>(nSlotP) * dimQ;
            Vec4d mid_v_stk[640];
            Vec4d* mid_v = mid_v_stk;
            if (mid_sz > 640u) {
                if (mscr.mid_v.size() < mid_sz) mscr.mid_v.resize(mid_sz);
                mid_v = mscr.mid_v.data();
            }
            Vec4d ket_v[kMaxDfSlots];

            for (int u0 = 0; u0 < n_uniq; u0 += 4) {
                const int clen = std::min(4, n_uniq - u0);
                const Df2cShiftBlock* cb[4];
                alignas(32) double sc_arr[4]{};
                for (int l = 0; l < 4; ++l) {
                    const int bi = uniq_idx[u0 + (l < clen ? l : 0)];
                    cb[l] = &blocks[bi];
                    sc_arr[l] = (l < clen) ? cb[l]->scale : 0.0;
                }
                const Vec4d scale_v = Vec4d::load(sc_arr);

                for (int sp = 0; sp < nSlotP; ++sp) {
                    const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                    const int bt0 = tp.t + cb[0]->dt, bu0 = tp.u + cb[0]->du, bv0 = tp.v + cb[0]->dv;
                    const int bt1 = tp.t + cb[1]->dt, bu1 = tp.u + cb[1]->du, bv1 = tp.v + cb[1]->dv;
                    const int bt2 = tp.t + cb[2]->dt, bu2 = tp.u + cb[2]->du, bv2 = tp.v + cb[2]->dv;
                    const int bt3 = tp.t + cb[3]->dt, bu3 = tp.u + cb[3]->du, bv3 = tp.v + cb[3]->dv;
                    if (single_sp) {
                        for (int sq = 0; sq < nSlotQ; ++sq) {
                            const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                            ket_v[sq] = Vec4d::make(
                                R_contracted[H.index[bt0 + tq.t][bu0 + tq.u][bv0 + tq.v]],
                                R_contracted[H.index[bt1 + tq.t][bu1 + tq.u][bv1 + tq.v]],
                                R_contracted[H.index[bt2 + tq.t][bu2 + tq.u][bv2 + tq.v]],
                                R_contracted[H.index[bt3 + tq.t][bu3 + tq.u][bv3 + tq.v]]);
                        }
                    } else {
                        const std::size_t p_off = static_cast<std::size_t>(tp.sp_idx) * num_sp_Q;
                        for (int sq = 0; sq < nSlotQ; ++sq) {
                            const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                            const double* Rs = R_contracted + (p_off + tq.sp_idx) * nHerm;
                            ket_v[sq] = Vec4d::make(
                                Rs[H.index[bt0 + tq.t][bu0 + tq.u][bv0 + tq.v]],
                                Rs[H.index[bt1 + tq.t][bu1 + tq.u][bv1 + tq.v]],
                                Rs[H.index[bt2 + tq.t][bu2 + tq.u][bv2 + tq.v]],
                                Rs[H.index[bt3 + tq.t][bu3 + tq.u][bv3 + tq.v]]);
                        }
                    }

                    Vec4d* __restrict__ mrow = mid_v + static_cast<std::size_t>(sp) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) {
                        Vec4d acc(0.0);
                        const int ke = q_rptr[rq + 1];
                        for (int k = q_rptr[rq]; k < ke; ++k) {
                            acc = vec4_fmadd(Vec4d(q_kcoef[k]), ket_v[q_slot[k]], acc);
                        }
                        mrow[rq] = acc;
                    }
                }

                for (int rp = 0; rp < dimP; ++rp) {
                    const int kb = p_rptr[rp];
                    const int ke = p_rptr[rp + 1];
                    const std::size_t roff = static_cast<std::size_t>(rp) * dimQ;
                    if (kb == ke) {
                        for (int l = 0; l < clen; ++l) {
                            std::fill_n(cb[l]->dst + roff, dimQ, 0.0);
                        }
                        continue;
                    }
                    for (int rq = 0; rq < dimQ; ++rq) {
                        Vec4d acc =
                            Vec4d(p_bcoef[kb]) *
                            mid_v[static_cast<std::size_t>(p_slot[kb]) * dimQ + rq];
                        for (int k = kb + 1; k < ke; ++k) {
                            acc = vec4_fmadd(
                                Vec4d(p_bcoef[k]),
                                mid_v[static_cast<std::size_t>(p_slot[k]) * dimQ + rq],
                                acc);
                        }
                        alignas(32) double vals[4];
                        (acc * scale_v).store(vals);
                        for (int l = 0; l < clen; ++l) {
                            cb[l]->dst[roff + static_cast<std::size_t>(rq)] = vals[l];
                        }
                    }
                }
            }

            for (int d = 0; d < n_dup; ++d) {
                const auto& blk = blocks[dup_blk[d]];
                const auto& ref = blocks[dup_src[d]];
                double* __restrict__ dst = blk.dst;
                const double* __restrict__ src = ref.dst;
                const double ratio = blk.scale / ref.scale;
                if (ratio == 1.0) {
                    std::memcpy(dst, src, out_size * sizeof(double));
                } else if (ratio == -1.0) {
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
                } else {
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] = ratio * src[k];
                }
            }
            return;
        }
    }

    for (int b = 0; b < nblocks; ++b) {
        const auto& blk = blocks[b];
        if (blk.dst == nullptr) continue;
        if (blk.scale == 0.0) {
            if (distinct_dsts) std::fill_n(blk.dst, out_size, 0.0);
            continue;
        }

        if (distinct_dsts) {
            int dup_of = -1;
            for (int b0 = 0; b0 < b; ++b0) {
                if (blocks[b0].dst != nullptr && blocks[b0].scale != 0.0 &&
                    blocks[b0].dt == blk.dt && blocks[b0].du == blk.du &&
                    blocks[b0].dv == blk.dv) {
                    dup_of = b0;
                    break;
                }
            }
            if (dup_of >= 0) {
                double* __restrict__ dst = blk.dst;
                const double* __restrict__ src = blocks[dup_of].dst;
                const double ratio = blk.scale / blocks[dup_of].scale;
                if (ratio == 1.0) {
                    std::memcpy(dst, src, out_size * sizeof(double));
                } else if (ratio == -1.0) {
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
                } else {
                    for (std::size_t k = 0; k < out_size; ++k) dst[k] = ratio * src[k];
                }
                continue;
            }
        }

        for (int sp = 0; sp < nSlotP; ++sp) {
            const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
            const int bt = tp.t + blk.dt;
            const int bu = tp.u + blk.du;
            const int bv = tp.v + blk.dv;
            if (single_sp) {
                for (int sq = 0; sq < nSlotQ; ++sq) {
                    const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                    ket_val[sq] = R_contracted[H.index[bt + tq.t][bu + tq.u][bv + tq.v]];
                }
            } else {
                const std::size_t p_off = static_cast<std::size_t>(tp.sp_idx) * num_sp_Q;
                for (int sq = 0; sq < nSlotQ; ++sq) {
                    const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                    const double* R_slice = R_contracted + (p_off + tq.sp_idx) * nHerm;
                    ket_val[sq] = R_slice[H.index[bt + tq.t][bu + tq.u][bv + tq.v]];
                }
            }

            double* __restrict__ mrow = mid_buf + static_cast<std::size_t>(sp) * dimQ;
            for (int rq = 0; rq < dimQ; ++rq) {
                double acc = 0.0;
                const int ke = q_rptr[rq + 1];
                for (int k = q_rptr[rq]; k < ke; ++k) {
                    acc += q_kcoef[k] * ket_val[q_slot[k]];
                }
                mrow[rq] = acc;
            }
        }

        double* __restrict__ dst = blk.dst;
        const double bscale = blk.scale;
        if (distinct_dsts) {
            for (int rp = 0; rp < dimP; ++rp) {
                double* __restrict__ drow = dst + static_cast<std::size_t>(rp) * dimQ;
                const int kb = p_rptr[rp];
                const int ke = p_rptr[rp + 1];
                if (kb == ke) {
                    for (int rq = 0; rq < dimQ; ++rq) drow[rq] = 0.0;
                    continue;
                }
                const double c0 = bscale * p_bcoef[kb];
                const double* __restrict__ m0 = mid_buf + static_cast<std::size_t>(p_slot[kb]) * dimQ;
                for (int rq = 0; rq < dimQ; ++rq) drow[rq] = c0 * m0[rq];
                for (int k = kb + 1; k < ke; ++k) {
                    const double ck = bscale * p_bcoef[k];
                    const double* __restrict__ mk =
                        mid_buf + static_cast<std::size_t>(p_slot[k]) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) drow[rq] += ck * mk[rq];
                }
            }
        } else {
            for (int rp = 0; rp < dimP; ++rp) {
                double* __restrict__ drow = dst + static_cast<std::size_t>(rp) * dimQ;
                const int ke = p_rptr[rp + 1];
                for (int k = p_rptr[rp]; k < ke; ++k) {
                    const double ck = bscale * p_bcoef[k];
                    const double* __restrict__ mk =
                        mid_buf + static_cast<std::size_t>(p_slot[k]) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) drow[rq] += ck * mk[rq];
                }
            }
        }
    }
}

}  // namespace

void compute_df_2center_blocks(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    const md_eri::Shell& Q,
    int deriv_order,
    const Df2cShiftBlock* blocks,
    int nblocks)
{
    if (nblocks <= 0) return;
    if (P.l >= 0 && P.l <= kGeneralMaxL && Q.l >= 0 && Q.l <= kGeneralMaxL && deriv_order >= 0)
        [[likely]] {
        if (nblocks == 1 && deriv_order == (blocks[0].dt + blocks[0].du + blocks[0].dv)) {
            if (try_df2c_uncontracted_d0_fast(config, P, Q, blocks[0])) return;
        } else if (nblocks >= 2) {
            bool shifts_bounded = true;
            for (int b = 0; b < nblocks; ++b) {
                if (blocks[b].dt < 0 || blocks[b].du < 0 || blocks[b].dv < 0 ||
                    blocks[b].dt + blocks[b].du + blocks[b].dv > deriv_order) {
                    shifts_bounded = false;
                    break;
                }
            }
            if (shifts_bounded &&
                try_df2c_uncontracted_multi_fast(config, P, Q, deriv_order, blocks, nblocks)) {
                return;
            }
        }
    }
    compute_df_2center_blocks_general(config, P, Q, deriv_order, blocks, nblocks);
}

namespace {

struct Df3cScratch {
    HermitePairExpansion ket;
    std::vector<double> Y_herm, Y_slots, Y_ij_out, p_ij_buf, K1;
    std::vector<Vec4d> R_v, Rnext_v;
    std::array<std::vector<double>, 4> R_lanes;
};

Df3cScratch& df3c_scratch()
{
    return engine_scratch_slot<ScratchSlot::Df3c, Df3cScratch>();
}

}  // namespace

void compute_df_3center(
    const QuartetConfig& config,
    const md_eri::Shell& P,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_i,
    ShellAxisMode mode_i,
    const md_eri::Shell& s_j,
    ShellAxisMode mode_j,
    bool p_on_bra,
    double* out)
{
    const int lP = P.l, li = s_i.l, lj = s_j.l;
    const int L = lP + li + lj;
    if (lP < 0 || lP > kGeneralMaxL || li < 0 || li > kGeneralMaxL ||
        lj < 0 || lj > kGeneralMaxL || L > kMaxDfL) {
        throw std::length_error("libaoint: 3-center ERI angular momentum out of supported range");
    }

    const auto& shP = single_center_hermite_shell(lP, mode_P);
    const int dimP = shP.dim_out;
    const int dim_i = axis_output_dim(li, mode_i);
    const int dim_j = axis_output_dim(lj, mode_j);
    const std::size_t dim_ij = static_cast<std::size_t>(dim_i) * dim_j;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dim_ij;

    const bool has_kernel = (config.kernel != nullptr);
    double full_scale = config.full_scale;
    double erf_scale = config.erf_scale;
    double omega = config.omega;
    const double omega2 = has_kernel ? 0.0 : normalize_rsh_scales(full_scale, erf_scale, omega);
    const bool has_full = (!has_kernel && full_scale != 0.0);
    const bool has_lr = (!has_kernel && erf_scale != 0.0 && omega2 > 0.0);
    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    if ((!has_kernel && !has_full && !has_lr) || nSlotP == 0) {
        std::fill_n(out, out_size, 0.0);
        return;
    }

    struct Prim1c {
        double exp;
        double pref_sp0;
        double rel_pow[kMaxDfSpCount];
    };
    Prim1c primP_stk[64];
    std::vector<Prim1c> primP_vec;
    Prim1c* p_list = primP_stk;
    if (P.primitives.size() > 64u) {
        primP_vec.resize(P.primitives.size());
        p_list = primP_vec.data();
    }
    int nP = 0;
    for (const auto& pr : P.primitives) {
        if (!(pr.exponent > 0.0) || std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        const double half_inv = 0.5 * inv;
        double pref = pr.coefficient * inv;
        for (int k = 0; k < shP.min_sp; ++k) pref *= half_inv;
        auto& dst_p = p_list[nP++];
        dst_p.exp = pr.exponent;
        dst_p.pref_sp0 = pref;
        dst_p.rel_pow[0] = 1.0;
        for (int k = 1; k < shP.num_sp; ++k) dst_p.rel_pow[k] = dst_p.rel_pow[k - 1] * half_inv;
    }
    if (nP == 0) {
        std::fill_n(out, out_size, 0.0);
        return;
    }

    Df3cScratch& scr = df3c_scratch();
    const auto& H = df2c_hermite_tables();
    const int nh_P = num_tetrahedral_hermite(lP);
    const int nh_tot = num_tetrahedral_hermite(L);

    // Fast path for (P | s, s): reuses cached Rys primitive pairs for (s_i, s_j)
    // and accumulates Vec4d Hermite integrals directly without E-table building
    // or 3-stage ket contraction.
    if (li == 0 && lj == 0 && L <= kBoysMaxM) {
        rys_pool_cache().begin();
        const std::span<const RysPairWork> kpairs = rys_pool(s_i, s_j, config.precision);
        if (kpairs.empty()) {
            std::fill_n(out, out_size, 0.0);
            return;
        }
        const double P0 = P.center[0], P1 = P.center[1], P2 = P.center[2];
        Vec4d r_va[kMaxDfSimdHermite];
        Vec4d r_vb[kMaxDfSimdHermite];
        Vec4d y_acc_v[kMaxDfSimdHermite];
        double y_slots_ss[kMaxDfSlots]{};

        for (int ip = 0; ip < nP; ++ip) {
            const auto& pp = p_list[ip];
            const double p_exp = pp.exp;
            const double p_pref = pp.pref_sp0;
            for (int h = 0; h < nh_P; ++h) y_acc_v[h] = Vec4d(0.0);

            for (std::size_t ik0 = 0; ik0 < kpairs.size(); ik0 += 4) {
                const int nvalid = static_cast<int>(std::min<std::size_t>(4, kpairs.size() - ik0));
                alignas(32) double rho_arr[4];
                alignas(32) double T_arr[4];
                alignas(32) double scale_arr[4];
                alignas(32) double pq_arr[3][4];

                for (int lane = 0; lane < 4; ++lane) {
                    const auto& kp = kpairs[ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0)];
                    const double q = kp.pair.zeta;
                    const double inv_pq = 1.0 / (p_exp + q);
                    const double rho = p_exp * q * inv_pq;
                    const double dx = P0 - kp.pair.center[0];
                    const double dy = P1 - kp.pair.center[1];
                    const double dz = P2 - kp.pair.center[2];
                    rho_arr[lane] = rho;
                    T_arr[lane] = rho * (dx * dx + dy * dy + dz * dz);
                    pq_arr[0][lane] = dx;
                    pq_arr[1][lane] = dy;
                    pq_arr[2][lane] = dz;
                    scale_arr[lane] =
                        (lane < nvalid)
                            ? (kTwoPi52 * p_pref * (kp.coef * kp.pair.exp_scale / q) *
                               std::sqrt(inv_pq))
                            : 0.0;
                }

                const Vec4d rho_v = Vec4d::load(rho_arr);
                const Vec4d T_v = Vec4d::load(T_arr);
                const Vec4d pref_v = Vec4d::load(scale_arr);
                Vec4d G_v[kBoysMaxM + 1];
                if (has_kernel) {
                    const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
                    kernel_core_integrals_phmd4(*config.kernel, rho_v, T_v, L, G_v);
                    Vec4d fac = pref_v;
                    for (int m = 0; m <= L; ++m) {
                        G_v[m] *= fac;
                        fac *= neg2r_v;
                    }
                } else {
                    eval_rsh_boys_scaled_vec4(
                        L, rho_v, T_v, pref_v,
                        has_full, full_scale, has_lr, erf_scale, omega2, G_v);
                }
                const Vec4d pq_v[3] = {
                    Vec4d::load(pq_arr[0]),
                    Vec4d::load(pq_arr[1]),
                    Vec4d::load(pq_arr[2]),
                };
                Vec4d* cur_v = eval_tetrahedral_hermite_r(L, H, G_v, pq_v, r_va, r_vb);
                for (int h = 0; h < nh_P; ++h) y_acc_v[h] += cur_v[h];
            }

            double y_h[kMaxDfSimdHermite];
            for (int h = 0; h < nh_P; ++h) y_h[h] = hsum(y_acc_v[h]);
            for (int sp = 0; sp < nSlotP; ++sp) {
                const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                y_slots_ss[sp] += pp.rel_pow[tp.sp_idx] * y_h[H.index[tp.t][tp.u][tp.v]];
            }
        }

        const int* __restrict__ p_rptr = shP.row_ptr.data();
        const unsigned short* __restrict__ p_slot = shP.col_slot.data();
        const double* __restrict__ p_bcoef = shP.bra_coef.data();
        for (int rp = 0; rp < dimP; ++rp) {
            double acc = 0.0;
            const int ke = p_rptr[rp + 1];
            for (int k = p_rptr[rp]; k < ke; ++k) {
                acc += p_bcoef[k] * y_slots_ss[p_slot[k]];
            }
            out[rp] = config.prescale * acc;
        }
        return;
    }

    build_hermite_pair_expansion(
        s_i, s_j, config.precision,
        /*keep_unsigned_e=*/false, /*reject_zero_exp_sum=*/false, scr.ket);
    if (scr.ket.npair == 0) {
        std::fill_n(out, out_size, 0.0);
        return;
    }
    const std::size_t n_ij_cart =
        static_cast<std::size_t>(ncart(li)) * static_cast<std::size_t>(ncart(lj));

    const std::size_t yh_sz = static_cast<std::size_t>(nh_P) * n_ij_cart;
    const std::size_t ys_sz = static_cast<std::size_t>(nSlotP) * n_ij_cart;
    const std::size_t yij_sz = static_cast<std::size_t>(nSlotP) * dim_ij;
    const std::size_t k1_sz = static_cast<std::size_t>(lP + 1) * (L + 1) * (L + 1);
    if (scr.Y_herm.size() < yh_sz) scr.Y_herm.resize(yh_sz);
    if (scr.Y_slots.size() < ys_sz) scr.Y_slots.resize(ys_sz);
    if (scr.Y_ij_out.size() < yij_sz) scr.Y_ij_out.resize(yij_sz);
    if (scr.K1.size() < k1_sz) scr.K1.resize(k1_sz);
    if (scr.ket.npair >= 2) {
        const auto nht = static_cast<std::size_t>(nh_tot);
        if (scr.R_v.size() < nht) {
            scr.R_v.resize(nht);
            scr.Rnext_v.resize(nht);
            for (int l = 0; l < 4; ++l) scr.R_lanes[static_cast<std::size_t>(l)].resize(nht);
        }
    }

    const bool direct_single_p = (nP == 1 && shP.num_sp == 1);
    if (!direct_single_p) {
        std::memset(scr.Y_slots.data(), 0, ys_sz * sizeof(double));
    }

    const double P0 = P.center[0], P1 = P.center[1], P2 = P.center[2];
    double r_a[kMaxDfHermite];
    double r_b[kMaxDfHermite];
    double G_stk[kMaxDfL + 1];
    double F_tmp[kMaxDfL + 1];

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        const double p_exp = pp.exp;
        const double p_pref = pp.pref_sp0;
        std::memset(scr.Y_herm.data(), 0, yh_sz * sizeof(double));

        if (scr.ket.npair == 1 || L > kBoysMaxM) {
            for (std::size_t ik = 0; ik < scr.ket.npair; ++ik) {
                const double q = scr.ket.p[ik];
                const double inv_pq = 1.0 / (p_exp + q);
                const double rho = p_exp * q * inv_pq;
                const double PQ[3] = {
                    P0 - scr.ket.centre[3 * ik],
                    P1 - scr.ket.centre[3 * ik + 1],
                    P2 - scr.ket.centre[3 * ik + 2],
                };
                const double T = rho * (PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2]);
                if (has_kernel) {
                    kernel_core_integrals(*config.kernel, rho, T, L, G_stk);
                } else {
                    for (int m = 0; m <= L; ++m) G_stk[m] = 0.0;
                    if (has_full) {
                        eval_boys_df(T, L, F_tmp);
                        for (int m = 0; m <= L; ++m) G_stk[m] += full_scale * F_tmp[m];
                    }
                    if (has_lr) {
                        const double theta2 = omega2 / (omega2 + rho);
                        eval_boys_df(theta2 * T, L, F_tmp);
                        double s = erf_scale * std::sqrt(theta2);
                        for (int m = 0; m <= L; ++m) {
                            G_stk[m] += s * F_tmp[m];
                            s *= theta2;
                        }
                    }
                }
                double fac =
                    kTwoPi52 * p_pref * scr.ket.inv_p[ik] * std::sqrt(inv_pq) * scr.ket.coef[ik];
                const double neg2r = -2.0 * rho;
                for (int m = 0; m <= L; ++m) {
                    G_stk[m] *= fac;
                    fac *= neg2r;
                }
                const double* cur = build_df2c_hermite_scalar(L, G_stk, PQ, H, r_a, r_b);
                contract_hermite_ket_3stage(
                    lP, li, lj, n_ij_cart,
                    scr.ket.e_neg(ik, 0), scr.ket.e_neg(ik, 1), scr.ket.e_neg(ik, 2),
                    cur, H, scr.K1.data(), scr.Y_herm.data());
            }
        } else {
            for (std::size_t ik0 = 0; ik0 < scr.ket.npair; ik0 += 4) {
                const int nvalid = static_cast<int>(std::min<std::size_t>(4, scr.ket.npair - ik0));
                alignas(32) double rho_arr[4];
                alignas(32) double T_arr[4];
                alignas(32) double scale_arr[4];
                alignas(32) double pq_arr[3][4];

                for (int lane = 0; lane < 4; ++lane) {
                    const std::size_t ik =
                        ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0);
                    const double q = scr.ket.p[ik];
                    const double inv_pq = 1.0 / (p_exp + q);
                    const double rho = p_exp * q * inv_pq;
                    const double dx = P0 - scr.ket.centre[3 * ik];
                    const double dy = P1 - scr.ket.centre[3 * ik + 1];
                    const double dz = P2 - scr.ket.centre[3 * ik + 2];
                    rho_arr[lane] = rho;
                    T_arr[lane] = rho * (dx * dx + dy * dy + dz * dz);
                    pq_arr[0][lane] = dx;
                    pq_arr[1][lane] = dy;
                    pq_arr[2][lane] = dz;
                    scale_arr[lane] =
                        (lane < nvalid)
                            ? (kTwoPi52 * p_pref * scr.ket.inv_p[ik] * std::sqrt(inv_pq) *
                               scr.ket.coef[ik])
                            : 0.0;
                }

                const Vec4d rho_v = Vec4d::load(rho_arr);
                const Vec4d T_v = Vec4d::load(T_arr);
                const Vec4d pref_v = Vec4d::load(scale_arr);
                Vec4d G_v[kBoysMaxM + 1];

                if (has_kernel) {
                    const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
                    kernel_core_integrals_phmd4(*config.kernel, rho_v, T_v, L, G_v);
                    Vec4d fac = pref_v;
                    for (int m = 0; m <= L; ++m) {
                        G_v[m] *= fac;
                        fac *= neg2r_v;
                    }
                } else {
                    eval_rsh_boys_scaled_vec4(
                        L, rho_v, T_v, pref_v,
                        has_full, full_scale, has_lr, erf_scale, omega2, G_v);
                }

                const Vec4d pq_v[3] = {
                    Vec4d::load(pq_arr[0]),
                    Vec4d::load(pq_arr[1]),
                    Vec4d::load(pq_arr[2]),
                };
                Vec4d* cur_v = eval_tetrahedral_hermite_r(
                    L, H, G_v, pq_v, scr.R_v.data(), scr.Rnext_v.data());

                double* rl[4];
                unpack_hermite_vec4_lanes(cur_v, nh_tot, nvalid, scr.R_lanes, rl);
                for (int lane = 0; lane < nvalid; ++lane) {
                    const std::size_t ik = ik0 + static_cast<std::size_t>(lane);
                    contract_hermite_ket_3stage(
                        lP, li, lj, n_ij_cart,
                        scr.ket.e_neg(ik, 0), scr.ket.e_neg(ik, 1), scr.ket.e_neg(ik, 2),
                        rl[lane], H, scr.K1.data(), scr.Y_herm.data());
                }
            }
        }

        if (direct_single_p) {
            for (int sp = 0; sp < nSlotP; ++sp) {
                const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                const int h = H.index[tp.t][tp.u][tp.v];
                std::memcpy(
                    scr.Y_slots.data() + static_cast<std::size_t>(sp) * n_ij_cart,
                    scr.Y_herm.data() + static_cast<std::size_t>(h) * n_ij_cart,
                    n_ij_cart * sizeof(double));
            }
        } else {
            for (int sp = 0; sp < nSlotP; ++sp) {
                const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                const double w = pp.rel_pow[tp.sp_idx];
                const double* __restrict__ srow =
                    scr.Y_herm.data() +
                    static_cast<std::size_t>(H.index[tp.t][tp.u][tp.v]) * n_ij_cart;
                double* __restrict__ drow =
                    scr.Y_slots.data() + static_cast<std::size_t>(sp) * n_ij_cart;
                for (std::size_t ij = 0; ij < n_ij_cart; ++ij) {
                    drow[ij] += w * srow[ij];
                }
            }
        }
    }

    apply_global_xl_pair_batch_to_modes(
        li, lj, mode_i, mode_j,
        nSlotP, 1, config.prescale,
        scr.Y_slots.data(), scr.Y_ij_out.data());

    double* p_target = out;
    if (!p_on_bra) {
        if (scr.p_ij_buf.size() < out_size) scr.p_ij_buf.resize(out_size);
        p_target = scr.p_ij_buf.data();
    }

    const int* __restrict__ p_rptr = shP.row_ptr.data();
    const unsigned short* __restrict__ p_slot = shP.col_slot.data();
    const double* __restrict__ p_bcoef = shP.bra_coef.data();
    const double* __restrict__ y_out = scr.Y_ij_out.data();

    for (int rp = 0; rp < dimP; ++rp) {
        double* __restrict__ drow = p_target + static_cast<std::size_t>(rp) * dim_ij;
        const int kb = p_rptr[rp];
        const int ke = p_rptr[rp + 1];
        if (kb == ke) {
            std::fill_n(drow, dim_ij, 0.0);
            continue;
        }
        const double c0 = p_bcoef[kb];
        const double* __restrict__ s0 =
            y_out + static_cast<std::size_t>(p_slot[kb]) * dim_ij;
        std::size_t ij = 0;
        const Vec4d c0v(c0);
        for (; ij + 4 <= dim_ij; ij += 4) {
            (c0v * Vec4d::loadu(s0 + ij)).storeu(drow + ij);
        }
        for (; ij < dim_ij; ++ij) drow[ij] = c0 * s0[ij];

        for (int k = kb + 1; k < ke; ++k) {
            const double ck = p_bcoef[k];
            const double* __restrict__ sk =
                y_out + static_cast<std::size_t>(p_slot[k]) * dim_ij;
            std::size_t m = 0;
            const Vec4d ckv(ck);
            for (; m + 4 <= dim_ij; m += 4) {
                vec4_fmadd(ckv, Vec4d::loadu(sk + m), Vec4d::loadu(drow + m)).storeu(drow + m);
            }
            for (; m < dim_ij; ++m) drow[m] += ck * sk[m];
        }
    }

    if (!p_on_bra) {
        for (std::size_t ij = 0; ij < dim_ij; ++ij) {
            double* __restrict__ drow = out + ij * static_cast<std::size_t>(dimP);
            for (int rp = 0; rp < dimP; ++rp) {
                drow[rp] = p_target[static_cast<std::size_t>(rp) * dim_ij + ij];
            }
        }
    }
}

}  // namespace libaoint::engine
