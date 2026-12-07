// SPDX-License-Identifier: Apache-2.0

#include "df_2center.hpp"

#include "axis_transform.hpp"
#include "boys_eval.hpp"
#include "math_tables.hpp"
#include "md_general.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gtoint::engine {

namespace {

struct SingleCenterHermiteShell {
    int dim_out = 1;
    // Unique (t, u, v) slots for two-stage contraction
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sigma_pow;
    };
    std::vector<TuvSlot> tuv_slots;
    // Per-(slot, row) sparse list
    struct RowWeight {
        unsigned short slot;
        unsigned char row;
        double coef;
    };
    std::vector<RowWeight> bra_weights;
    std::vector<RowWeight> ket_weights;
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

                int slot_of_tuv[kGeneralMaxL + 1][kGeneralMaxL + 1][kGeneralMaxL + 1];
                for (int a = 0; a <= am; ++a)
                    for (int b = 0; b <= am; ++b)
                        for (int c = 0; c <= am; ++c) slot_of_tuv[a][b][c] = -1;

                for (int row = 0; row < sh.dim_out; ++row) {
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
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp});
                                }
                                const double ksign = (((t + u + v) & 1) != 0) ? -1.0 : 1.0;
                                sh.bra_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    val});
                                sh.ket_weights.push_back({
                                    static_cast<unsigned short>(sl),
                                    static_cast<unsigned char>(row),
                                    ksign * val});
                            }
                        }
                    }
                }
            }
        }
        return tbl;
    }();
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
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
    if (P.l < 0 || P.l > kGeneralMaxL || Q.l < 0 || Q.l > kGeneralMaxL || deriv_order < 0) {
        throw std::length_error(
            "gtoint: 2-center ERI angular momentum out of supported range");
    }
    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;

    for (int b = 0; b < nblocks; ++b) {
        std::fill(blocks[b].dst, blocks[b].dst + out_size, 0.0);
    }

    struct Prim1c {
        double exp;
        double inv_exp;
        double half_inv;
        double coef_over_exp;
    };
    Prim1c primP[64], primQ[64];
    std::vector<Prim1c> primP_vec, primQ_vec;
    Prim1c* p_list = primP;
    Prim1c* q_list = primQ;
    int nP = 0, nQ = 0;
    if (P.primitives.size() > 64) { primP_vec.resize(P.primitives.size()); p_list = primP_vec.data(); }
    if (Q.primitives.size() > 64) { primQ_vec.resize(Q.primitives.size()); q_list = primQ_vec.data(); }
    for (const auto& pr : P.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        p_list[nP++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    for (const auto& pr : Q.primitives) {
        if (std::abs(pr.coefficient) < config.precision) continue;
        const double inv = 1.0 / pr.exponent;
        q_list[nQ++] = {pr.exponent, inv, 0.5 * inv, pr.coefficient * inv};
    }
    if (nP == 0 || nQ == 0) return;

    const bool has_kernel = (config.kernel != nullptr);
    const bool has_full = (!has_kernel && config.full_scale != 0.0);
    const bool has_lr = (!has_kernel && config.erf_scale != 0.0 && config.omega > 0.0);
    if (!has_kernel && !has_full && !has_lr) return;

    const double PQ[3] = {
        P.center[0] - Q.center[0],
        P.center[1] - Q.center[1],
        P.center[2] - Q.center[2],
    };
    const double PQ2 = PQ[0] * PQ[0] + PQ[1] * PQ[1] + PQ[2] * PQ[2];
    const double omega2 = config.omega * config.omega;

    const int L = P.l + Q.l + deriv_order;
    const int S = L + 1;
    const std::size_t r_size = static_cast<std::size_t>(S) * S * S;
    struct Df2cScratch {
        std::vector<double> r_buf;
        std::vector<double> r_nxt;
        std::vector<double> ket_slot_val;
        std::vector<double> mid_q;
    };
    static thread_local Df2cScratch df_scr;
    if (df_scr.r_buf.size() < r_size) {
        df_scr.r_buf.resize(r_size);
        df_scr.r_nxt.resize(r_size);
    }
    auto r_at = [S](int t, int u, int v) noexcept {
        return (t * S + u) * S + v;
    };

    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    if (df_scr.ket_slot_val.size() < static_cast<std::size_t>(nSlotQ)) {
        df_scr.ket_slot_val.resize(static_cast<std::size_t>(nSlotQ));
    }
    if (df_scr.mid_q.size() < static_cast<std::size_t>(nSlotP * dimQ)) {
        df_scr.mid_q.resize(static_cast<std::size_t>(nSlotP * dimQ));
    }
    double* const ket_slot_val = df_scr.ket_slot_val.data();
    double* const mid_ptr = df_scr.mid_q.data();

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        double sigP_pow[kGeneralMaxL + 1];
        sigP_pow[0] = 1.0;
        for (int k = 1; k <= P.l; ++k) sigP_pow[k] = sigP_pow[k - 1] * pp.half_inv;

        for (int iq = 0; iq < nQ; ++iq) {
            const auto& pq = q_list[iq];
            double sigQ_pow[kGeneralMaxL + 1];
            sigQ_pow[0] = 1.0;
            for (int k = 1; k <= Q.l; ++k) sigQ_pow[k] = sigQ_pow[k - 1] * pq.half_inv;

            const double inv_ze = 1.0 / (pp.exp + pq.exp);
            const double rho = pp.exp * pq.exp * inv_ze;
            const double T = rho * PQ2;
            const double base_pref =
                kTwoPi52 * pp.coef_over_exp * pq.coef_over_exp * std::sqrt(inv_ze);

            constexpr int kStackDfL = 24;
            static_assert(2 * kGeneralMaxL + 2 < kStackDfL);
            double G_stack[kStackDfL]{};
            double F_stack[kStackDfL];
            std::vector<double> G_heap, F_heap;
            double* G = G_stack;
            double* F_tmp = F_stack;
            if (L >= kStackDfL) [[unlikely]] {
                G_heap.assign(static_cast<std::size_t>(L + 1), 0.0);
                F_heap.resize(static_cast<std::size_t>(L + 1));
                G = G_heap.data();
                F_tmp = F_heap.data();
            }
            if (has_kernel) {
                kernel_core_integrals(*config.kernel, rho, T, L, G);
            } else {
                if (has_full) {
                    boys_core_integrals(T, L, F_tmp);
                    for (int m = 0; m <= L; ++m) G[m] += config.full_scale * F_tmp[m];
                }
                if (has_lr) {
                    const double theta2 = omega2 / (omega2 + rho);
                    boys_core_integrals(theta2 * T, L, F_tmp);
                    double s = config.erf_scale * std::sqrt(theta2);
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

            double* cur = df_scr.r_buf.data();
            double* nxt = df_scr.r_nxt.data();
            cur[0] = G[L];
            for (int n = L - 1; n >= 0; --n) {
                const int ord = L - n;
                nxt[0] = G[n];
                for (int v = 0; v < ord; ++v) {
                    nxt[r_at(0, 0, v + 1)] =
                        PQ[2] * cur[r_at(0, 0, v)] + (v > 0 ? v * cur[r_at(0, 0, v - 1)] : 0.0);
                }
                for (int u = 0; u < ord; ++u) {
                    for (int v = 0; u + v < ord; ++v) {
                        nxt[r_at(0, u + 1, v)] =
                            PQ[1] * cur[r_at(0, u, v)] + (u > 0 ? u * cur[r_at(0, u - 1, v)] : 0.0);
                    }
                }
                for (int t = 0; t < ord; ++t) {
                    for (int u = 0; t + u < ord; ++u) {
                        for (int v = 0; t + u + v < ord; ++v) {
                            nxt[r_at(t + 1, u, v)] =
                                PQ[0] * cur[r_at(t, u, v)] + (t > 0 ? t * cur[r_at(t - 1, u, v)] : 0.0);
                        }
                    }
                }
                std::swap(cur, nxt);
            }

            for (int b = 0; b < nblocks; ++b) {
                const auto& blk = blocks[b];
                std::memset(mid_ptr, 0, static_cast<std::size_t>(nSlotP * dimQ) * sizeof(double));
                for (int sp = 0; sp < nSlotP; ++sp) {
                    const auto& tp = shP.tuv_slots[static_cast<std::size_t>(sp)];
                    const double wp = sigP_pow[tp.sigma_pow] * blk.scale;
                    const int bt = tp.t + blk.dt;
                    const int bu = tp.u + blk.du;
                    const int bv = tp.v + blk.dv;
                    for (int sq = 0; sq < nSlotQ; ++sq) {
                        const auto& tq = shQ.tuv_slots[static_cast<std::size_t>(sq)];
                        ket_slot_val[sq] =
                            wp * sigQ_pow[tq.sigma_pow] * cur[r_at(bt + tq.t, bu + tq.u, bv + tq.v)];
                    }
                    double* mrow = mid_ptr + sp * dimQ;
                    for (const auto& kw : shQ.ket_weights) {
                        mrow[kw.row] += kw.coef * ket_slot_val[kw.slot];
                    }
                }
                double* dst = blk.dst;
                for (const auto& bw : shP.bra_weights) {
                    const double c = bw.coef;
                    const double* mrow = mid_ptr + bw.slot * dimQ;
                    double* drow = dst + static_cast<std::size_t>(bw.row) * dimQ;
                    for (int rq = 0; rq < dimQ; ++rq) {
                        drow[rq] += c * mrow[rq];
                    }
                }
            }
        }
    }
}

}  // namespace gtoint::engine
