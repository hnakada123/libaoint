// SPDX-License-Identifier: Apache-2.0

#include "df_2center.hpp"

#include "axis_transform.hpp"
#include "boys_eval.hpp"
#include "math_tables.hpp"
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

constexpr int kMaxDfL = 2 * kGeneralMaxL + 4;  // 20
constexpr int kMaxDfSlots = 96;                // max Hermite slots for l <= 8 (<= 95)
constexpr int kMaxDfDim = 48;                  // max output dim for l <= 8 (ncart(8) = 45)
constexpr int kMaxDfSpCount = kGeneralMaxL / 2 + 1;  // 5

constexpr int num_df_hermite(int order) noexcept
{
    return (order + 1) * (order + 2) * (order + 3) / 6;
}

constexpr int kMaxDfHermite = num_df_hermite(kMaxDfL);  // 1771
constexpr int kMaxDfSimdHermite = num_df_hermite(kBoysMaxM);  // 816

struct Df2cHermiteTables {
    std::array<short, kMaxDfHermite> lower1{};
    std::array<short, kMaxDfHermite> lower2{};
    std::array<unsigned char, kMaxDfHermite> axis{};
    std::array<double, kMaxDfHermite> coef{};
    short index[kMaxDfL + 1][kMaxDfL + 1][kMaxDfL + 1]{};
};

const Df2cHermiteTables& df2c_hermite_tables()
{
    static const Df2cHermiteTables tables = [] {
        Df2cHermiteTables h{};
        int pos = 0;
        for (int order = 0; order <= kMaxDfL; ++order) {
            for (int t = order; t >= 0; --t) {
                for (int u = order - t; u >= 0; --u) {
                    h.index[t][u][order - t - u] = static_cast<short>(pos++);
                }
            }
        }
        for (int order = 1; order <= kMaxDfL; ++order) {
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

struct SingleCenterHermiteShell {
    int dim_out = 1;
    int min_sp = 0;
    int num_sp = 1;
    struct TuvSlot {
        unsigned char t, u, v;
        unsigned char sp_idx;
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
                                    sh.tuv_slots.push_back({
                                        static_cast<unsigned char>(t),
                                        static_cast<unsigned char>(u),
                                        static_cast<unsigned char>(v),
                                        sp});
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
    return all_tables[static_cast<std::size_t>(l)][static_cast<std::size_t>(mode)];
}

inline void eval_boys_df(double T, int L, double* F) noexcept
{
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
    double* cur = r_a;
    double* nxt = r_b;
    cur[0] = G[L];
    for (int m = L - 1; m >= 0; --m) {
        nxt[0] = G[m];
        const int n = num_df_hermite(L - m);
        for (int h = 1; h < n; ++h) {
            const auto p = static_cast<std::size_t>(h);
            nxt[h] = PQ[H.axis[p]] * cur[H.lower1[p]] + H.coef[p] * cur[H.lower2[p]];
        }
        std::swap(cur, nxt);
    }
    return cur;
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
    const bool has_full = (!has_kernel && config.full_scale != 0.0);
    const bool has_lr = (!has_kernel && config.erf_scale != 0.0 && config.omega > 0.0);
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
        if (std::abs(pr.coefficient) < config.precision) continue;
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
        if (std::abs(pr.coefficient) < config.precision) continue;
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
    const double omega2 = config.omega * config.omega;

    const auto& H = df2c_hermite_tables();
    const int nHerm = num_df_hermite(L);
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
    };
    static thread_local MultiSpScratch mscr;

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
                for (int m = 0; m <= L; ++m) G[m] += config.full_scale * F_tmp[m];
            }
            if (has_lr) {
                const double theta2 = omega2 / (omega2 + rho);
                eval_boys_df(theta2 * T, L, F_tmp);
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
            bool simd_boys_ok = true;

            for (int l = 0; l < 4; ++l) {
                const int idx = (l < nvalid) ? l : 0;
                const auto& pp = p_list[batch_ip[idx]];
                const auto& pq = q_list[batch_iq[idx]];
                const double inv_ze = 1.0 / (pp.exp + pq.exp);
                const double rho = pp.exp * pq.exp * inv_ze;
                const double T = rho * PQ2;
                rho_arr[l] = rho;
                T_arr[l] = T;
                pref_arr[l] = (l < nvalid)
                                  ? (kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze))
                                  : 0.0;
                if (l < nvalid) {
                    if (has_full && T >= kBoysTMax && T < kBoysExactMidRangeTMax) {
                        simd_boys_ok = false;
                    }
                    if (has_lr) {
                        const double theta2 = omega2 / (omega2 + rho);
                        const double Te = theta2 * T;
                        if (Te >= kBoysTMax && Te < kBoysExactMidRangeTMax) {
                            simd_boys_ok = false;
                        }
                    }
                }
            }

            Vec4d G_v[kBoysMaxM + 1];
            for (int m = 0; m <= L; ++m) G_v[m] = Vec4d(0.0);

            if (simd_boys_ok) [[likely]] {
                const Vec4d rho_v = Vec4d::load(rho_arr);
                const Vec4d T_v = Vec4d::load(T_arr);
                const Vec4d pref_v = Vec4d::load(pref_arr);
                const Vec4d neg2r_v = Vec4d(-2.0) * rho_v;
                Vec4d F_v[kBoysMaxM + 1];

                if (has_full) {
                    boys_func_vec4(T_v, L, F_v);
                    Vec4d fac = pref_v * Vec4d(config.full_scale);
                    for (int m = 0; m <= L; ++m) {
                        G_v[m] += fac * F_v[m];
                        fac *= neg2r_v;
                    }
                }
                if (has_lr) {
                    const Vec4d omega2_v(omega2);
                    const Vec4d theta2_v = omega2_v / (omega2_v + rho_v);
                    boys_func_vec4(theta2_v * T_v, L, F_v);
                    Vec4d fac = pref_v * Vec4d(config.erf_scale) * vec4_sqrt(theta2_v);
                    const Vec4d step_v = neg2r_v * theta2_v;
                    for (int m = 0; m <= L; ++m) {
                        G_v[m] += fac * F_v[m];
                        fac *= step_v;
                    }
                }
            } else {
                alignas(32) double G_lane[kBoysMaxM + 1][4]{};
                double F_tmp[kBoysMaxM + 1];
                for (int l = 0; l < nvalid; ++l) {
                    const double rho = rho_arr[l];
                    const double T = T_arr[l];
                    const double pref = pref_arr[l];
                    const double neg2r = -2.0 * rho;
                    if (has_full) {
                        boys_func_exact_scalar(T, L, F_tmp);
                        double fac = pref * config.full_scale;
                        for (int m = 0; m <= L; ++m) {
                            G_lane[m][l] += fac * F_tmp[m];
                            fac *= neg2r;
                        }
                    }
                    if (has_lr) {
                        const double theta2 = omega2 / (omega2 + rho);
                        boys_func_exact_scalar(theta2 * T, L, F_tmp);
                        double fac = pref * config.erf_scale * std::sqrt(theta2);
                        const double step = neg2r * theta2;
                        for (int m = 0; m <= L; ++m) {
                            G_lane[m][l] += fac * F_tmp[m];
                            fac *= step;
                        }
                    }
                }
                for (int m = 0; m <= L; ++m) G_v[m] = Vec4d::load(G_lane[m]);
            }

            Vec4d* cur_v = r_va;
            Vec4d* nxt_v = r_vb;
            cur_v[0] = G_v[L];
            for (int m = L - 1; m >= 0; --m) {
                nxt_v[0] = G_v[m];
                const int n = num_df_hermite(L - m);
                for (int h = 1; h < n; ++h) {
                    const auto p = static_cast<std::size_t>(h);
                    nxt_v[h] = pq_v[H.axis[p]] * cur_v[H.lower1[p]] +
                               Vec4d(H.coef[p]) * cur_v[H.lower2[p]];
                }
                std::swap(cur_v, nxt_v);
            }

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
                        for (int m = 0; m <= L; ++m) G[m] += config.full_scale * F_tmp[m];
                    }
                    if (has_lr) {
                        const double theta2 = omega2 / (omega2 + rho);
                        eval_boys_df(theta2 * T, L, F_tmp);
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

}  // namespace libaoint::engine
