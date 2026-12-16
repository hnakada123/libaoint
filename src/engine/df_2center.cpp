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

constexpr int kMaxDfHermite = num_tetrahedral_hermite(kMaxDfL);        // 2925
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
            const auto comps = cca_components(am);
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
                            w = ftab.csr_std[static_cast<std::size_t>(am)].at(row, c);
                        } else {
                            w = ftab.csr_gauss[static_cast<std::size_t>(am)].at(row, c);
                        }
                        if (w == 0.0) continue;
                        const int lx = comps[static_cast<std::size_t>(c)].lx;
                        const int ly = comps[static_cast<std::size_t>(c)].ly;
                        const int lz = comps[static_cast<std::size_t>(c)].lz;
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

struct DfPrim1c {
    double exp;
    double pref_sp0;
    double rel_pow[kMaxDfSpCount];
};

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

int extract_df_primitives(
    const md_eri::Shell& sh,
    const SingleCenterHermiteShell& tab,
    double precision,
    DfPrim1c (&stk_buf)[64],
    std::vector<DfPrim1c>& heap_buf,
    DfPrim1c*& out_ptr)
{
    out_ptr = stk_buf;
    if (sh.primitives.size() > 64u) [[unlikely]] {
        heap_buf.resize(sh.primitives.size());
        out_ptr = heap_buf.data();
    }
    const bool single_inv = (sh.primitives.size() == 1u && sh.single_prim_inv_exp > 0.0);
    int n = 0;
    for (const auto& pr : sh.primitives) {
        if (!(pr.exponent > 0.0) || std::abs(pr.coefficient) < precision) continue;
        const double inv = single_inv ? sh.single_prim_inv_exp : (1.0 / pr.exponent);
        const double half_inv = 0.5 * inv;
        auto& dst = out_ptr[n++];
        dst.exp = pr.exponent;
        dst.pref_sp0 = pow_half_inv(pr.coefficient, inv, tab.min_sp);
        dst.rel_pow[0] = 1.0;
        for (int k = 1; k < tab.num_sp; ++k) dst.rel_pow[k] = dst.rel_pow[k - 1] * half_inv;
    }
    return n;
}

inline void eval_df_core_scaled_scalar(
    const TwoBodyKernel* kernel,
    const NormalizedRshOp& rsh,
    double rho, double T, double pref, int L,
    double* __restrict__ G) noexcept
{
    if (kernel != nullptr) {
        kernel_core_integrals(*kernel, rho, T, L, G);
        double fac = pref;
        const double neg2r = -2.0 * rho;
        for (int m = 0; m <= L; ++m) {
            G[m] *= fac;
            fac *= neg2r;
        }
        return;
    }
    if (L <= kBoysMaxM) [[likely]] {
        eval_rsh_boys_scaled<double>(L, rho, T, pref, rsh, G);
        return;
    }
    for (int m = 0; m <= L; ++m) G[m] = 0.0;
    double F_tmp[kMaxDfL + 1];
    const double Tc = std::isnan(T) ? T : std::max(0.0, T);
    if (rsh.has_full) {
        if (std::isnan(Tc)) {
            for (int m = 0; m <= L; ++m) F_tmp[m] = Tc;
        } else {
            boys_core_integrals(Tc, L, F_tmp);
        }
        for (int m = 0; m <= L; ++m) G[m] += rsh.full_scale * F_tmp[m];
    }
    if (rsh.has_lr) {
        const double theta2 = rsh.omega2 / (rsh.omega2 + rho);
        if (std::isnan(Tc)) {
            for (int m = 0; m <= L; ++m) F_tmp[m] = Tc;
        } else {
            boys_core_integrals(theta2 * Tc, L, F_tmp);
        }
        double s = rsh.erf_scale * std::sqrt(theta2);
        for (int m = 0; m <= L; ++m) {
            G[m] += s * F_tmp[m];
            s *= theta2;
        }
    }
    double fac = pref;
    const double neg2r = -2.0 * rho;
    for (int m = 0; m <= L; ++m) {
        G[m] *= fac;
        fac *= neg2r;
    }
}

inline void eval_df_core_scaled_vec4(
    const TwoBodyKernel* kernel,
    const NormalizedRshOp& rsh,
    Vec4d rho_v, Vec4d T_v, Vec4d pref_v, int L,
    Vec4d* __restrict__ G_v) noexcept
{
    if (kernel != nullptr) {
        kernel_core_integrals_phmd4(*kernel, rho_v, T_v, L, G_v);
        Vec4d fac = pref_v;
        const Vec4d neg2r = Vec4d(-2.0) * rho_v;
        for (int m = 0; m <= L; ++m) {
            G_v[m] *= fac;
            fac *= neg2r;
        }
        return;
    }
    eval_rsh_boys_scaled<Vec4d>(L, rho_v, T_v, pref_v, rsh, G_v);
}

inline void copy_scaled_df_block(
    double* __restrict__ dst,
    const double* __restrict__ src,
    std::size_t out_size,
    double ratio) noexcept
{
    if (ratio == 1.0) {
        std::memcpy(dst, src, out_size * sizeof(double));
    } else if (ratio == -1.0) {
        for (std::size_t k = 0; k < out_size; ++k) dst[k] = -src[k];
    } else {
        for (std::size_t k = 0; k < out_size; ++k) dst[k] = ratio * src[k];
    }
}

// Single-block 2c Hermite-to-basis CSR contraction, using 4-bra-slot Vec4d SIMD
// when `single_sp && distinct_dsts` and clean scalar accumulation otherwise.
void contract_df2c_single_block(
    const SingleCenterHermiteShell& shP,
    const SingleCenterHermiteShell& shQ,
    const Df2cHermiteTables& H,
    const double* __restrict__ R_contracted,
    int nHerm,
    bool single_sp,
    const Df2cShiftBlock& blk,
    bool overwrite_dst) noexcept
{
    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const int num_sp_Q = shQ.num_sp;
    const int* __restrict__ p_rptr = shP.row_ptr.data();
    const unsigned short* __restrict__ p_slot = shP.col_slot.data();
    const double* __restrict__ p_bcoef = shP.bra_coef.data();
    const int* __restrict__ q_rptr = shQ.row_ptr.data();
    const unsigned short* __restrict__ q_slot = shQ.col_slot.data();
    const double* __restrict__ q_kcoef = shQ.ket_coef.data();
    const auto* __restrict__ p_slots = shP.tuv_slots.data();
    const auto* __restrict__ q_slots = shQ.tuv_slots.data();

    double mid_buf[kMaxDfSlots * kMaxDfDim];
    int sp = 0;
    if (single_sp) {
        const short* __restrict__ H_flat = &H.index[blk.dt][blk.du][blk.dv];
        Vec4d ket_v4[kMaxDfSlots];
        for (; sp + 4 <= nSlotP; sp += 4) {
            const short* __restrict__ h0 = H_flat + p_slots[sp + 0].h_off;
            const short* __restrict__ h1 = H_flat + p_slots[sp + 1].h_off;
            const short* __restrict__ h2 = H_flat + p_slots[sp + 2].h_off;
            const short* __restrict__ h3 = H_flat + p_slots[sp + 3].h_off;
            for (int sq = 0; sq < nSlotQ; ++sq) {
                const unsigned int qoff = q_slots[sq].h_off;
                ket_v4[sq] = Vec4d::make(
                    R_contracted[h0[qoff]], R_contracted[h1[qoff]],
                    R_contracted[h2[qoff]], R_contracted[h3[qoff]]);
            }
            double* __restrict__ m0 = mid_buf + static_cast<std::size_t>(sp + 0) * dimQ;
            double* __restrict__ m1 = mid_buf + static_cast<std::size_t>(sp + 1) * dimQ;
            double* __restrict__ m2 = mid_buf + static_cast<std::size_t>(sp + 2) * dimQ;
            double* __restrict__ m3 = mid_buf + static_cast<std::size_t>(sp + 3) * dimQ;
            for (int rq = 0; rq < dimQ; ++rq) {
                Vec4d acc(0.0);
                const int ke = q_rptr[rq + 1];
                for (int k = q_rptr[rq]; k < ke; ++k) {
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
    }

    double ket_val[kMaxDfSlots];
    for (; sp < nSlotP; ++sp) {
        const auto& tp = p_slots[sp];
        const int bt = tp.t + blk.dt;
        const int bu = tp.u + blk.du;
        const int bv = tp.v + blk.dv;
        if (single_sp) {
            for (int sq = 0; sq < nSlotQ; ++sq) {
                const auto& tq = q_slots[sq];
                ket_val[sq] = R_contracted[H.index[bt + tq.t][bu + tq.u][bv + tq.v]];
            }
        } else {
            const std::size_t p_off = static_cast<std::size_t>(tp.sp_idx) * num_sp_Q;
            for (int sq = 0; sq < nSlotQ; ++sq) {
                const auto& tq = q_slots[sq];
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
    if (overwrite_dst) {
        for (int rp = 0; rp < dimP; ++rp) {
            double* __restrict__ drow = dst + static_cast<std::size_t>(rp) * dimQ;
            const int kb = p_rptr[rp];
            const int ke = p_rptr[rp + 1];
            if (kb == ke) {
                std::fill_n(drow, dimQ, 0.0);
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

struct Df2cMultiSpScratch {
    std::vector<double> r_sp;
    std::vector<double> r_hi_a;
    std::vector<double> r_hi_b;
    std::vector<Vec4d> r_sp_v;
    std::vector<Vec4d> mid_v;
};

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
        throw am_limit_exceeded(
            "libaoint: 2-center ERI angular momentum out of supported range");
    }
    int max_shift = deriv_order;
    for (int b = 0; b < nblocks; ++b) {
        if (blocks[b].dt < 0 || blocks[b].du < 0 || blocks[b].dv < 0) {
            throw std::invalid_argument("libaoint: negative 2-center Hermite derivative shift");
        }
        max_shift = std::max(max_shift, blocks[b].dt + blocks[b].du + blocks[b].dv);
    }
    const int L = P.l + Q.l + max_shift;
    if (L > kMaxDfL) {
        throw am_limit_exceeded(
            "libaoint: 2-center ERI total Hermite order out of supported range");
    }

    const bool has_kernel = (config.kernel != nullptr);
    const NormalizedRshOp rsh =
        has_kernel ? NormalizedRshOp{} : NormalizedRshOp::from_config(config);

    // Ultra-fast (s | s) uncontracted d0 closed form without table lookups.
    if (!has_kernel && nblocks == 1 && L == 0 && P.l == 0 && Q.l == 0 &&
        P.primitives.size() == 1u && Q.primitives.size() == 1u) {
        const auto& blk = blocks[0];
        if (blk.dst == nullptr) return;
        const auto& pa = P.primitives[0];
        const auto& qb = Q.primitives[0];
        if (!(pa.exponent > 0.0) || !(qb.exponent > 0.0) ||
            std::abs(pa.coefficient) < config.precision ||
            std::abs(qb.coefficient) < config.precision ||
            blk.scale == 0.0 || rsh.is_zero()) {
            blk.dst[0] = 0.0;
            return;
        }
        const double invP = (P.single_prim_inv_exp > 0.0) ? P.single_prim_inv_exp : (1.0 / pa.exponent);
        const double invQ = (Q.single_prim_inv_exp > 0.0) ? Q.single_prim_inv_exp : (1.0 / qb.exponent);
        const double inv_ze = 1.0 / (pa.exponent + qb.exponent);
        const double rho = (pa.exponent * qb.exponent) * inv_ze;
        const double dx = P.center[0] - Q.center[0];
        const double dy = P.center[1] - Q.center[1];
        const double dz = P.center[2] - Q.center[2];
        const double T = rho * (dx * dx + dy * dy + dz * dz);
        const double pref =
            blk.scale * kTwoPi52 * (pa.coefficient * invP) * (qb.coefficient * invQ) *
            std::sqrt(inv_ze);
        double g0 = 0.0;
        eval_rsh_boys_scaled<double>(0, rho, T, pref, rsh, &g0);
        blk.dst[0] = g0;
        return;
    }

    const auto& shP = single_center_hermite_shell(P.l, config.axis_modes[0]);
    const auto& shQ = single_center_hermite_shell(Q.l, config.axis_modes[2]);
    const int dimP = shP.dim_out;
    const int dimQ = shQ.dim_out;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dimQ;

    auto zero_all_blocks = [&]() noexcept {
        for (int b = 0; b < nblocks; ++b) {
            if (blocks[b].dst != nullptr) std::fill_n(blocks[b].dst, out_size, 0.0);
        }
    };

    if (!has_kernel && rsh.is_zero()) {
        zero_all_blocks();
        return;
    }

    DfPrim1c primP_stk[64], primQ_stk[64];
    std::vector<DfPrim1c> primP_vec, primQ_vec;
    DfPrim1c *p_list = nullptr, *q_list = nullptr;
    const int nP = extract_df_primitives(P, shP, config.precision, primP_stk, primP_vec, p_list);
    const int nQ = extract_df_primitives(Q, shQ, config.precision, primQ_stk, primQ_vec, q_list);
    if (nP == 0 || nQ == 0) {
        zero_all_blocks();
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

    // Lazy scratch lookup: common single-SP L <= 15 calls never touch EngineScratch.
    Df2cMultiSpScratch* mscr_ptr = nullptr;
    auto get_mscr = [&]() -> Df2cMultiSpScratch& {
        if (mscr_ptr == nullptr) {
            mscr_ptr = &engine_scratch_slot<ScratchSlot::Df2cMultiSp, Df2cMultiSpScratch>();
        }
        return *mscr_ptr;
    };

    double r_a_stk[kMaxDfSimdHermite];
    double r_b_stk[kMaxDfSimdHermite];
    double* r_a = r_a_stk;
    double* r_b = r_b_stk;
    if (nHerm > kMaxDfSimdHermite) [[unlikely]] {
        auto& ms = get_mscr();
        if (ms.r_hi_a.size() < static_cast<std::size_t>(nHerm)) {
            ms.r_hi_a.resize(static_cast<std::size_t>(nHerm));
            ms.r_hi_b.resize(static_cast<std::size_t>(nHerm));
        }
        r_a = ms.r_hi_a.data();
        r_b = ms.r_hi_b.data();
    }
    const double* R_contracted = nullptr;

    if (nPairs == 1) {
        const auto& pp = p_list[0];
        const auto& pq = q_list[0];
        const double inv_ze = 1.0 / (pp.exp + pq.exp);
        const double rho = pp.exp * pq.exp * inv_ze;
        const double T = rho * PQ2;
        const double base_pref = kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze);

        double G[kMaxDfL + 1];
        eval_df_core_scaled_scalar(config.kernel, rsh, rho, T, base_pref, L, G);
        const double* cur = eval_tetrahedral_hermite_r(L, H, G, PQ, r_a, r_b);
        if (single_sp) [[likely]] {
            R_contracted = cur;
        } else {
            auto& ms = get_mscr();
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (ms.r_sp.size() < total_h) ms.r_sp.resize(total_h);
            double* dst_sp = ms.r_sp.data();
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
        Vec4d r_va[kMaxDfSimdHermite];
        Vec4d r_vb[kMaxDfSimdHermite];
        Vec4d r_acc_single[kMaxDfSimdHermite];
        Vec4d* r_acc_v = nullptr;
        if (single_sp) [[likely]] {
            for (int h = 0; h < nHerm; ++h) r_acc_single[h] = Vec4d(0.0);
            r_acc_v = r_acc_single;
        } else {
            auto& ms = get_mscr();
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (ms.r_sp_v.size() < total_h) ms.r_sp_v.resize(total_h);
            r_acc_v = ms.r_sp_v.data();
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
            eval_rsh_boys_scaled<Vec4d>(
                L, Vec4d::load(rho_arr), Vec4d::load(T_arr), Vec4d::load(pref_arr), rsh, G_v);
            Vec4d* cur_v = eval_tetrahedral_hermite_r(L, H, G_v, pq_v, r_va, r_vb);

            if (single_sp) [[likely]] {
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
                        Vec4d* slice =
                            r_acc_v + static_cast<std::size_t>(kp * num_sp_Q + kq) * nHerm;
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

        if (single_sp) [[likely]] {
            for (int h = 0; h < nHerm; ++h) r_a[h] = hsum(r_acc_v[h]);
            R_contracted = r_a;
        } else {
            auto& ms = get_mscr();
            const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
            if (ms.r_sp.size() < total_h) ms.r_sp.resize(total_h);
            double* dst_sp = ms.r_sp.data();
            for (std::size_t i = 0; i < total_h; ++i) dst_sp[i] = hsum(r_acc_v[i]);
            R_contracted = dst_sp;
        }
    } else {
        auto& ms = get_mscr();
        const std::size_t total_h = static_cast<std::size_t>(num_sp_pairs) * nHerm;
        if (ms.r_sp.size() < total_h) ms.r_sp.resize(total_h);
        double* dst_sp = ms.r_sp.data();
        std::memset(dst_sp, 0, total_h * sizeof(double));

        for (int ip = 0; ip < nP; ++ip) {
            const auto& pp = p_list[ip];
            for (int iq = 0; iq < nQ; ++iq) {
                const auto& pq = q_list[iq];
                const double inv_ze = 1.0 / (pp.exp + pq.exp);
                const double rho = pp.exp * pq.exp * inv_ze;
                const double T = rho * PQ2;
                const double base_pref = kTwoPi52 * pp.pref_sp0 * pq.pref_sp0 * std::sqrt(inv_ze);

                double G[kMaxDfL + 1];
                eval_df_core_scaled_scalar(config.kernel, rsh, rho, T, base_pref, L, G);
                const double* cur = eval_tetrahedral_hermite_r(L, H, G, PQ, r_a, r_b);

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

    if (nblocks == 1) {
        const auto& blk = blocks[0];
        if (blk.dst == nullptr) return;
        if (blk.scale == 0.0) {
            std::fill_n(blk.dst, out_size, 0.0);
            return;
        }
        contract_df2c_single_block(shP, shQ, H, R_contracted, nHerm, single_sp, blk, true);
        return;
    }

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
        zero_all_blocks();
    }

    if (distinct_dsts) {
        int uniq_idx[24]{};
        int n_uniq = 0;
        int dup_blk[24]{};
        int dup_src[24]{};
        int n_dup = 0;
        bool fits_24 = (nblocks <= 24);

        for (int b = 0; b < nblocks && fits_24; ++b) {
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

        if (fits_24) {
            if (n_uniq == 0) return;
            if (n_uniq == 1) {
                contract_df2c_single_block(
                    shP, shQ, H, R_contracted, nHerm, single_sp, blocks[uniq_idx[0]], true);
                for (int d = 0; d < n_dup; ++d) {
                    const auto& blk = blocks[dup_blk[d]];
                    const auto& ref = blocks[dup_src[d]];
                    copy_scaled_df_block(blk.dst, ref.dst, out_size, blk.scale / ref.scale);
                }
                return;
            }

            const int nSlotP = static_cast<int>(shP.tuv_slots.size());
            const int nSlotQ = static_cast<int>(shQ.tuv_slots.size());
            const int* __restrict__ p_rptr = shP.row_ptr.data();
            const unsigned short* __restrict__ p_slot = shP.col_slot.data();
            const double* __restrict__ p_bcoef = shP.bra_coef.data();
            const int* __restrict__ q_rptr = shQ.row_ptr.data();
            const unsigned short* __restrict__ q_slot = shQ.col_slot.data();
            const double* __restrict__ q_kcoef = shQ.ket_coef.data();
            const auto* __restrict__ p_slots = shP.tuv_slots.data();
            const auto* __restrict__ q_slots = shQ.tuv_slots.data();

            const std::size_t mid_sz = static_cast<std::size_t>(nSlotP) * dimQ;
            Vec4d mid_v_stk[640];
            Vec4d* mid_v = mid_v_stk;
            if (mid_sz > 640u) [[unlikely]] {
                auto& ms = get_mscr();
                if (ms.mid_v.size() < mid_sz) ms.mid_v.resize(mid_sz);
                mid_v = ms.mid_v.data();
            }
            Vec4d ket_v[kMaxDfSlots];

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
                    const auto& tp = p_slots[sp];
                    const short* __restrict__ hp0 = h_blk[0] + tp.h_off;
                    const short* __restrict__ hp1 = h_blk[1] + tp.h_off;
                    const short* __restrict__ hp2 = h_blk[2] + tp.h_off;
                    const short* __restrict__ hp3 = h_blk[3] + tp.h_off;
                    if (single_sp) [[likely]] {
                        for (int sq = 0; sq < nSlotQ; ++sq) {
                            const unsigned int qoff = q_slots[sq].h_off;
                            ket_v[sq] = Vec4d::make(
                                R_contracted[hp0[qoff]], R_contracted[hp1[qoff]],
                                R_contracted[hp2[qoff]], R_contracted[hp3[qoff]]);
                        }
                    } else {
                        const std::size_t p_off = static_cast<std::size_t>(tp.sp_idx) * num_sp_Q;
                        for (int sq = 0; sq < nSlotQ; ++sq) {
                            const auto& tq = q_slots[sq];
                            const unsigned int qoff = tq.h_off;
                            const double* Rs = R_contracted + (p_off + tq.sp_idx) * nHerm;
                            ket_v[sq] = Vec4d::make(
                                Rs[hp0[qoff]], Rs[hp1[qoff]], Rs[hp2[qoff]], Rs[hp3[qoff]]);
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
                        for (int l = 0; l < clen; ++l) std::fill_n(cb[l]->dst + roff, dimQ, 0.0);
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
                copy_scaled_df_block(blk.dst, ref.dst, out_size, blk.scale / ref.scale);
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
                copy_scaled_df_block(
                    blk.dst, blocks[dup_of].dst, out_size, blk.scale / blocks[dup_of].scale);
                continue;
            }
        }
        contract_df2c_single_block(
            shP, shQ, H, R_contracted, nHerm, single_sp, blk, distinct_dsts);
    }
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
        throw am_limit_exceeded("libaoint: 3-center ERI angular momentum out of supported range");
    }

    const auto& shP = single_center_hermite_shell(lP, mode_P);
    const int dimP = shP.dim_out;
    const int dim_i = axis_output_dim(li, mode_i);
    const int dim_j = axis_output_dim(lj, mode_j);
    const std::size_t dim_ij = static_cast<std::size_t>(dim_i) * dim_j;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dim_ij;

    const bool has_kernel = (config.kernel != nullptr);
    const NormalizedRshOp rsh =
        has_kernel ? NormalizedRshOp{} : NormalizedRshOp::from_config(config);
    const int nSlotP = static_cast<int>(shP.tuv_slots.size());
    if ((!has_kernel && rsh.is_zero()) || nSlotP == 0) {
        std::fill_n(out, out_size, 0.0);
        return;
    }

    DfPrim1c primP_stk[64];
    std::vector<DfPrim1c> primP_vec;
    DfPrim1c* p_list = nullptr;
    const int nP = extract_df_primitives(P, shP, config.precision, primP_stk, primP_vec, p_list);
    if (nP == 0) {
        std::fill_n(out, out_size, 0.0);
        return;
    }

    const auto& H = df2c_hermite_tables();
    const int nh_P = num_tetrahedral_hermite(lP);
    const int nh_tot = num_tetrahedral_hermite(L);

    // Fast path for (P | s, s): reuses cached Rys primitive pairs for (s_i, s_j)
    // and accumulates Vec4d Hermite integrals directly without E-table building.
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
                    const auto& kp =
                        kpairs[ik0 + static_cast<std::size_t>(lane < nvalid ? lane : 0)];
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
                            ? (kTwoPi52 * p_pref *
                               (kp.coef * kp.pair.exp_scale * kp.pair.inv_zeta) *
                               std::sqrt(inv_pq))
                            : 0.0;
                }

                Vec4d G_v[kBoysMaxM + 1];
                eval_df_core_scaled_vec4(
                    config.kernel, rsh,
                    Vec4d::load(rho_arr), Vec4d::load(T_arr), Vec4d::load(scale_arr),
                    L, G_v);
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

    Df3cScratch& scr = df3c_scratch();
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
    if (scr.ket.npair >= 2 && L <= kBoysMaxM) {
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

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        std::memset(scr.Y_herm.data(), 0, yh_sz * sizeof(double));

        for_each_ket_hermite_r(
            L, pp.exp, P0, P1, P2, kTwoPi52 * pp.pref_sp0,
            scr.ket, H, /*force_scalar=*/(L > kBoysMaxM),
            r_a, r_b, scr.R_v.data(), scr.Rnext_v.data(), scr.R_lanes,
            [&](double rho, double T, double pref, double* G) noexcept {
                eval_df_core_scaled_scalar(config.kernel, rsh, rho, T, pref, L, G);
            },
            [&](Vec4d rho_v, Vec4d T_v, Vec4d pref_v, Vec4d* G_v) noexcept {
                eval_df_core_scaled_vec4(config.kernel, rsh, rho_v, T_v, pref_v, L, G_v);
            },
            [&](std::size_t ik, const double* R_ptr) noexcept {
                contract_hermite_ket_3stage(
                    lP, li, lj, n_ij_cart,
                    scr.ket.e_neg(ik, 0), scr.ket.e_neg(ik, 1), scr.ket.e_neg(ik, 2),
                    R_ptr, H, scr.K1.data(), scr.Y_herm.data());
            });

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
