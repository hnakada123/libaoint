// SPDX-License-Identifier: Apache-2.0
//
// 1-pass AVX2 SIMD Hermite nuclear 1st and 2nd derivative evaluator for
// contracted 4-centre shell quartets having an (s, s) charge distribution on
// at least one side: (a, b | s, s) or (s, s | c, d).
//
// Uses `PrimitivePairCache` so primitive-pair exponentials and centres are
// computed once per shell pair across the molecule, pre-packs ket pairs into
// 4-lane `Vec4d` chunks once per quartet, and evaluates Boys / range-separated /
// general isotropic core integrals G_m ONCE per primitive quartet.

#pragma once

#include "axis_transform.hpp"
#include "engine_types.hpp"
#include "hermite.hpp"
#include "math_tables.hpp"
#include "md_eri_simd.hpp"
#include "pair_cache.hpp"
#include "ph_frame.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace libaoint::engine::detail {

struct SsPrimPair {
    double alpha = 0.0;
    double beta = 0.0;
    double zeta = 0.0;
    double inv_zeta = 0.0;
    double w1 = 0.0;
    double two_mu = 0.0;
    double scale_over_zeta = 0.0;
    double P[3]{};
};

struct SsKetSimd4 {
    Vec4d eta;
    Vec4d ket_pf;
    Vec4d wC;
    Vec4d two_mu;
    Vec4d Q0;
    Vec4d Q1;
    Vec4d Q2;
};

struct SsSideDerivScratch {
    std::vector<SsPrimPair> bra_buf;
    std::vector<SsPrimPair> ket_buf;
    std::vector<SsKetSimd4> ket_simd_heap;
    std::vector<double> cart_acc;
    std::vector<double> batch_out;
};

inline void fill_ss_pairs_from_phmd(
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

inline std::size_t pack_ket_simd4(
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

template <class Table>
inline void contract_bra_1col_hermite(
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
    double B1[7][7];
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

inline constexpr int hermite_pair_shift2_idx(int i, int j) noexcept
{
    if (i > j) {
        const int t = i;
        i = j;
        j = t;
    }
    return (i == 0) ? j : ((i == 1) ? (2 + j) : 5);
}

// 1-pass (a, b | s, s) / (s, s | c, d) 1st derivative evaluator.
inline bool try_compute_hermite_ss_side_deriv1(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 12>& out,
    SsSideDerivScratch& scr)
{
    if (eval_mask == 0) return true;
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
    const int orig[4] = {
        swap_sides ? 2 : 0,
        swap_sides ? 3 : 1,
        swap_sides ? 0 : 2,
        swap_sides ? 1 : 3,
    };
    const md_eri::Shell& A = *shells[static_cast<std::size_t>(orig[0])];
    const md_eri::Shell& B = *shells[static_cast<std::size_t>(orig[1])];
    const md_eri::Shell& C = *shells[static_cast<std::size_t>(orig[2])];
    const md_eri::Shell& D = *shells[static_cast<std::size_t>(orig[3])];

    const bool ab_has_unit = is_unit_shell(A) || is_unit_shell(B);
    const bool cd_has_unit = is_unit_shell(C) || is_unit_shell(D);
    const int la = A.l, lb = B.l;
    const int lab = la + lb;
    if (lab > 4) return false;
    if (config.kernel == nullptr) {
        if (n_units == 1) {
            if (lab != 0) return false;
        } else {
            if (lab != 0 || k01 < 4u || k23 < 4u) return false;
        }
    }

    double* dst_ptrs[4][3]{};
    bool need_c[4]{};
    bool any_dst = false;
    for (int s = 0; s < 4; ++s) {
        const int o = orig[s];
        if ((eval_mask & (1u << o)) == 0) continue;
        for (int ax = 0; ax < 3; ++ax) {
            double* p = out[static_cast<std::size_t>(3 * o + ax)];
            if (p != nullptr) {
                dst_ptrs[s][ax] = p;
                need_c[s] = true;
                any_dst = true;
            }
        }
    }
    if (!any_dst) return true;

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(A.l, config.axis_modes[static_cast<std::size_t>(orig[0])])) *
        static_cast<std::size_t>(axis_output_dim(B.l, config.axis_modes[static_cast<std::size_t>(orig[1])]));

    auto zero_all = [&]() {
        for (int s = 0; s < 4; ++s) {
            for (int ax = 0; ax < 3; ++ax) {
                if (dst_ptrs[s][ax] != nullptr) {
                    std::fill(dst_ptrs[s][ax], dst_ptrs[s][ax] + out_size, 0.0);
                }
            }
        }
    };

    if (config.kernel != nullptr && config.kernel->terms.empty()) {
        zero_all();
        return true;
    }

    phmd_pool_cache().begin();
    const double prec = config.precision;
    fill_ss_pairs_from_phmd(A, B, 1, prec, scr.bra_buf);
    if (scr.bra_buf.empty()) {
        zero_all();
        return true;
    }
    fill_ss_pairs_from_phmd(C, D, 1, prec, scr.ket_buf);
    if (scr.ket_buf.empty()) {
        zero_all();
        return true;
    }
    const std::span<const SsPrimPair> bra_span = scr.bra_buf;
    const std::span<const SsPrimPair> ket_span = scr.ket_buf;

    SsKetSimd4 ket_stk[32];
    const SsKetSimd4* ket_v = nullptr;
    const std::size_t nchunks = pack_ket_simd4(ket_span, ket_stk, 32u, scr.ket_simd_heap, ket_v);

    const PhmdCoreParams core = make_phmd_core_params(config);
    const double AB[3] = {
        ab_has_unit ? 0.0 : (A.center[0] - B.center[0]),
        ab_has_unit ? 0.0 : (A.center[1] - B.center[1]),
        ab_has_unit ? 0.0 : (A.center[2] - B.center[2]),
    };
    const double CD[3] = {
        cd_has_unit ? 0.0 : (C.center[0] - D.center[0]),
        cd_has_unit ? 0.0 : (C.center[1] - D.center[1]),
        cd_has_unit ? 0.0 : (C.center[2] - D.center[2]),
    };
    const bool same_AB = ab_has_unit || (AB[0] == 0.0 && AB[1] == 0.0 && AB[2] == 0.0);
    const bool same_CD = cd_has_unit || (CD[0] == 0.0 && CD[1] == 0.0 && CD[2] == 0.0);
    const bool need_ket = need_c[2] || need_c[3];

    // Ultra-fast register-resident (s, s | s, s) d1 specialization.
    if (lab == 0) {
        double acc[4][3]{};
        for (const auto& bp : bra_span) {
            Vec4d v_r0(0.0), v_mu_r0(0.0);
            Vec4d v_gx(0.0), v_gy(0.0), v_gz(0.0);
            Vec4d v_wgx(0.0), v_wgy(0.0), v_wgz(0.0);

            const Vec4d zeta_v(bp.zeta);
            const Vec4d bsc_v(bp.scale_over_zeta);
            const Vec4d P0_v(bp.P[0]), P1_v(bp.P[1]), P2_v(bp.P[2]);

            for (std::size_t c = 0; c < nchunks; ++c) {
                const auto& kv = ket_v[c];
                const Vec4d ze_v = zeta_v + kv.eta;
                const Vec4d inv_ze = Vec4d(1.0) / ze_v;
                const Vec4d rho_v = (zeta_v * kv.eta) * inv_ze;
                const Vec4d dx = P0_v - kv.Q0;
                const Vec4d dy = P1_v - kv.Q1;
                const Vec4d dz = P2_v - kv.Q2;
                const Vec4d T_v = rho_v * (dx * dx + dy * dy + dz * dz);

                Vec4d F_v[2];
                boys_func_maybe_lr_phmd(T_v, rho_v, 1, F_v, core);
                const Vec4d pf = (kv.ket_pf * bsc_v) * phmd_sqrt(inv_ze);
                const Vec4d r0 = pf * F_v[0];
                const Vec4d r1 = (Vec4d(-2.0) * rho_v) * (pf * F_v[1]);

                const Vec4d gx = r1 * dx;
                const Vec4d gy = r1 * dy;
                const Vec4d gz = r1 * dz;
                if (!same_AB && (need_c[0] || need_c[1])) v_r0 += r0;
                if (need_c[0] || need_c[1] || need_c[3]) {
                    v_gx += gx;
                    v_gy += gy;
                    v_gz += gz;
                }
                if (need_ket) {
                    if (!same_CD) v_mu_r0 += kv.two_mu * r0;
                    v_wgx += kv.wC * gx;
                    v_wgy += kv.wC * gy;
                    v_wgz += kv.wC * gz;
                }
            }

            const double s_r0 = hsum(v_r0);
            const double s_g[3] = {hsum(v_gx), hsum(v_gy), hsum(v_gz)};
            if (need_c[0]) {
                for (int ax = 0; ax < 3; ++ax) {
                    acc[0][ax] += (-bp.two_mu * AB[ax]) * s_r0 + bp.w1 * s_g[ax];
                }
            }
            if (need_c[1]) {
                const double wB = 1.0 - bp.w1;
                for (int ax = 0; ax < 3; ++ax) {
                    acc[1][ax] += (bp.two_mu * AB[ax]) * s_r0 + wB * s_g[ax];
                }
            }
            if (need_ket) {
                const double s_mu = hsum(v_mu_r0);
                const double s_wg[3] = {hsum(v_wgx), hsum(v_wgy), hsum(v_wgz)};
                if (need_c[2]) {
                    for (int ax = 0; ax < 3; ++ax) {
                        acc[2][ax] += (-CD[ax]) * s_mu - s_wg[ax];
                    }
                }
                if (need_c[3]) {
                    for (int ax = 0; ax < 3; ++ax) {
                        acc[3][ax] += CD[ax] * s_mu - (s_g[ax] - s_wg[ax]);
                    }
                }
            }
        }
        for (int s = 0; s < 4; ++s) {
            for (int ax = 0; ax < 3; ++ax) {
                if (dst_ptrs[s][ax] != nullptr) {
                    dst_ptrs[s][ax][0] = config.prescale * acc[s][ax];
                }
            }
        }
        return true;
    }

    // General 1 <= la + lb <= 4 path (zero-memset E tables + pre-packed ket SIMD).
    constexpr int kMaxHOrder = 6;
    const auto& H = tetrahedral_hermite_tables<kMaxHOrder, true>();
    const int L_tot = lab + 1;
    const int nh_0 = num_tetrahedral_hermite(lab);
    const int nh_tot = num_tetrahedral_hermite(L_tot);
    const int nAB = ncart(la) * ncart(lb);

    double* block_ptrs[12]{};
    int block_idx[4][3];
    int nblocks = 0;
    for (int s = 0; s < 4; ++s) {
        for (int ax = 0; ax < 3; ++ax) {
            if (dst_ptrs[s][ax] != nullptr) {
                block_idx[s][ax] = nblocks;
                block_ptrs[nblocks++] = dst_ptrs[s][ax];
            } else {
                block_idx[s][ax] = -1;
            }
        }
    }

    scr.cart_acc.assign(static_cast<std::size_t>(nblocks) * static_cast<std::size_t>(nAB), 0.0);

    const int l1_ext = la + (need_c[0] ? 1 : 0);
    const int l2_ext = lb + (need_c[1] ? 1 : 0);
    const int nt0 = lab + 1;
    const int nt1 = lab + 2;

    Vec4d R_buf_a[56], R_buf_b[56];
    Vec4d S0_v[56]{}, Sw_v[56]{}, Smu_v[35]{};
    double S0[56]{}, Sw[56]{}, Smu[35]{};
    double E0[3][25 * 5];
    double EA[3][25 * 6];
    double EB[3][25 * 6];

    for (const auto& bp : bra_span) {
        if (need_c[0] || need_c[1] || need_c[3]) {
            for (int h = 0; h < nh_tot; ++h) S0_v[h] = Vec4d(0.0);
        }
        if (need_ket) {
            for (int h = 0; h < nh_tot; ++h) Sw_v[h] = Vec4d(0.0);
            if (!same_CD) {
                for (int h = 0; h < nh_0; ++h) Smu_v[h] = Vec4d(0.0);
            }
        }

        const Vec4d zeta_v(bp.zeta);
        const Vec4d bsc_v(bp.scale_over_zeta);
        const Vec4d P0_v(bp.P[0]), P1_v(bp.P[1]), P2_v(bp.P[2]);

        for (std::size_t c = 0; c < nchunks; ++c) {
            const auto& kv = ket_v[c];
            const Vec4d ze_v = zeta_v + kv.eta;
            const Vec4d inv_ze = Vec4d(1.0) / ze_v;
            const Vec4d rho_v = (zeta_v * kv.eta) * inv_ze;
            const Vec4d pq_v[3] = {P0_v - kv.Q0, P1_v - kv.Q1, P2_v - kv.Q2};
            const Vec4d T_v = rho_v * (pq_v[0] * pq_v[0] + pq_v[1] * pq_v[1] + pq_v[2] * pq_v[2]);

            Vec4d F_v[kMaxHOrder + 1];
            boys_func_maybe_lr_phmd(T_v, rho_v, L_tot, F_v, core);
            Vec4d fac = (kv.ket_pf * bsc_v) * phmd_sqrt(inv_ze);
            const Vec4d neg2r = Vec4d(-2.0) * rho_v;
            for (int m = 0; m <= L_tot; ++m) {
                F_v[m] *= fac;
                fac *= neg2r;
            }

            const Vec4d* R_v =
                eval_tetrahedral_hermite_r(L_tot, H, F_v, pq_v, R_buf_a, R_buf_b);
            if (need_c[0] || need_c[1] || need_c[3]) {
                for (int h = 0; h < nh_tot; ++h) S0_v[h] += R_v[h];
            }
            if (need_ket) {
                for (int h = 0; h < nh_tot; ++h) Sw_v[h] += kv.wC * R_v[h];
                if (!same_CD) {
                    for (int h = 0; h < nh_0; ++h) Smu_v[h] += kv.two_mu * R_v[h];
                }
            }
        }

        if (need_c[0] || need_c[1] || need_c[3]) {
            for (int h = 0; h < nh_tot; ++h) S0[h] = hsum(S0_v[h]);
        }
        if (need_ket) {
            for (int h = 0; h < nh_tot; ++h) Sw[h] = hsum(Sw_v[h]);
            if (!same_CD) {
                for (int h = 0; h < nh_0; ++h) Smu[h] = hsum(Smu_v[h]);
            }
        }

        const double inv2p = 0.5 * bp.inv_zeta;
        const double two_a = 2.0 * bp.alpha;
        const double two_b = 2.0 * bp.beta;
        for (int ax = 0; ax < 3; ++ax) {
            const auto axs = static_cast<std::size_t>(ax);
            const double PA = bp.P[ax] - A.center[axs];
            const double PB = bp.P[ax] - B.center[axs];
            double E_raw[6][6][11];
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
                    const int base0 = (i * (lb + 1) + j) * nt0;
                    for (int t = 0; t <= i + j; ++t) E0[ax][base0 + t] = E_raw[i][j][t];
                    if (need_c[0]) {
                        const int base1 = (i * (lb + 1) + j) * nt1;
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = (t <= i + 1 + j) ? (two_a * E_raw[i + 1][j][t]) : 0.0;
                            if (i > 0 && t <= i - 1 + j) {
                                v -= static_cast<double>(i) * E_raw[i - 1][j][t];
                            }
                            EA[ax][base1 + t] = v;
                        }
                    }
                    if (need_c[1]) {
                        const int base1 = (i * (lb + 1) + j) * nt1;
                        for (int t = 0; t <= i + j + 1; ++t) {
                            double v = (t <= i + j + 1) ? (two_b * E_raw[i][j + 1][t]) : 0.0;
                            if (j > 0 && t <= i + j - 1) {
                                v -= static_cast<double>(j) * E_raw[i][j - 1][t];
                            }
                            EB[ax][base1 + t] = v;
                        }
                    }
                }
            }
        }

        for (int s = 0; s < 2; ++s) {
            if (!need_c[s]) continue;
            const auto& Ed = (s == 0) ? EA : EB;
            for (int ax = 0; ax < 3; ++ax) {
                const int blk = block_idx[s][ax];
                if (blk < 0) continue;
                contract_bra_1col_hermite(
                    la, lb,
                    ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                    ax == 0 ? Ed[0] : E0[0], ax == 0 ? nt1 : nt0,
                    ax == 1 ? Ed[1] : E0[1], ax == 1 ? nt1 : nt0,
                    ax == 2 ? Ed[2] : E0[2], ax == 2 ? nt1 : nt0,
                    S0, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
            }
        }

        if (need_c[2]) {
            double KC[35];
            for (int ax = 0; ax < 3; ++ax) {
                const int blk = block_idx[2][ax];
                if (blk < 0) continue;
                const short* sh1 = H.shift1[ax];
                if (same_CD) {
                    for (int h = 0; h < nh_0; ++h) KC[h] = -Sw[sh1[h]];
                } else {
                    const double mcd = -CD[ax];
                    for (int h = 0; h < nh_0; ++h) KC[h] = mcd * Smu[h] - Sw[sh1[h]];
                }
                contract_bra_1col_hermite(
                    la, lb, 0, 0, 0,
                    E0[0], nt0, E0[1], nt0, E0[2], nt0,
                    KC, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
            }
        }
        if (need_c[3]) {
            double KD[35];
            for (int ax = 0; ax < 3; ++ax) {
                const int blk = block_idx[3][ax];
                if (blk < 0) continue;
                const short* sh1 = H.shift1[ax];
                if (same_CD) {
                    for (int h = 0; h < nh_0; ++h) KD[h] = -(S0[sh1[h]] - Sw[sh1[h]]);
                } else {
                    const double pcd = CD[ax];
                    for (int h = 0; h < nh_0; ++h) {
                        KD[h] = pcd * Smu[h] - (S0[sh1[h]] - Sw[sh1[h]]);
                    }
                }
                contract_bra_1col_hermite(
                    la, lb, 0, 0, 0,
                    E0[0], nt0, E0[1], nt0, E0[2], nt0,
                    KD, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
            }
        }
    }

    const std::array<int, 4> l_4d{la, lb, 0, 0};
    const std::array<ShellAxisMode, 4> modes_4d{
        config.axis_modes[static_cast<std::size_t>(orig[0])],
        config.axis_modes[static_cast<std::size_t>(orig[1])],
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
    return true;
}

// 1-pass (a, b | s, s) / (s, s | c, d) 2nd derivative evaluator.
inline bool try_compute_hermite_ss_side_deriv2(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    const std::array<double*, 144>& out,
    SsSideDerivScratch& scr)
{
    if (eval_mask == 0) return true;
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
    const int orig[4] = {
        swap_sides ? 2 : 0,
        swap_sides ? 3 : 1,
        swap_sides ? 0 : 2,
        swap_sides ? 1 : 3,
    };
    const md_eri::Shell& A = *shells[static_cast<std::size_t>(orig[0])];
    const md_eri::Shell& B = *shells[static_cast<std::size_t>(orig[1])];
    const md_eri::Shell& C = *shells[static_cast<std::size_t>(orig[2])];
    const md_eri::Shell& D = *shells[static_cast<std::size_t>(orig[3])];

    const bool ab_has_unit = is_unit_shell(A) || is_unit_shell(B);
    const bool cd_has_unit = is_unit_shell(C) || is_unit_shell(D);
    const int la = A.l, lb = B.l;
    const int lab = la + lb;
    if (lab > 4) return false;
    if (config.kernel == nullptr) {
        if (n_units == 1) {
            if (lab != 0) return false;
        } else {
            if (lab != 0 || k01 < 4u || k23 < 4u) return false;
        }
    }

    bool need_pair[4][4]{};
    int block_idx[12][12];
    for (int p = 0; p < 12; ++p)
        for (int q = 0; q < 12; ++q) block_idx[p][q] = -1;

    double* block_ptrs[78]{};
    int nblocks = 0;
    for (int s1 = 0; s1 < 4; ++s1) {
        const int o1 = orig[s1];
        if ((eval_mask & (1u << o1)) == 0) continue;
        for (int s2 = s1; s2 < 4; ++s2) {
            const int o2 = orig[s2];
            if ((eval_mask & (1u << o2)) == 0) continue;
            for (int ax1 = 0; ax1 < 3; ++ax1) {
                for (int ax2 = (s1 == s2 ? ax1 : 0); ax2 < 3; ++ax2) {
                    int p_o = 3 * o1 + ax1;
                    int q_o = 3 * o2 + ax2;
                    if (p_o > q_o) std::swap(p_o, q_o);
                    double* dst = out[static_cast<std::size_t>(p_o * 12 + q_o)];
                    if (dst != nullptr) {
                        const int pc = 3 * s1 + ax1;
                        const int qc = 3 * s2 + ax2;
                        block_idx[pc][qc] = nblocks;
                        block_ptrs[nblocks++] = dst;
                        need_pair[s1][s2] = true;
                    }
                }
            }
        }
    }
    if (nblocks == 0) return true;

    const std::size_t out_size =
        static_cast<std::size_t>(axis_output_dim(A.l, config.axis_modes[static_cast<std::size_t>(orig[0])])) *
        static_cast<std::size_t>(axis_output_dim(B.l, config.axis_modes[static_cast<std::size_t>(orig[1])]));

    auto zero_all = [&]() {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(block_ptrs[b], block_ptrs[b] + out_size, 0.0);
        }
    };

    if (config.kernel != nullptr && config.kernel->terms.empty()) {
        zero_all();
        return true;
    }

    phmd_pool_cache().begin();
    const double prec = config.precision;
    fill_ss_pairs_from_phmd(A, B, 2, prec, scr.bra_buf);
    if (scr.bra_buf.empty()) {
        zero_all();
        return true;
    }
    fill_ss_pairs_from_phmd(C, D, 2, prec, scr.ket_buf);
    if (scr.ket_buf.empty()) {
        zero_all();
        return true;
    }
    const std::span<const SsPrimPair> bra_span = scr.bra_buf;
    const std::span<const SsPrimPair> ket_span = scr.ket_buf;

    SsKetSimd4 ket_stk[32];
    const SsKetSimd4* ket_v = nullptr;
    const std::size_t nchunks = pack_ket_simd4(ket_span, ket_stk, 32u, scr.ket_simd_heap, ket_v);

    const PhmdCoreParams core = make_phmd_core_params(config);
    const double CD[3] = {
        cd_has_unit ? 0.0 : (C.center[0] - D.center[0]),
        cd_has_unit ? 0.0 : (C.center[1] - D.center[1]),
        cd_has_unit ? 0.0 : (C.center[2] - D.center[2]),
    };
    const bool same_CD = cd_has_unit || (CD[0] == 0.0 && CD[1] == 0.0 && CD[2] == 0.0);

    const bool any_bra_bra = need_pair[0][0] || need_pair[0][1] || need_pair[1][1];
    const bool any_bra_C = need_pair[0][2] || need_pair[1][2];
    const bool any_bra_D = need_pair[0][3] || need_pair[1][3];
    const bool any_bra_ket = any_bra_C || any_bra_D;
    const bool any_ket_ket = need_pair[2][2] || need_pair[2][3] || need_pair[3][3];
    const bool any_ket = any_bra_ket || any_ket_ket;

    constexpr int kMaxHOrder = 6;
    const auto& H = tetrahedral_hermite_tables<kMaxHOrder, true>();
    const int L_tot = lab + 2;
    const int nh_0 = num_tetrahedral_hermite(lab);
    const int nh_1 = num_tetrahedral_hermite(lab + 1);
    const int nh_2 = num_tetrahedral_hermite(L_tot);
    const int nAB = ncart(la) * ncart(lb);

    scr.cart_acc.assign(static_cast<std::size_t>(nblocks) * static_cast<std::size_t>(nAB), 0.0);

    const bool need_S0 = any_bra_bra || any_bra_D || need_pair[3][3];
    const bool need_Sw = any_bra_ket || need_pair[2][3] || need_pair[3][3];
    const bool need_Sw2 = any_ket_ket;
    const bool need_Smu = (!same_CD && any_ket) || any_ket_ket;
    const bool need_Smuw = !same_CD && any_ket_ket;
    const bool need_Smu2 = !same_CD && any_ket_ket;
    const int n_Smu = same_CD ? nh_0 : nh_1;

    // Fast path for (s, s | s, s) d2: closed-form 10-element Hermite R_tuv, no E_raw!
    if (lab == 0) {
        const double AB[3] = {
            ab_has_unit ? 0.0 : (A.center[0] - B.center[0]),
            ab_has_unit ? 0.0 : (A.center[1] - B.center[1]),
            ab_has_unit ? 0.0 : (A.center[2] - B.center[2]),
        };
        Vec4d S0_v[10]{}, Sw_v[10]{}, Sw2_v[10]{}, Smu_v[4]{}, Smuw_v[4]{}, Smu2_v0(0.0);
        double S0[10]{}, Sw[10]{}, Sw2[10]{}, Smu[4]{}, Smuw[4]{}, Smu2_0 = 0.0;

        for (const auto& bp : bra_span) {
            if (need_S0) for (int h = 0; h < 10; ++h) S0_v[h] = Vec4d(0.0);
            if (need_Sw) for (int h = 0; h < 10; ++h) Sw_v[h] = Vec4d(0.0);
            if (need_Sw2) for (int h = 0; h < 10; ++h) Sw2_v[h] = Vec4d(0.0);
            if (need_Smu) for (int h = 0; h < n_Smu; ++h) Smu_v[h] = Vec4d(0.0);
            if (need_Smuw) for (int h = 0; h < 4; ++h) Smuw_v[h] = Vec4d(0.0);
            Smu2_v0 = Vec4d(0.0);

            const Vec4d zeta_v(bp.zeta);
            const Vec4d bsc_v(bp.scale_over_zeta);
            const Vec4d P0_v(bp.P[0]), P1_v(bp.P[1]), P2_v(bp.P[2]);

            for (std::size_t c = 0; c < nchunks; ++c) {
                const auto& kv = ket_v[c];
                const Vec4d ze_v = zeta_v + kv.eta;
                const Vec4d inv_ze = Vec4d(1.0) / ze_v;
                const Vec4d rho_v = (zeta_v * kv.eta) * inv_ze;
                const Vec4d dx = P0_v - kv.Q0;
                const Vec4d dy = P1_v - kv.Q1;
                const Vec4d dz = P2_v - kv.Q2;
                const Vec4d T_v = rho_v * (dx * dx + dy * dy + dz * dz);

                Vec4d F_v[3];
                boys_func_maybe_lr_phmd(T_v, rho_v, 2, F_v, core);
                const Vec4d pf = (kv.ket_pf * bsc_v) * phmd_sqrt(inv_ze);
                const Vec4d neg2r = Vec4d(-2.0) * rho_v;
                const Vec4d g0 = pf * F_v[0];
                const Vec4d g1 = neg2r * (pf * F_v[1]);
                const Vec4d g2 = (neg2r * neg2r) * (pf * F_v[2]);

                // Exact tetrahedral Hermite ordering for L = 2 (0:000, 1:100, 2:010, 3:001,
                // 4:200, 5:110, 6:101, 7:020, 8:011, 9:002).
                const Vec4d R_v[10] = {
                    g0,
                    dx * g1, dy * g1, dz * g1,
                    dx * dx * g2 + g1, dx * dy * g2, dx * dz * g2,
                    dy * dy * g2 + g1, dy * dz * g2, dz * dz * g2 + g1,
                };
                if (need_S0) for (int h = 0; h < 10; ++h) S0_v[h] += R_v[h];
                if (need_Sw) for (int h = 0; h < 10; ++h) Sw_v[h] += kv.wC * R_v[h];
                if (need_Sw2) {
                    const Vec4d w2 = kv.wC * kv.wC;
                    for (int h = 0; h < 10; ++h) Sw2_v[h] += w2 * R_v[h];
                }
                if (need_Smu) {
                    for (int h = 0; h < n_Smu; ++h) Smu_v[h] += kv.two_mu * R_v[h];
                    if (need_Smuw) {
                        const Vec4d mw = kv.two_mu * kv.wC;
                        for (int h = 0; h < 4; ++h) Smuw_v[h] += mw * R_v[h];
                    }
                    if (need_Smu2) Smu2_v0 += (kv.two_mu * kv.two_mu) * R_v[0];
                }
            }

            if (need_S0) for (int h = 0; h < 10; ++h) S0[h] = hsum(S0_v[h]);
            if (need_Sw) for (int h = 0; h < 10; ++h) Sw[h] = hsum(Sw_v[h]);
            if (need_Sw2) for (int h = 0; h < 10; ++h) Sw2[h] = hsum(Sw2_v[h]);
            if (need_Smu) for (int h = 0; h < n_Smu; ++h) Smu[h] = hsum(Smu_v[h]);
            if (need_Smuw) for (int h = 0; h < 4; ++h) Smuw[h] = hsum(Smuw_v[h]);
            if (need_Smu2) Smu2_0 = hsum(Smu2_v0);

            const double gA[3] = {-bp.two_mu * AB[0], -bp.two_mu * AB[1], -bp.two_mu * AB[2]};
            const double wA = bp.w1;
            const double wB = 1.0 - wA;
            double* const dst_c = scr.cart_acc.data();

            if (need_pair[0][0]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const int blk = block_idx[i][j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        dst_c[blk] += (gA[i] * gA[j] - (i == j ? bp.two_mu : 0.0)) * S0[0] +
                                      wA * (gA[i] * S0[1 + j] + gA[j] * S0[1 + i]) +
                                      (wA * wA) * S0[sij];
                    }
                }
            }
            if (need_pair[0][1]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const int blk = block_idx[i][3 + j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        dst_c[blk] += (-gA[i] * gA[j] + (i == j ? bp.two_mu : 0.0)) * S0[0] +
                                      gA[i] * wB * S0[1 + j] - wA * gA[j] * S0[1 + i] +
                                      (wA * wB) * S0[sij];
                    }
                }
            }
            if (need_pair[1][1]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const int blk = block_idx[3 + i][3 + j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        dst_c[blk] += (gA[i] * gA[j] - (i == j ? bp.two_mu : 0.0)) * S0[0] -
                                      wB * (gA[i] * S0[1 + j] + gA[j] * S0[1 + i]) +
                                      (wB * wB) * S0[sij];
                    }
                }
            }
            if (any_bra_C) {
                double KC[3][4];
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    const short* sh1 = H.shift1[ax2];
                    if (same_CD) {
                        for (int h = 0; h < 4; ++h) KC[ax2][h] = -Sw[sh1[h]];
                    } else {
                        const double mcd = -CD[ax2];
                        for (int h = 0; h < 4; ++h) KC[ax2][h] = mcd * Smu[h] - Sw[sh1[h]];
                    }
                }
                if (need_pair[0][2]) {
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int blk = block_idx[i][6 + j];
                            if (blk >= 0) dst_c[blk] += gA[i] * KC[j][0] + wA * KC[j][1 + i];
                        }
                    }
                }
                if (need_pair[1][2]) {
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int blk = block_idx[3 + i][6 + j];
                            if (blk >= 0) dst_c[blk] += (-gA[i]) * KC[j][0] + wB * KC[j][1 + i];
                        }
                    }
                }
            }
            if (any_bra_D) {
                double KD[3][4];
                for (int ax2 = 0; ax2 < 3; ++ax2) {
                    const short* sh1 = H.shift1[ax2];
                    if (same_CD) {
                        for (int h = 0; h < 4; ++h) KD[ax2][h] = -(S0[sh1[h]] - Sw[sh1[h]]);
                    } else {
                        const double pcd = CD[ax2];
                        for (int h = 0; h < 4; ++h) KD[ax2][h] = pcd * Smu[h] - (S0[sh1[h]] - Sw[sh1[h]]);
                    }
                }
                if (need_pair[0][3]) {
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int blk = block_idx[i][9 + j];
                            if (blk >= 0) dst_c[blk] += gA[i] * KD[j][0] + wA * KD[j][1 + i];
                        }
                    }
                }
                if (need_pair[1][3]) {
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int blk = block_idx[3 + i][9 + j];
                            if (blk >= 0) dst_c[blk] += (-gA[i]) * KD[j][0] + wB * KD[j][1 + i];
                        }
                    }
                }
            }
            if (need_pair[2][2]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const int blk = block_idx[6 + i][6 + j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        const double diag = (i == j) ? Smu[0] : 0.0;
                        dst_c[blk] += same_CD
                                          ? (Sw2[sij] - diag)
                                          : (CD[i] * CD[j] * Smu2_0 - diag +
                                             CD[i] * Smuw[1 + j] + CD[j] * Smuw[1 + i] + Sw2[sij]);
                    }
                }
            }
            if (need_pair[2][3]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        const int blk = block_idx[6 + i][9 + j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        const double diag = (i == j) ? Smu[0] : 0.0;
                        dst_c[blk] += same_CD
                                          ? ((Sw[sij] - Sw2[sij]) + diag)
                                          : (-CD[i] * CD[j] * Smu2_0 + diag +
                                             CD[i] * (Smu[1 + j] - Smuw[1 + j]) -
                                             CD[j] * Smuw[1 + i] + (Sw[sij] - Sw2[sij]));
                    }
                }
            }
            if (need_pair[3][3]) {
                for (int i = 0; i < 3; ++i) {
                    for (int j = i; j < 3; ++j) {
                        const int blk = block_idx[9 + i][9 + j];
                        if (blk < 0) continue;
                        const int sij = 4 + hermite_pair_shift2_idx(i, j);
                        const double diag = (i == j) ? Smu[0] : 0.0;
                        dst_c[blk] += same_CD
                                          ? ((S0[sij] - 2.0 * Sw[sij] + Sw2[sij]) - diag)
                                          : (CD[i] * CD[j] * Smu2_0 - diag -
                                             CD[i] * (Smu[1 + j] - Smuw[1 + j]) -
                                             CD[j] * (Smu[1 + i] - Smuw[1 + i]) +
                                             (S0[sij] - 2.0 * Sw[sij] + Sw2[sij]));
                    }
                }
            }
        }
        for (int blk = 0; blk < nblocks; ++blk) {
            block_ptrs[blk][0] = config.prescale * scr.cart_acc[static_cast<std::size_t>(blk)];
        }
        return true;
    }

    // General 1 <= la + lb <= 4 d2 path (zero-memset E tables + pre-packed ket SIMD).
    const int dA_max = need_pair[0][0] ? 2 : ((need_pair[0][1] || need_pair[0][2] || need_pair[0][3]) ? 1 : 0);
    const int dB_max = need_pair[1][1] ? 2 : ((need_pair[0][1] || need_pair[1][2] || need_pair[1][3]) ? 1 : 0);
    const int l1_ext = la + dA_max;
    const int l2_ext = lb + dB_max;
    const int nt0 = lab + 1;
    const int nt1 = lab + 2;
    const int nt2 = lab + 3;

    Vec4d R_buf_a[84], R_buf_b[84];
    Vec4d S0_v[84]{}, Sw_v[84]{}, Sw2_v[84]{}, Smu_v[56]{}, Smuw_v[56]{}, Smu2_v[35]{};
    double S0[84]{}, Sw[84]{}, Sw2[84]{}, Smu[56]{}, Smuw[56]{}, Smu2[35]{};
    double E0[3][25 * 5];
    double EA[3][25 * 6];
    double EB[3][25 * 6];
    double EAA[3][25 * 7];
    double EAB[3][25 * 7];
    double EBB[3][25 * 7];

    for (const auto& bp : bra_span) {
        if (need_S0) for (int h = 0; h < nh_2; ++h) S0_v[h] = Vec4d(0.0);
        if (need_Sw) for (int h = 0; h < nh_2; ++h) Sw_v[h] = Vec4d(0.0);
        if (need_Sw2) for (int h = 0; h < nh_2; ++h) Sw2_v[h] = Vec4d(0.0);
        if (need_Smu) for (int h = 0; h < n_Smu; ++h) Smu_v[h] = Vec4d(0.0);
        if (need_Smuw) for (int h = 0; h < nh_1; ++h) Smuw_v[h] = Vec4d(0.0);
        if (need_Smu2) for (int h = 0; h < nh_0; ++h) Smu2_v[h] = Vec4d(0.0);

        const Vec4d zeta_v(bp.zeta);
        const Vec4d bsc_v(bp.scale_over_zeta);
        const Vec4d P0_v(bp.P[0]), P1_v(bp.P[1]), P2_v(bp.P[2]);

        for (std::size_t c = 0; c < nchunks; ++c) {
            const auto& kv = ket_v[c];
            const Vec4d ze_v = zeta_v + kv.eta;
            const Vec4d inv_ze = Vec4d(1.0) / ze_v;
            const Vec4d rho_v = (zeta_v * kv.eta) * inv_ze;
            const Vec4d pq_v[3] = {P0_v - kv.Q0, P1_v - kv.Q1, P2_v - kv.Q2};
            const Vec4d T_v = rho_v * (pq_v[0] * pq_v[0] + pq_v[1] * pq_v[1] + pq_v[2] * pq_v[2]);

            Vec4d F_v[kMaxHOrder + 1];
            boys_func_maybe_lr_phmd(T_v, rho_v, L_tot, F_v, core);
            Vec4d fac = (kv.ket_pf * bsc_v) * phmd_sqrt(inv_ze);
            const Vec4d neg2r = Vec4d(-2.0) * rho_v;
            for (int m = 0; m <= L_tot; ++m) {
                F_v[m] *= fac;
                fac *= neg2r;
            }

            const Vec4d* R_v =
                eval_tetrahedral_hermite_r(L_tot, H, F_v, pq_v, R_buf_a, R_buf_b);

            if (need_S0) {
                for (int h = 0; h < nh_2; ++h) S0_v[h] += R_v[h];
            }
            if (need_Sw) {
                for (int h = 0; h < nh_2; ++h) Sw_v[h] += kv.wC * R_v[h];
            }
            if (need_Sw2) {
                const Vec4d wC2_v = kv.wC * kv.wC;
                for (int h = 0; h < nh_2; ++h) Sw2_v[h] += wC2_v * R_v[h];
            }
            if (need_Smu) {
                for (int h = 0; h < n_Smu; ++h) Smu_v[h] += kv.two_mu * R_v[h];
                if (need_Smuw) {
                    const Vec4d tmuw_v = kv.two_mu * kv.wC;
                    for (int h = 0; h < nh_1; ++h) Smuw_v[h] += tmuw_v * R_v[h];
                }
                if (need_Smu2) {
                    const Vec4d tmu2_v = kv.two_mu * kv.two_mu;
                    for (int h = 0; h < nh_0; ++h) Smu2_v[h] += tmu2_v * R_v[h];
                }
            }
        }

        if (need_S0) for (int h = 0; h < nh_2; ++h) S0[h] = hsum(S0_v[h]);
        if (need_Sw) for (int h = 0; h < nh_2; ++h) Sw[h] = hsum(Sw_v[h]);
        if (need_Sw2) for (int h = 0; h < nh_2; ++h) Sw2[h] = hsum(Sw2_v[h]);
        if (need_Smu) for (int h = 0; h < n_Smu; ++h) Smu[h] = hsum(Smu_v[h]);
        if (need_Smuw) for (int h = 0; h < nh_1; ++h) Smuw[h] = hsum(Smuw_v[h]);
        if (need_Smu2) for (int h = 0; h < nh_0; ++h) Smu2[h] = hsum(Smu2_v[h]);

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
                    const int b0 = (i * (lb + 1) + j) * nt0;
                    const int b1 = (i * (lb + 1) + j) * nt1;
                    const int b2 = (i * (lb + 1) + j) * nt2;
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
                    if (need_pair[0][0]) {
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
                    if (need_pair[0][1]) {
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
                    if (need_pair[1][1]) {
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
                        contract_bra_1col_hermite(
                            la, lb, dx[0], dx[1], dx[2],
                            Ep[0], nt_p[0], Ep[1], nt_p[1], Ep[2], nt_p[2],
                            S0, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }

        // 2) Bra-Ket cross blocks (AC, BC, AD, BD).
        if (any_bra_C) {
            double KC[3][56];
            for (int ax2 = 0; ax2 < 3; ++ax2) {
                const short* sh1 = H.shift1[ax2];
                if (same_CD) {
                    for (int h = 0; h < nh_1; ++h) KC[ax2][h] = -Sw[sh1[h]];
                } else {
                    const double mcd = -CD[ax2];
                    for (int h = 0; h < nh_1; ++h) KC[ax2][h] = mcd * Smu[h] - Sw[sh1[h]];
                }
            }
            for (int s1 = 0; s1 < 2; ++s1) {
                if (!need_pair[s1][2]) continue;
                const auto& Ed = (s1 == 0) ? EA : EB;
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    for (int ax2 = 0; ax2 < 3; ++ax2) {
                        const int blk = block_idx[3 * s1 + ax1][6 + ax2];
                        if (blk < 0) continue;
                        contract_bra_1col_hermite(
                            la, lb,
                            ax1 == 0 ? 1 : 0, ax1 == 1 ? 1 : 0, ax1 == 2 ? 1 : 0,
                            ax1 == 0 ? Ed[0] : E0[0], ax1 == 0 ? nt1 : nt0,
                            ax1 == 1 ? Ed[1] : E0[1], ax1 == 1 ? nt1 : nt0,
                            ax1 == 2 ? Ed[2] : E0[2], ax1 == 2 ? nt1 : nt0,
                            KC[ax2], H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }
        if (any_bra_D) {
            double KD[3][56];
            for (int ax2 = 0; ax2 < 3; ++ax2) {
                const short* sh1 = H.shift1[ax2];
                if (same_CD) {
                    for (int h = 0; h < nh_1; ++h) KD[ax2][h] = -(S0[sh1[h]] - Sw[sh1[h]]);
                } else {
                    const double pcd = CD[ax2];
                    for (int h = 0; h < nh_1; ++h) {
                        KD[ax2][h] = pcd * Smu[h] - (S0[sh1[h]] - Sw[sh1[h]]);
                    }
                }
            }
            for (int s1 = 0; s1 < 2; ++s1) {
                if (!need_pair[s1][3]) continue;
                const auto& Ed = (s1 == 0) ? EA : EB;
                for (int ax1 = 0; ax1 < 3; ++ax1) {
                    for (int ax2 = 0; ax2 < 3; ++ax2) {
                        const int blk = block_idx[3 * s1 + ax1][9 + ax2];
                        if (blk < 0) continue;
                        contract_bra_1col_hermite(
                            la, lb,
                            ax1 == 0 ? 1 : 0, ax1 == 1 ? 1 : 0, ax1 == 2 ? 1 : 0,
                            ax1 == 0 ? Ed[0] : E0[0], ax1 == 0 ? nt1 : nt0,
                            ax1 == 1 ? Ed[1] : E0[1], ax1 == 1 ? nt1 : nt0,
                            ax1 == 2 ? Ed[2] : E0[2], ax1 == 2 ? nt1 : nt0,
                            KD[ax2], H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                    }
                }
            }
        }

        // 3) Ket-Ket blocks (CC, CD, DD) against E0.
        if (need_pair[2][2]) {
            double KCC[35];
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    const int blk = block_idx[6 + i][6 + j];
                    if (blk < 0) continue;
                    const short* sh_i = H.shift1[i];
                    const short* sh_j = H.shift1[j];
                    const short* sh_ij = H.shift2[hermite_pair_shift2_idx(i, j)];
                    const bool diag = (i == j);
                    if (same_CD) {
                        for (int h = 0; h < nh_0; ++h) {
                            KCC[h] = Sw2[sh_ij[h]] - (diag ? Smu[h] : 0.0);
                        }
                    } else {
                        const double cd_ij = CD[i] * CD[j];
                        for (int h = 0; h < nh_0; ++h) {
                            KCC[h] = cd_ij * Smu2[h] - (diag ? Smu[h] : 0.0) +
                                     CD[i] * Smuw[sh_j[h]] + CD[j] * Smuw[sh_i[h]] +
                                     Sw2[sh_ij[h]];
                        }
                    }
                    contract_bra_1col_hermite(
                        la, lb, 0, 0, 0,
                        E0[0], nt0, E0[1], nt0, E0[2], nt0,
                        KCC, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                }
            }
        }
        if (need_pair[2][3]) {
            double KCD[35];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const int blk = block_idx[6 + i][9 + j];
                    if (blk < 0) continue;
                    const short* sh_i = H.shift1[i];
                    const short* sh_j = H.shift1[j];
                    const short* sh_ij = H.shift2[hermite_pair_shift2_idx(i, j)];
                    const bool diag = (i == j);
                    if (same_CD) {
                        for (int h = 0; h < nh_0; ++h) {
                            const int sij = sh_ij[h];
                            KCD[h] = (Sw[sij] - Sw2[sij]) + (diag ? Smu[h] : 0.0);
                        }
                    } else {
                        const double cd_ij = CD[i] * CD[j];
                        for (int h = 0; h < nh_0; ++h) {
                            const int sj = sh_j[h];
                            const int si = sh_i[h];
                            const int sij = sh_ij[h];
                            KCD[h] = -cd_ij * Smu2[h] + (diag ? Smu[h] : 0.0) +
                                     CD[i] * (Smu[sj] - Smuw[sj]) - CD[j] * Smuw[si] +
                                     (Sw[sij] - Sw2[sij]);
                        }
                    }
                    contract_bra_1col_hermite(
                        la, lb, 0, 0, 0,
                        E0[0], nt0, E0[1], nt0, E0[2], nt0,
                        KCD, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                }
            }
        }
        if (need_pair[3][3]) {
            double KDD[35];
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j) {
                    const int blk = block_idx[9 + i][9 + j];
                    if (blk < 0) continue;
                    const short* sh_i = H.shift1[i];
                    const short* sh_j = H.shift1[j];
                    const short* sh_ij = H.shift2[hermite_pair_shift2_idx(i, j)];
                    const bool diag = (i == j);
                    if (same_CD) {
                        for (int h = 0; h < nh_0; ++h) {
                            const int sij = sh_ij[h];
                            KDD[h] = (S0[sij] - 2.0 * Sw[sij] + Sw2[sij]) -
                                     (diag ? Smu[h] : 0.0);
                        }
                    } else {
                        const double cd_ij = CD[i] * CD[j];
                        for (int h = 0; h < nh_0; ++h) {
                            const int sj = sh_j[h];
                            const int si = sh_i[h];
                            const int sij = sh_ij[h];
                            KDD[h] = cd_ij * Smu2[h] - (diag ? Smu[h] : 0.0) -
                                     CD[i] * (Smu[sj] - Smuw[sj]) - CD[j] * (Smu[si] - Smuw[si]) +
                                     (S0[sij] - 2.0 * Sw[sij] + Sw2[sij]);
                        }
                    }
                    contract_bra_1col_hermite(
                        la, lb, 0, 0, 0,
                        E0[0], nt0, E0[1], nt0, E0[2], nt0,
                        KDD, H, scr.cart_acc.data() + static_cast<std::size_t>(blk * nAB));
                }
            }
        }
    }

    const std::array<int, 4> l_4d{la, lb, 0, 0};
    const std::array<ShellAxisMode, 4> modes_4d{
        config.axis_modes[static_cast<std::size_t>(orig[0])],
        config.axis_modes[static_cast<std::size_t>(orig[1])],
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
    return true;
}

}  // namespace libaoint::engine::detail
