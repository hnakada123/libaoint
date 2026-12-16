// SPDX-License-Identifier: Apache-2.0

#include "df_3center.hpp"

#include "axis_transform.hpp"
#include "df_hermite_internal.hpp"
#include "engine_scratch.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "rys_df_3center.hpp"
#include "simd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>

namespace libaoint::engine {

namespace {

using namespace detail_df;

struct Df3cScratch {
    HermitePairExpansion ket;
    std::vector<double> Y_herm, Y_slots, Y_ij_out, p_ij_buf, K1;
    std::vector<Vec4d> R_v, Rnext_v;
    std::array<std::vector<double>, 4> R_lanes;
    std::vector<DfPrim1c> primP_vec;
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
    std::vector<DfPrim1c>* primP_scr =
        (P.primitives.size() > 64u) ? &df3c_scratch().primP_vec : nullptr;
    DfPrim1c* p_list = nullptr;
    const int nP = extract_df_primitives(P, shP, config.precision, primP_stk, primP_scr, p_list);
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
        {
            double max_p_exp = 0.0, max_q_zeta = 0.0;
            for (int ip = 0; ip < nP; ++ip) max_p_exp = std::max(max_p_exp, p_list[ip].exp);
            for (const auto& kp : kpairs) max_q_zeta = std::max(max_q_zeta, kp.pair.zeta);
            if (!std::isfinite(max_p_exp + max_q_zeta)) {
                throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
            }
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
    {
        double max_p_exp = 0.0, max_q_exp = 0.0;
        for (int ip = 0; ip < nP; ++ip) max_p_exp = std::max(max_p_exp, p_list[ip].exp);
        for (std::size_t ik = 0; ik < scr.ket.npair; ++ik) {
            max_q_exp = std::max(max_q_exp, scr.ket.p[ik]);
        }
        if (!std::isfinite(max_p_exp + max_q_exp)) {
            throw std::invalid_argument("libaoint: primitive exponent sum overflowed");
        }
    }

    for (int ip = 0; ip < nP; ++ip) {
        const auto& pp = p_list[ip];
        std::memset(scr.Y_herm.data(), 0, yh_sz * sizeof(double));

        for_each_ket_hermite_r(
            L, pp.exp, P0, P1, P2, kTwoPi52 * pp.pref_sp0,
            scr.ket, H, /*force_scalar=*/(L > kBoysMaxM),
            r_a, r_b, scr.R_v.data(), scr.Rnext_v.data(), scr.R_lanes,
            [&](double rho, double T, double pref, double* G) {
                eval_df_core_scaled_scalar(config.kernel, rsh, rho, T, pref, L, G);
            },
            [&](Vec4d rho_v, Vec4d T_v, Vec4d pref_v, Vec4d* G_v) {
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

Df3cSimdRunResult try_compute_df_3center_aux_simd_run_d0(
    const QuartetConfig& base_cfg,
    const md_eri::Shell* aux_shells_begin,
    const ShellAxisMode* aux_modes_begin,
    const std::uint8_t* pass_flags,
    const std::size_t* out_offs,
    int offset,
    int count,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* out_base,
    std::uint8_t* nonzero_flags)
{
    if (base_cfg.kernel != nullptr || offset >= count) return {offset, 0u};
    const md_eri::Shell& sh0 = aux_shells_begin[offset];
    if (sh0.primitives.size() != 1u) return {offset, 0u};

    const ShellAxisMode mode0 = aux_modes_begin[offset];
    std::array<const md_eri::Shell*, 4> batch_shells{&sh0, nullptr, nullptr, nullptr};
    std::array<double*, 4> batch_outs{out_base + out_offs[offset], nullptr, nullptr, nullptr};
    int n_batch = 1;
    int scan = offset + 1;
    while (scan < count && n_batch < 4) {
        const md_eri::Shell& sh_s = aux_shells_begin[scan];
        if (sh_s.l != sh0.l ||
            aux_modes_begin[scan] != mode0 ||
            sh_s.primitives.size() != 1u ||
            sh_s.center != sh0.center) {
            break;
        }
        if (!pass_flags[scan]) {
            ++scan;
            continue;
        }
        batch_shells[static_cast<std::size_t>(n_batch)] = &sh_s;
        batch_outs[static_cast<std::size_t>(n_batch)] = out_base + out_offs[scan];
        ++n_batch;
        ++scan;
    }
    if (n_batch < 2) return {offset, 0u};

    QuartetConfig cfg = base_cfg;
    cfg.axis_modes = {
        ShellAxisMode::uniform_cartesian,
        mode0,
        mode_obs1,
        mode_obs2,
    };
    if (!compute_df_3center_aux_batch_d0(
            cfg, batch_shells.data(), n_batch, mode0,
            s_obs1, mode_obs1, s_obs2, mode_obs2,
            p_on_bra, batch_outs.data())) {
        return {offset, 0u};
    }

    for (int r = offset; r < scan; ++r) {
        if (!pass_flags[r]) {
            std::fill_n(out_base + out_offs[r], out_offs[r + 1] - out_offs[r], 0.0);
            if (nonzero_flags != nullptr) nonzero_flags[r] = 0u;
        } else if (nonzero_flags != nullptr) {
            nonzero_flags[r] = 1u;
        }
    }
    return {scan, static_cast<std::size_t>(n_batch)};
}

}  // namespace libaoint::engine
