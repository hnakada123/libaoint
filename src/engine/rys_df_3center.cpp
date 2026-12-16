// SPDX-License-Identifier: Apache-2.0
//
// 4-lane SIMD Direct Rys batch evaluator for 3-centre DF integrals
// (`BraKet::xs_xx` / `xx_xs`, `deriv_order == 0`) over 2..4 single-primitive
// auxiliary shells sharing `(lP, mode_P, center)` against fixed `(s_obs1, s_obs2)`.

#include "rys_df_3center.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "pair_cache.hpp"
#include "rys_direct_internal.hpp"
#include "rys_quad.hpp"
#include "wigner_so3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>

namespace libaoint::engine {

bool compute_df_3center_aux_batch_d0(
    const QuartetConfig& config,
    const md_eri::Shell* const* aux_shells,
    int n_aux,
    ShellAxisMode mode_P,
    const md_eri::Shell& s_obs1,
    ShellAxisMode mode_obs1,
    const md_eri::Shell& s_obs2,
    ShellAxisMode mode_obs2,
    bool p_on_bra,
    double* const* out_ptrs)
{
    using detail::BraRepPlan;
    using detail::DirectRysFrame;
    using detail::KetRepPlan;
    using detail::QuartetRepView;
    using detail::build_direct_rys_axis_3idx_ket_vrr;
    using detail::build_direct_rys_axis_simd_ph_y_coplanar_seeded;
    using detail::build_direct_rys_axis_simd_ph_y_seeded;
    using detail::direct_rys_scratch;
    using detail::expand_compact_rys_representatives;
    using detail::fill_rys_rsh_roots;
    using detail::finalize_cyl_via_so3_wigner;
    using detail::get_bra_rep_plan;
    using detail::get_ket_rep_plan;
    using detail::prepare_direct_frame_ph;
    using detail::prepare_direct_pairs_in_frame;
    using detail::rys_fmadd_exact;
    using detail::rys_fnmadd_exact;

    if (n_aux < 2 || n_aux > 4 || config.kernel != nullptr ||
        aux_shells == nullptr || out_ptrs == nullptr || aux_shells[0] == nullptr) {
        return false;
    }
    const int lP = aux_shells[0]->l;
    if (lP < 0 || lP > kGeneralMaxL ||
        s_obs1.l < 0 || s_obs1.l > kGeneralMaxL ||
        s_obs2.l < 0 || s_obs2.l > kGeneralMaxL) {
        return false;
    }
    const int qmax = std::max({lP, s_obs1.l, s_obs2.l});
    const int lsum = lP + s_obs1.l + s_obs2.l;
    if (qmax <= 3 && lsum <= 6) return false;

    const std::size_t max_ket_prims =
        s_obs1.primitives.size() * s_obs2.primitives.size();
    if (max_ket_prims > 4u && (n_aux < 4 || max_ket_prims >= 8u)) return false;

    const int nroots = lsum / 2 + 1;
    if (nroots <= 0 || nroots > rys::N_RYS_MAX) return false;

    const auto& p_center = aux_shells[0]->center;
    for (int m = 0; m < n_aux; ++m) {
        const md_eri::Shell* sh = aux_shells[m];
        if (sh == nullptr || sh->l != lP || sh->primitives.size() != 1u ||
            sh->center != p_center || out_ptrs[m] == nullptr) {
            return false;
        }
    }

    const int dimP = axis_output_dim(lP, mode_P);
    const int dim1 = axis_output_dim(s_obs1.l, mode_obs1);
    const int dim2 = axis_output_dim(s_obs2.l, mode_obs2);
    const std::size_t dim12 = static_cast<std::size_t>(dim1) * dim2;
    const std::size_t out_size = static_cast<std::size_t>(dimP) * dim12;

    const NormalizedRshOp rsh = NormalizedRshOp::from_config(config);
    const int total_roots = (rsh.has_full ? nroots : 0) + (rsh.has_lr ? nroots : 0);
    if (total_roots == 0) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }

    alignas(32) double alpha_P[4]{1.0, 1.0, 1.0, 1.0};
    alignas(32) double half_inv_P[4]{0.5, 0.5, 0.5, 0.5};
    alignas(32) double pref_P[4]{0.0, 0.0, 0.0, 0.0};
    bool any_aux = false;
    for (int m = 0; m < n_aux; ++m) {
        const md_eri::Shell& sh = *aux_shells[m];
        const auto& pr = sh.primitives[0];
        if (pr.exponent > 0.0 && std::abs(pr.coefficient) >= config.precision) {
            const double inv_z =
                (sh.single_prim_inv_exp > 0.0) ? sh.single_prim_inv_exp : (1.0 / pr.exponent);
            alpha_P[m] = pr.exponent;
            half_inv_P[m] = 0.5 * inv_z;
            pref_P[m] = pr.coefficient * inv_z;
            any_aux = true;
        }
    }
    if (!any_aux) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }
    for (int m = n_aux; m < 4; ++m) {
        alpha_P[m] = alpha_P[0];
        half_inv_P[m] = half_inv_P[0];
        pref_P[m] = 0.0;
    }

    const bool swap_cd = (s_obs2.l == 0 && s_obs1.l > 0);
    const md_eri::Shell& s3 = swap_cd ? s_obs2 : s_obs1;
    const md_eri::Shell& s4 = swap_cd ? s_obs1 : s_obs2;
    const ShellAxisMode mode3 = swap_cd ? mode_obs2 : mode_obs1;
    const ShellAxisMode mode4 = swap_cd ? mode_obs1 : mode_obs2;
    const int lc = s3.l, ld = s4.l;

    rys_pool_cache().begin();
    const std::span<const RysPairWork> ket_pairs = rys_pool(s3, s4, config.precision);
    if (ket_pairs.empty()) {
        for (int m = 0; m < n_aux; ++m) std::fill_n(out_ptrs[m], out_size, 0.0);
        return true;
    }
    const int n_ket = static_cast<int>(ket_pairs.size());

    DirectRysFrame frame = prepare_direct_frame_ph(
        p_center.data(), p_center.data(), s3.center.data(), s4.center.data());
    const bool reduce_cd_y = std::abs(frame.CD[1]) <= 1.0e-12;
    const bool reduce_cd_x =
        std::abs(frame.CD[0]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[2]));
    const bool reduce_cd_z =
        std::abs(frame.CD[2]) <= 1.0e-12 * std::max(1.0, std::abs(frame.CD[0]));
    frame.AB[0] = 0.0;
    frame.AB[1] = 0.0;
    frame.AB[2] = 0.0;
    if (reduce_cd_y) frame.CD[1] = 0.0;
    if (reduce_cd_x) frame.CD[0] = 0.0;
    if (reduce_cd_z) frame.CD[2] = 0.0;
    const int cd_reduce_mode = reduce_cd_y ? (reduce_cd_x ? 2 : 1) : 0;
    const bool cd_zero_x = (cd_reduce_mode == 2);

    const BraRepPlan& bplan = get_bra_rep_plan(0, lP, /*reduce_xy=*/true, /*reduce_z=*/true);
    const KetRepPlan& kplan =
        get_ket_rep_plan(lc, ld, cd_reduce_mode, reduce_cd_z, /*ab_reduce_xy=*/true);
    const QuartetRepView view(bplan, kplan, /*ph_frame=*/true, cd_zero_x);

    const double d_ry = frame.ph.rot[1][0] * (s4.center[0] - p_center[0]) +
                        frame.ph.rot[1][1] * (s4.center[1] - p_center[1]) +
                        frame.ph.rot[1][2] * (s4.center[2] - p_center[2]);
    const double y_scale = std::max(
        {1.0, std::abs(frame.ph.xyzik[0]), std::abs(frame.ph.xyzik[2]), std::abs(frame.ph.rkl)});
    const bool coplanar_y =
        reduce_cd_y &&
        (std::max(std::abs(frame.ph.xyzik[1]), std::abs(d_ry)) <= 1.0e-14 * y_scale);

    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(frame, ket_pairs.data(), n_ket, frame.CD, scr.ket);

    const int nRepAB = bplan.nRepAB;
    const int nRepCD = kplan.nRepCD;
    const std::size_t rep_sz = static_cast<std::size_t>(nRepAB) * nRepCD;
    if (scr.rep_v.size() < rep_sz) scr.rep_v.resize(rep_sz);
    for (std::size_t idx = 0; idx < rep_sz; ++idx) scr.rep_v[idx] = Simd(0.0);

    const std::size_t full_axis_size =
        static_cast<std::size_t>(ld + 1) * (lc + 1) * (lP + 1);
    const std::size_t ax_stride =
        cd_zero_x ? static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1) : full_axis_size;
    const std::size_t ay_stride =
        static_cast<std::size_t>(kplan.nmax + 1) * (bplan.mmax + 1);
    const std::size_t az_stride = full_axis_size;

    const std::size_t need_x = static_cast<std::size_t>(total_roots) * ax_stride;
    const std::size_t need_y = static_cast<std::size_t>(total_roots) * ay_stride;
    const std::size_t need_z = static_cast<std::size_t>(total_roots) * az_stride;
    if (scr.axis_x.size() < need_x) scr.axis_x.resize(need_x);
    if (scr.axis_y.size() < need_y) scr.axis_y.resize(need_y);
    if (scr.axis_z.size() < need_z) scr.axis_z.resize(need_z);

    const Simd one(1.0);
    const Simd v_bp_half_inv = load_simd(half_inv_P);

    const unsigned char* __restrict__ b_yodd = bplan.bra_y_odd.data();
    const unsigned short* __restrict__ bx_arr = bplan.bra_xsum.data();
    const unsigned short* __restrict__ by_arr = bplan.bra_ysum.data();
    const unsigned short* __restrict__ bz_arr = bplan.bra_z.data();
    const unsigned short* __restrict__ kx_arr = view.ket_x_off;
    const unsigned short* __restrict__ ky_arr = view.ket_y_off;
    const unsigned short* __restrict__ kz_arr = view.ket_z_off;

    for (int ikp = 0; ikp < n_ket; ++ikp) {
        const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
        const double pqx = -kp.center[0];
        const double pqy = -kp.center[1];
        const double pqz = -kp.center[2];
        const double d2 = pqx * pqx + pqy * pqy + pqz * pqz;

        alignas(64) double t2_lane[4][2 * rys::N_RYS_MAX];
        alignas(64) double prefW_lane[4][2 * rys::N_RYS_MAX];
        alignas(32) double ex41h_lane[4], b10t_lane[4], bp01t_lane[4];
        alignas(32) double cx_lane[4], cy_lane[4], cz_lane[4];
        alignas(32) double cpx_lane[4], cpy_lane[4], cpz_lane[4];

        for (int lane = 0; lane < 4; ++lane) {
            const double aP = alpha_P[lane];
            const double ex41 = 1.0 / (aP + kp.zeta);
            const double rho = aP * kp.zeta * ex41;
            const double base_pref =
                (lane < n_aux && pref_P[lane] != 0.0)
                    ? (kTwoPi52 * pref_P[lane] * kp.pref * std::sqrt(ex41))
                    : 0.0;
            fill_rys_rsh_roots(
                nroots, rho * d2, rho, base_pref, rsh, t2_lane[lane], prefW_lane[lane]);

            ex41h_lane[lane] = 0.5 * ex41;
            b10t_lane[lane] = aP * kp.half_inv * ex41;
            bp01t_lane[lane] = kp.zeta * half_inv_P[lane] * ex41;
            cx_lane[lane] = aP * pqx * ex41;
            cy_lane[lane] = aP * pqy * ex41;
            cz_lane[lane] = aP * pqz * ex41;
            cpx_lane[lane] = kp.zeta * pqx * ex41;
            cpy_lane[lane] = kp.zeta * pqy * ex41;
            cpz_lane[lane] = kp.zeta * pqz * ex41;
        }

        const Simd v_ex41h = load_simd(ex41h_lane);
        const Simd v_k_half_inv(kp.half_inv);
        const Simd v_b10t = load_simd(b10t_lane);
        const Simd v_bp01t = load_simd(bp01t_lane);
        const Simd v_cx = load_simd(cx_lane);
        const Simd v_cy = load_simd(cy_lane);
        const Simd v_cz = load_simd(cz_lane);
        const Simd v_mcpx = -load_simd(cpx_lane);
        const Simd v_mcpy = -load_simd(cpy_lane);
        const Simd v_mcpz = -load_simd(cpz_lane);
        const Simd v_k_m1x(kp.minus_first[0]);
        const Simd v_k_m2x(kp.minus_second[0]);
        const Simd v_k_m2y(kp.minus_second[1]);
        const Simd v_k_m1z(kp.minus_first[2]);
        const Simd v_k_m2z(kp.minus_second[2]);

        for (int r = 0; r < total_roots; ++r) {
            const Simd v_tr = make_simd4(
                t2_lane[0][r], t2_lane[1][r], t2_lane[2][r], t2_lane[3][r]);
            const Simd v_seed = make_simd4(
                prefW_lane[0][r], prefW_lane[1][r], prefW_lane[2][r], prefW_lane[3][r]);
            const Simd v_b00 = v_ex41h * v_tr;
            const Simd v_b10 = rys_fnmadd_exact(v_b10t, v_tr, v_k_half_inv);
            const Simd v_bp01 = rys_fnmadd_exact(v_bp01t, v_tr, v_bp_half_inv);

            Simd* ax_dst = scr.axis_x.data() + static_cast<std::size_t>(r) * ax_stride;
            Simd* ay_dst = scr.axis_y.data() + static_cast<std::size_t>(r) * ay_stride;
            Simd* az_dst = scr.axis_z.data() + static_cast<std::size_t>(r) * az_stride;

            if (cd_zero_x) {
                build_direct_rys_axis_3idx_ket_vrr(
                    bplan.mmax, 0, kplan.nmax, one,
                    v_cx * v_tr, v_cx * v_tr, v_mcpx * v_tr,
                    v_b10, v_b00, v_bp01, 0.0, ax_dst);
            } else {
                build_direct_rys_axis_3idx_ket_vrr(
                    bplan.mmax, lc, ld, one,
                    rys_fmadd_exact(v_cx, v_tr, v_k_m1x),
                    rys_fmadd_exact(v_cx, v_tr, v_k_m2x),
                    v_mcpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], ax_dst);
            }
            if (coplanar_y) {
                build_direct_rys_axis_simd_ph_y_coplanar_seeded(
                    bplan.mmax, kplan.nmax, v_seed, v_b10, v_b00, v_bp01, ay_dst);
            } else {
                build_direct_rys_axis_simd_ph_y_seeded(
                    0, lP, lc, ld, v_seed,
                    rys_fmadd_exact(v_cy, v_tr, v_k_m2y),
                    v_mcpy * v_tr,
                    v_b10, v_b00, v_bp01, ay_dst);
            }
            build_direct_rys_axis_3idx_ket_vrr(
                lP, lc, ld, one,
                rys_fmadd_exact(v_cz, v_tr, v_k_m1z),
                rys_fmadd_exact(v_cz, v_tr, v_k_m2z),
                v_mcpz * v_tr,
                v_b10, v_b00, v_bp01, frame.CD[2], az_dst);
        }

        constexpr int kMaxBatches = 2 * rys::N_RYS_MAX + 2;
        const Simd* ax_b[kMaxBatches];
        const Simd* ay_b[kMaxBatches];
        const Simd* az_b[kMaxBatches];
        for (int rab = 0; rab < nRepAB; ++rab) {
            int rcd_begin = 0;
            int rcd_end = nRepCD;
            if (coplanar_y) {
                if (b_yodd[rab] == 0u) rcd_end = kplan.nRepCD_even_y;
                else rcd_begin = kplan.nRepCD_even_y;
                if (rcd_begin >= rcd_end) continue;
            }
            const std::size_t bx = bx_arr[rab];
            const std::size_t by = by_arr[rab];
            const std::size_t bz = bz_arr[rab];
            for (int r = 0; r < total_roots; ++r) {
                ax_b[r] = scr.axis_x.data() + static_cast<std::size_t>(r) * ax_stride + bx;
                ay_b[r] = scr.axis_y.data() + static_cast<std::size_t>(r) * ay_stride + by;
                az_b[r] = scr.axis_z.data() + static_cast<std::size_t>(r) * az_stride + bz;
            }
            Simd* __restrict__ vrow = scr.rep_v.data() + static_cast<std::size_t>(rab) * nRepCD;
            for (int rcd = rcd_begin; rcd < rcd_end; ++rcd) {
                const auto kx = kx_arr[rcd], ky = ky_arr[rcd], kz = kz_arr[rcd];
                Simd s = ax_b[0][kx] * ay_b[0][ky] * az_b[0][kz];
                for (int r = 1; r < total_roots; ++r) {
                    s += ax_b[r][kx] * ay_b[r][ky] * az_b[r][kz];
                }
                vrow[rcd] += s;
            }
        }
    }

    if (scr.rep.size() < static_cast<std::size_t>(n_aux) * rep_sz) {
        scr.rep.resize(static_cast<std::size_t>(n_aux) * rep_sz);
    }
    for (std::size_t idx = 0; idx < rep_sz; ++idx) {
        alignas(32) double lanes[4];
        scr.rep_v[idx].store(lanes);
        for (int m = 0; m < n_aux; ++m) {
            scr.rep[static_cast<std::size_t>(m) * rep_sz + idx] = lanes[m];
        }
    }

    const std::array<ShellAxisMode, 4> modes{
        ShellAxisMode::uniform_cartesian, mode_P, mode3, mode4};
    bool contiguous_bra_out = p_on_bra;
    if (contiguous_bra_out) {
        for (int m = 1; m < n_aux; ++m) {
            if (out_ptrs[m] != out_ptrs[0] + static_cast<std::size_t>(m) * out_size) {
                contiguous_bra_out = false;
                break;
            }
        }
    }

    double* batch_target = nullptr;
    if (contiguous_bra_out) {
        batch_target = out_ptrs[0];
    } else {
        const std::size_t tot_out = static_cast<std::size_t>(n_aux) * out_size;
        if (scr.batch_out.size() < tot_out) scr.batch_out.resize(tot_out);
        batch_target = scr.batch_out.data();
    }

    if (modes_all_pure_so3(0, lP, lc, ld, modes)) {
        finalize_cyl_via_so3_wigner(
            frame.ph, bplan, kplan, /*reduce_ab_z=*/true, cd_reduce_mode, reduce_cd_z,
            modes, config.prescale, scr.rep.data(), scr, batch_target, n_aux);
    } else {
        const std::size_t n_cart =
            static_cast<std::size_t>(bplan.nAB) * static_cast<std::size_t>(kplan.nCD);
        if (scr.rotated.size() < static_cast<std::size_t>(n_aux) * n_cart) {
            scr.rotated.resize(static_cast<std::size_t>(n_aux) * n_cart);
        }
        for (int m = 0; m < n_aux; ++m) {
            expand_compact_rys_representatives(
                bplan, kplan,
                scr.rep.data() + static_cast<std::size_t>(m) * rep_sz,
                scr.rotated.data() + static_cast<std::size_t>(m) * n_cart);
        }
        apply_ph_transform_batch_to_modes(
            frame.ph.rot, {0, lP, lc, ld}, modes, n_aux, config.prescale,
            scr.rotated.data(), batch_target);
    }

    if (contiguous_bra_out) return true;

    for (int m = 0; m < n_aux; ++m) {
        const double* __restrict__ src_m =
            batch_target + static_cast<std::size_t>(m) * out_size;
        double* __restrict__ dst_m = out_ptrs[m];
        if (p_on_bra) {
            std::memcpy(dst_m, src_m, out_size * sizeof(double));
        } else {
            for (std::size_t ij = 0; ij < dim12; ++ij) {
                double* __restrict__ drow = dst_m + ij * static_cast<std::size_t>(dimP);
                for (int rp = 0; rp < dimP; ++rp) {
                    drow[rp] = src_m[static_cast<std::size_t>(rp) * dim12 + ij];
                }
            }
        }
    }
    return true;
}

}  // namespace libaoint::engine
