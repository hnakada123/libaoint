// SPDX-License-Identifier: Apache-2.0
//
// 1-pass SIMD Direct Rys 1st and 2nd nuclear-coordinate derivative evaluators.

#include "rys_direct.hpp"
#include "rys_direct_internal.hpp"

#include "axis_transform.hpp"
#include "math_tables.hpp"
#include "ph_frame.hpp"
#include "rys_quad.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace libaoint::engine {

namespace {

using detail::DirectRysFrame;
using detail::build_direct_rys_axis_simd_seeded;
using detail::cart_component;
using detail::direct_rys_scratch;
using detail::fill_rys_rsh_root_batches;
using detail::hadd4_vec4_add;
using detail::prepare_direct_frame_global;
using detail::prepare_direct_pairs_in_frame;

// Shared index tables for 1-pass SIMD Direct Rys 1st/2nd derivatives.
struct RysDerivBaseTables {
    static constexpr int kRysDim = rys::L_MAX + 1;
    static constexpr int kMax1D = kRysDim * kRysDim * kRysDim * kRysDim;
    static constexpr int kMaxPairCart = ncart(rys::L_MAX) * ncart(rys::L_MAX);

    int na = 0, nb = 0, nc = 0, nd = 0;
    int nAB = 0, nCD = 0;
    std::size_t n_cart = 0;
    std::size_t ext_axis_size = 0;
    int ext_step[4]{};
    int n1d = 0;
    int ext_of_base[kMax1D];
    unsigned char pow_of_base[4][kMax1D];
    unsigned short ab_ax[3][kMaxPairCart];
    unsigned short cd_ax[3][kMaxPairCart];
};

struct RysDerivScratch {
    RysDerivBaseTables tbl;
    std::vector<Simd> slice_buf;
    std::vector<double> cart_acc;
    std::vector<double> ord_buf;
};

RysDerivScratch& rys_deriv_scratch()
{
    static thread_local RysDerivScratch s;
    return s;
}

void build_rys_deriv_base_tables(
    const std::array<int, 4>& l_arr,
    const std::array<int, 4>& l_ext,
    RysDerivBaseTables& tbl)
{
    const int la = l_arr[0], lb = l_arr[1], lc = l_arr[2], ld = l_arr[3];
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int mmax_e = la_e + lb_e, nmax_e = lc_e + ld_e;

    tbl.na = ncart(la);
    tbl.nb = ncart(lb);
    tbl.nc = ncart(lc);
    tbl.nd = ncart(ld);
    tbl.nAB = tbl.na * tbl.nb;
    tbl.nCD = tbl.nc * tbl.nd;
    tbl.n_cart = static_cast<std::size_t>(tbl.nAB) * tbl.nCD;
    tbl.ext_axis_size =
        static_cast<std::size_t>(nmax_e + 1) * (lc_e + 1) * (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[0] = 1;
    tbl.ext_step[1] = la_e + 1;
    tbl.ext_step[2] = (mmax_e + 1) * (la_e + 1);
    tbl.ext_step[3] = (lc_e + 1) * (mmax_e + 1) * (la_e + 1);

    const int ab_stride = (lb + 1) * (la + 1);
    tbl.n1d = (ld + 1) * (lc + 1) * ab_stride;
    for (int p3 = 0; p3 <= ld; ++p3) {
        for (int p2 = 0; p2 <= lc; ++p2) {
            for (int p1 = 0; p1 <= lb; ++p1) {
                for (int p0 = 0; p0 <= la; ++p0) {
                    const int idx = ((p3 * (lc + 1) + p2) * (lb + 1) + p1) * (la + 1) + p0;
                    tbl.ext_of_base[idx] =
                        p3 * tbl.ext_step[3] + p2 * tbl.ext_step[2] +
                        p1 * tbl.ext_step[1] + p0;
                    tbl.pow_of_base[0][idx] = static_cast<unsigned char>(p0);
                    tbl.pow_of_base[1][idx] = static_cast<unsigned char>(p1);
                    tbl.pow_of_base[2][idx] = static_cast<unsigned char>(p2);
                    tbl.pow_of_base[3][idx] = static_cast<unsigned char>(p3);
                }
            }
        }
    }

    for (int ia = 0; ia < tbl.na; ++ia) {
        const auto& ca = cart_component(la, ia);
        for (int ib = 0; ib < tbl.nb; ++ib) {
            const auto& cb = cart_component(lb, ib);
            const int ab = ia * tbl.nb + ib;
            tbl.ab_ax[0][ab] = static_cast<unsigned short>(cb.lx * (la + 1) + ca.lx);
            tbl.ab_ax[1][ab] = static_cast<unsigned short>(cb.ly * (la + 1) + ca.ly);
            tbl.ab_ax[2][ab] = static_cast<unsigned short>(cb.lz * (la + 1) + ca.lz);
        }
    }
    for (int ic = 0; ic < tbl.nc; ++ic) {
        const auto& cc = cart_component(lc, ic);
        for (int id = 0; id < tbl.nd; ++id) {
            const auto& cdv = cart_component(ld, id);
            const int cd = ic * tbl.nd + id;
            tbl.cd_ax[0][cd] = static_cast<unsigned short>((cdv.lx * (lc + 1) + cc.lx) * ab_stride);
            tbl.cd_ax[1][cd] = static_cast<unsigned short>((cdv.ly * (lc + 1) + cc.ly) * ab_stride);
            tbl.cd_ax[2][cd] = static_cast<unsigned short>((cdv.lz * (lc + 1) + cc.lz) * ab_stride);
        }
    }
}

bool compute_rys_quartet_deriv1_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 1;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 1 > rys::LSUM_MAX) return false;

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int ai = 0; ai < nact; ++ai) {
            const int c = act_centers[ai];
            for (int ax = 0; ax < 3; ++ax) {
                double* p = out[static_cast<std::size_t>(3 * c + ax)];
                if (p != nullptr) std::fill(p, p + out_size, 0.0);
            }
        }
        return true;
    }

    auto& dscr = rys_deriv_scratch();
    auto& tbl = dscr.tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, scr.ket);

    scr.axis_x.resize(tbl.ext_axis_size);
    scr.axis_y.resize(tbl.ext_axis_size);
    scr.axis_z.resize(tbl.ext_axis_size);

    dscr.slice_buf.resize(static_cast<std::size_t>(3 + 3 * nact) * n1d);
    Simd* B_slice[3] = {
        dscr.slice_buf.data() + 0 * n1d,
        dscr.slice_buf.data() + 1 * n1d,
        dscr.slice_buf.data() + 2 * n1d,
    };
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] =
                dscr.slice_buf.data() + static_cast<std::size_t>(3 + 3 * ai + ax) * n1d;
        }
    }

    dscr.cart_acc.assign(static_cast<std::size_t>(3 * nact) * n_cart, 0.0);

    const int nroots = (lsum + 1) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(scr.bra.size());
    const int n_ket = static_cast<int>(scr.ket.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            const int nbatches = fill_rys_rsh_root_batches(
                nroots, T, rho, base_pref,
                has_full, config.full_scale, has_lr, config.erf_scale, omega2,
                all_t2, all_prefW);

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

                const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[tbl.ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = tbl.ext_step[c];
                        const double two_a = 2.0 * alpha[c];
                        const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = tbl.ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up - static_cast<double>(p) * ie[e - step]) : up;
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int bx_off = tbl.ab_ax[0][ab];
                    const int by_off = tbl.ab_ax[1][ab];
                    const int bz_off = tbl.ab_ax[2][ab];
                    const Simd* __restrict__ bx_p = B_slice[0] + bx_off;
                    const Simd* __restrict__ by_p = B_slice[1] + by_off;
                    const Simd* __restrict__ bz_p = B_slice[2] + bz_off;
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        const auto kx0 = tbl.cd_ax[0][cd + 0], ky0 = tbl.cd_ax[1][cd + 0], kz0 = tbl.cd_ax[2][cd + 0];
                        const auto kx1 = tbl.cd_ax[0][cd + 1], ky1 = tbl.cd_ax[1][cd + 1], kz1 = tbl.cd_ax[2][cd + 1];
                        const auto kx2 = tbl.cd_ax[0][cd + 2], ky2 = tbl.cd_ax[1][cd + 2], kz2 = tbl.cd_ax[2][cd + 2];
                        const auto kx3 = tbl.cd_ax[0][cd + 3], ky3 = tbl.cd_ax[1][cd + 3], kz3 = tbl.cd_ax[2][cd + 3];

                        const Simd yz0 = by_p[ky0] * bz_p[kz0];
                        const Simd yz1 = by_p[ky1] * bz_p[kz1];
                        const Simd yz2 = by_p[ky2] * bz_p[kz2];
                        const Simd yz3 = by_p[ky3] * bz_p[kz3];

                        const Simd xz0 = bx_p[kx0] * bz_p[kz0];
                        const Simd xz1 = bx_p[kx1] * bz_p[kz1];
                        const Simd xz2 = bx_p[kx2] * bz_p[kz2];
                        const Simd xz3 = bx_p[kx3] * bz_p[kz3];

                        const Simd xy0 = bx_p[kx0] * by_p[ky0];
                        const Simd xy1 = bx_p[kx1] * by_p[ky1];
                        const Simd xy2 = bx_p[kx2] * by_p[ky2];
                        const Simd xy3 = bx_p[kx3] * by_p[ky3];

                        for (int ai = 0; ai < nact; ++ai) {
                            const Simd* __restrict__ d1x = D1_slice[ai][0] + bx_off;
                            const Simd* __restrict__ d1y = D1_slice[ai][1] + by_off;
                            const Simd* __restrict__ d1z = D1_slice[ai][2] + bz_off;
                            double* __restrict__ dst_base =
                                dscr.cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            hadd4_vec4_add(
                                d1x[kx0] * yz0, d1x[kx1] * yz1, d1x[kx2] * yz2, d1x[kx3] * yz3,
                                dst_base);
                            hadd4_vec4_add(
                                d1y[ky0] * xz0, d1y[ky1] * xz1, d1y[ky2] * xz2, d1y[ky3] * xz3,
                                dst_base + n_cart);
                            hadd4_vec4_add(
                                d1z[kz0] * xy0, d1z[kz1] * xy1, d1z[kz2] * xy2, d1z[kz3] * xy3,
                                dst_base + 2 * n_cart);
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const auto kx = tbl.cd_ax[0][cd], ky = tbl.cd_ax[1][cd], kz = tbl.cd_ax[2][cd];
                        const Simd yz = by_p[ky] * bz_p[kz];
                        const Simd xz = bx_p[kx] * bz_p[kz];
                        const Simd xy = bx_p[kx] * by_p[ky];
                        for (int ai = 0; ai < nact; ++ai) {
                            double* __restrict__ dst_base =
                                dscr.cart_acc.data() + static_cast<std::size_t>(3 * ai) * n_cart + row_off + cd;
                            dst_base[0] += hsum(D1_slice[ai][0][bx_off + kx] * yz);
                            dst_base[n_cart] += hsum(D1_slice[ai][1][by_off + ky] * xz);
                            dst_base[2 * n_cart] += hsum(D1_slice[ai][2][bz_off + kz] * xy);
                        }
                    }
                }
            }
        }
    }

    for (int ai = 0; ai < nact; ++ai) {
        const int c = act_centers[ai];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * c + ax)];
            if (dst == nullptr) continue;
            apply_global_xl_transform_to_modes(
                l_arr, config.axis_modes, config.prescale,
                dscr.cart_acc.data() + static_cast<std::size_t>(3 * ai + ax) * n_cart, dst);
        }
    }
    return true;
}

bool compute_rys_quartet_deriv2_direct_ordered(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::span<const RysPairWork> bra_pairs,
    std::span<const RysPairWork> ket_pairs,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    const int la = shells[0]->l, lb = shells[1]->l, lc = shells[2]->l, ld = shells[3]->l;
    const std::array<int, 4> l_arr{la, lb, lc, ld};
    std::array<int, 4> l_ext = l_arr;
    int act_centers[4]{};
    int ai_of_center[4] = {-1, -1, -1, -1};
    int nact = 0;
    for (int c = 0; c < 4; ++c) {
        if ((eval_mask & (1u << c)) != 0) {
            ai_of_center[c] = nact;
            act_centers[nact++] = c;
            l_ext[static_cast<std::size_t>(c)] += 2;
        }
    }
    const int max_ext = std::max(std::max(l_ext[0], l_ext[1]), std::max(l_ext[2], l_ext[3]));
    const int lsum = la + lb + lc + ld;
    if (max_ext > rys::L_MAX || lsum + 2 > rys::LSUM_MAX) return false;

    struct BlockSpec {
        int ai;
        int ax_i;
        int aj;
        int ax_j;
        int pair_slot;
        double* out_ptr;
    };
    int pair_slot_table[4][4]{};
    int npair = 0;
    for (int a = 0; a < nact; ++a) {
        for (int b = a + 1; b < nact; ++b) {
            pair_slot_table[a][b] = npair++;
        }
    }
    BlockSpec blocks[78]{};
    int nblocks = 0;
    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            const int ai = ai_of_center[X];
            const int aj = ai_of_center[Y];
            const int ps = same ? -1 : pair_slot_table[ai][aj];
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* p = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (p == nullptr) continue;
                    blocks[nblocks++] = {ai, i, aj, j, ps, p};
                }
            }
        }
    }

    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const std::size_t out_size = dims_size(out_dims);
    const bool has_full = (config.full_scale != 0.0);
    const bool has_lr = (config.erf_scale != 0.0 && config.omega > 0.0);
    if (bra_pairs.empty() || ket_pairs.empty() || (!has_full && !has_lr)) {
        for (int b = 0; b < nblocks; ++b) {
            std::fill(blocks[b].out_ptr, blocks[b].out_ptr + out_size, 0.0);
        }
        return true;
    }

    auto& dscr = rys_deriv_scratch();
    auto& tbl = dscr.tbl;
    build_rys_deriv_base_tables(l_arr, l_ext, tbl);
    const int la_e = l_ext[0], lb_e = l_ext[1], lc_e = l_ext[2], ld_e = l_ext[3];
    const int nAB = tbl.nAB, nCD = tbl.nCD, n1d = tbl.n1d;
    const std::size_t n_cart = tbl.n_cart;

    const DirectRysFrame frame = prepare_direct_frame_global(
        shells[0]->center.data(), shells[1]->center.data(),
        shells[2]->center.data(), shells[3]->center.data());
    auto& scr = direct_rys_scratch();
    prepare_direct_pairs_in_frame(
        frame, bra_pairs.data(), static_cast<int>(bra_pairs.size()), frame.bra_second, scr.bra);
    prepare_direct_pairs_in_frame(
        frame, ket_pairs.data(), static_cast<int>(ket_pairs.size()), frame.ket_second, scr.ket);

    scr.axis_x.resize(tbl.ext_axis_size);
    scr.axis_y.resize(tbl.ext_axis_size);
    scr.axis_z.resize(tbl.ext_axis_size);

    const int n_slices = 3 + 3 * nact + 3 * nact + 3 * npair;
    dscr.slice_buf.resize(static_cast<std::size_t>(n_slices) * n1d);
    int sl_cur = 0;
    Simd* B_slice[3]{};
    for (int ax = 0; ax < 3; ++ax) {
        B_slice[ax] = dscr.slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
    }
    Simd* D1_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D1_slice[ai][ax] = dscr.slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_same_slice[4][3]{};
    for (int ai = 0; ai < nact; ++ai) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_same_slice[ai][ax] = dscr.slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }
    Simd* D2_pair_slice[6][3]{};
    for (int ps = 0; ps < npair; ++ps) {
        for (int ax = 0; ax < 3; ++ax) {
            D2_pair_slice[ps][ax] = dscr.slice_buf.data() + static_cast<std::size_t>(sl_cur++) * n1d;
        }
    }

    dscr.cart_acc.assign(static_cast<std::size_t>(nblocks) * n_cart, 0.0);

    const int nroots = (lsum + 2) / 2 + 1;
    const double omega2 = config.omega * config.omega;
    const Simd one(1.0);
    const int n_bra = static_cast<int>(scr.bra.size());
    const int n_ket = static_cast<int>(scr.ket.size());

    for (int ibp = 0; ibp < n_bra; ++ibp) {
        const auto& bp = scr.bra[static_cast<std::size_t>(ibp)];
        const Simd v_bp_half_inv(bp.half_inv);
        const Simd v_bp_m2x(bp.minus_second[0]);
        const Simd v_bp_m2y(bp.minus_second[1]);
        const Simd v_bp_m2z(bp.minus_second[2]);

        for (int ikp = 0; ikp < n_ket; ++ikp) {
            const auto& kp = scr.ket[static_cast<std::size_t>(ikp)];
            const double alpha[4] = {bp.ex1, bp.ex2, kp.ex1, kp.ex2};
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            alignas(64) double all_t2[2 * rys::N_RYS_MAX + 4];
            alignas(64) double all_prefW[2 * rys::N_RYS_MAX + 4];
            const int nbatches = fill_rys_rsh_root_batches(
                nroots, T, rho, base_pref,
                has_full, config.full_scale, has_lr, config.erf_scale, omega2,
                all_t2, all_prefW);

            const Simd v_ex41h(0.5 * ex41);
            const Simd v_k_half_inv(kp.half_inv);
            const Simd v_b10t(bp.zeta * kp.half_inv * ex41);
            const Simd v_bp01t(kp.zeta * bp.half_inv * ex41);
            const Simd v_k_m2x(kp.minus_second[0]);
            const Simd v_k_m2y(kp.minus_second[1]);
            const Simd v_k_m2z(kp.minus_second[2]);
            const Simd v_cx(bp.zeta * pqx * ex41);
            const Simd v_cy(bp.zeta * pqy * ex41);
            const Simd v_cz(bp.zeta * pqz * ex41);
            const Simd v_cpx(kp.zeta * pqx * ex41);
            const Simd v_cpy(kp.zeta * pqy * ex41);
            const Simd v_cpz(kp.zeta * pqz * ex41);

            for (int b = 0; b < nbatches; ++b) {
                const Simd v_tr = load_simd(all_t2 + 4 * b);
                const Simd v_seed = load_simd(all_prefW + 4 * b);
                const Simd v_b00 = v_ex41h * v_tr;
                const Simd v_b10 = v_k_half_inv - v_b10t * v_tr;
                const Simd v_bp01 = v_bp_half_inv - v_bp01t * v_tr;

                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2x + v_cx * v_tr, v_bp_m2x - v_cpx * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[0], frame.AB[0], scr.axis_x.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, one,
                    v_k_m2y + v_cy * v_tr, v_bp_m2y - v_cpy * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[1], frame.AB[1], scr.axis_y.data());
                build_direct_rys_axis_simd_seeded(
                    la_e, lb_e, lc_e, ld_e, v_seed,
                    v_k_m2z + v_cz * v_tr, v_bp_m2z - v_cpz * v_tr,
                    v_b10, v_b00, v_bp01, frame.CD[2], frame.AB[2], scr.axis_z.data());

                const Simd* ext_ptrs[3] = {scr.axis_x.data(), scr.axis_y.data(), scr.axis_z.data()};
                for (int ax = 0; ax < 3; ++ax) {
                    const Simd* __restrict__ ie = ext_ptrs[ax];
                    Simd* __restrict__ bs = B_slice[ax];
                    for (int idx = 0; idx < n1d; ++idx) {
                        bs[idx] = ie[tbl.ext_of_base[idx]];
                    }
                    for (int ai = 0; ai < nact; ++ai) {
                        const int c = act_centers[ai];
                        const int step = tbl.ext_step[c];
                        const double a_c = alpha[c];
                        const double two_a = 2.0 * a_c;
                        const double four_a2 = 4.0 * a_c * a_c;
                        const unsigned char* __restrict__ pw = tbl.pow_of_base[c];
                        Simd* __restrict__ d1 = D1_slice[ai][ax];
                        Simd* __restrict__ d2 = D2_same_slice[ai][ax];
                        for (int idx = 0; idx < n1d; ++idx) {
                            const int e = tbl.ext_of_base[idx];
                            const int p = pw[idx];
                            const Simd up1 = two_a * ie[e + step];
                            d1[idx] = (p > 0) ? (up1 - static_cast<double>(p) * ie[e - step]) : up1;
                            Simd v2 = four_a2 * ie[e + 2 * step] -
                                      (two_a * static_cast<double>(2 * p + 1)) * ie[e];
                            if (p >= 2) {
                                v2 += static_cast<double>(p * (p - 1)) * ie[e - 2 * step];
                            }
                            d2[idx] = v2;
                        }
                    }
                    int ps = 0;
                    for (int ai = 0; ai < nact; ++ai) {
                        for (int aj = ai + 1; aj < nact; ++aj, ++ps) {
                            const int cX = act_centers[ai];
                            const int cY = act_centers[aj];
                            const int sX = tbl.ext_step[cX];
                            const int sY = tbl.ext_step[cY];
                            const double two_aX = 2.0 * alpha[cX];
                            const double two_aY = 2.0 * alpha[cY];
                            const double four_aXY = two_aX * two_aY;
                            const unsigned char* __restrict__ pwX = tbl.pow_of_base[cX];
                            const unsigned char* __restrict__ pwY = tbl.pow_of_base[cY];
                            Simd* __restrict__ d2p = D2_pair_slice[ps][ax];
                            for (int idx = 0; idx < n1d; ++idx) {
                                const int e = tbl.ext_of_base[idx];
                                const int pX = pwX[idx];
                                const int pY = pwY[idx];
                                Simd v = four_aXY * ie[e + sX + sY];
                                if (pY > 0) v -= (two_aX * static_cast<double>(pY)) * ie[e + sX - sY];
                                if (pX > 0) v -= (two_aY * static_cast<double>(pX)) * ie[e - sX + sY];
                                if (pX > 0 && pY > 0) {
                                    v += static_cast<double>(pX * pY) * ie[e - sX - sY];
                                }
                                d2p[idx] = v;
                            }
                        }
                    }
                }

                for (int ab = 0; ab < nAB; ++ab) {
                    const int b_off[3] = {tbl.ab_ax[0][ab], tbl.ab_ax[1][ab], tbl.ab_ax[2][ab]};
                    const Simd* __restrict__ bx_p = B_slice[0] + b_off[0];
                    const Simd* __restrict__ by_p = B_slice[1] + b_off[1];
                    const Simd* __restrict__ bz_p = B_slice[2] + b_off[2];
                    const std::size_t row_off = static_cast<std::size_t>(ab) * nCD;

                    int cd = 0;
                    for (; cd + 4 <= nCD; cd += 4) {
                        unsigned short k_off[3][4];
                        for (int ax = 0; ax < 3; ++ax) {
                            for (int u = 0; u < 4; ++u) k_off[ax][u] = tbl.cd_ax[ax][cd + u];
                        }
                        const Simd bv[3][4] = {
                            {bx_p[k_off[0][0]], bx_p[k_off[0][1]], bx_p[k_off[0][2]], bx_p[k_off[0][3]]},
                            {by_p[k_off[1][0]], by_p[k_off[1][1]], by_p[k_off[1][2]], by_p[k_off[1][3]]},
                            {bz_p[k_off[2][0]], bz_p[k_off[2][1]], bz_p[k_off[2][2]], bz_p[k_off[2][3]]},
                        };
                        const Simd pair_b[3][4] = {
                            {bv[1][0] * bv[2][0], bv[1][1] * bv[2][1], bv[1][2] * bv[2][2], bv[1][3] * bv[2][3]},
                            {bv[0][0] * bv[2][0], bv[0][1] * bv[2][1], bv[0][2] * bv[2][2], bv[0][3] * bv[2][3]},
                            {bv[0][0] * bv[1][0], bv[0][1] * bv[1][1], bv[0][2] * bv[1][2], bv[0][3] * bv[1][3]},
                        };

                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                hadd4_vec4_add(
                                    d2[k_off[mu][0]] * pair_b[mu][0],
                                    d2[k_off[mu][1]] * pair_b[mu][1],
                                    d2[k_off[mu][2]] * pair_b[mu][2],
                                    d2[k_off[mu][3]] * pair_b[mu][3], dst);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                const Simd* __restrict__ d1i = D1_slice[sp.ai][ax_i] + b_off[ax_i];
                                const Simd* __restrict__ d1j = D1_slice[sp.aj][ax_j] + b_off[ax_j];
                                hadd4_vec4_add(
                                    (d1i[k_off[ax_i][0]] * d1j[k_off[ax_j][0]]) * bv[ax_o][0],
                                    (d1i[k_off[ax_i][1]] * d1j[k_off[ax_j][1]]) * bv[ax_o][1],
                                    (d1i[k_off[ax_i][2]] * d1j[k_off[ax_j][2]]) * bv[ax_o][2],
                                    (d1i[k_off[ax_i][3]] * d1j[k_off[ax_j][3]]) * bv[ax_o][3], dst);
                            }
                        }
                    }
                    for (; cd < nCD; ++cd) {
                        const unsigned short k_off[3] = {tbl.cd_ax[0][cd], tbl.cd_ax[1][cd], tbl.cd_ax[2][cd]};
                        const Simd bv[3] = {bx_p[k_off[0]], by_p[k_off[1]], bz_p[k_off[2]]};
                        const Simd pair_b[3] = {bv[1] * bv[2], bv[0] * bv[2], bv[0] * bv[1]};
                        for (int blk = 0; blk < nblocks; ++blk) {
                            const auto& sp = blocks[blk];
                            double* __restrict__ dst =
                                dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart + row_off + cd;
                            if (sp.ax_i == sp.ax_j) {
                                const int mu = sp.ax_i;
                                const Simd* __restrict__ d2 =
                                    ((sp.ai == sp.aj) ? D2_same_slice[sp.ai][mu]
                                                      : D2_pair_slice[sp.pair_slot][mu]) + b_off[mu];
                                *dst += hsum(d2[k_off[mu]] * pair_b[mu]);
                            } else {
                                const int ax_i = sp.ax_i, ax_j = sp.ax_j;
                                const int ax_o = 3 - ax_i - ax_j;
                                *dst += hsum(
                                    (D1_slice[sp.ai][ax_i][b_off[ax_i] + k_off[ax_i]] *
                                     D1_slice[sp.aj][ax_j][b_off[ax_j] + k_off[ax_j]]) * bv[ax_o]);
                            }
                        }
                    }
                }
            }
        }
    }

    for (int blk = 0; blk < nblocks; ++blk) {
        apply_global_xl_transform_to_modes(
            l_arr, config.axis_modes, config.prescale,
            dscr.cart_acc.data() + static_cast<std::size_t>(blk) * n_cart,
            blocks[blk].out_ptr);
    }
    return true;
}

// For equal extended and base angular momenta on distinct centres, place the
// tighter shell (larger maximum exponent) at the VRR origin (slot 1 / slot 3)
// so |P - origin| is smaller and HRR avoids cancellation against |A - B|.
bool should_swap_deriv_pair(
    const md_eri::Shell& s0, int l_ext0,
    const md_eri::Shell& s1, int l_ext1) noexcept
{
    if (l_ext0 != l_ext1) return l_ext0 > l_ext1;
    if (s0.l != s1.l) return s0.l > s1.l;
    if (s0.center == s1.center) return false;
    auto max_exp = [](const md_eri::Shell& s) noexcept {
        double mx = 0.0;
        for (const auto& p : s.primitives) {
            if (p.exponent > mx) mx = p.exponent;
        }
        return mx;
    };
    return max_exp(s0) > max_exp(s1);
}

}  // namespace

bool compute_rys_quartet_deriv1_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 12>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 1 : 0);
    }
    const bool swap_ab = should_swap_deriv_pair(*shells[0], l_ext[0], *shells[1], l_ext[1]);
    const bool swap_cd = should_swap_deriv_pair(*shells[2], l_ext[2], *shells[3], l_ext[3]);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv1_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    auto& ord_buf = rys_deriv_scratch().ord_buf;
    ord_buf.resize(12 * out_size);
    std::array<double*, 12> ord_out{};
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            if (out[static_cast<std::size_t>(3 * p + ax)] != nullptr) {
                ord_out[static_cast<std::size_t>(3 * k + ax)] =
                    ord_buf.data() + static_cast<std::size_t>(3 * k + ax) * out_size;
            }
        }
    }
    if (!compute_rys_quartet_deriv1_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int k = 0; k < 4; ++k) {
        if ((ord_mask & (1u << k)) == 0) continue;
        const int p = pos[static_cast<std::size_t>(k)];
        for (int ax = 0; ax < 3; ++ax) {
            double* dst = out[static_cast<std::size_t>(3 * p + ax)];
            const double* src = ord_out[static_cast<std::size_t>(3 * k + ax)];
            if (dst != nullptr && src != nullptr) {
                reorder_from_pos_dims(pos, out_dims, ord_dims, src, dst);
            }
        }
    }
    return true;
}

bool compute_rys_quartet_deriv2_direct(
    const QuartetConfig& config,
    const std::array<const md_eri::Shell*, 4>& shells,
    unsigned eval_mask,
    std::size_t k4_limit,
    const std::array<double*, 144>& out)
{
    if (eval_mask == 0) return true;
    int l_ext[4];
    for (int c = 0; c < 4; ++c) {
        l_ext[c] = shells[static_cast<std::size_t>(c)]->l +
                   (((eval_mask & (1u << c)) != 0) ? 2 : 0);
    }
    const bool swap_ab = should_swap_deriv_pair(*shells[0], l_ext[0], *shells[1], l_ext[1]);
    const bool swap_cd = should_swap_deriv_pair(*shells[2], l_ext[2], *shells[3], l_ext[3]);
    const std::array<int, 4> pos{
        swap_ab ? 1 : 0, swap_ab ? 0 : 1, swap_cd ? 3 : 2, swap_cd ? 2 : 3};

    const std::array<const md_eri::Shell*, 4> ord_shells{
        shells[static_cast<std::size_t>(pos[0])],
        shells[static_cast<std::size_t>(pos[1])],
        shells[static_cast<std::size_t>(pos[2])],
        shells[static_cast<std::size_t>(pos[3])],
    };
    rys_pool_cache().begin();
    const auto bra_pairs = rys_pool(*ord_shells[0], *ord_shells[1], config.precision);
    const auto ket_pairs = rys_pool(*ord_shells[2], *ord_shells[3], config.precision);
    if (bra_pairs.size() * ket_pairs.size() > k4_limit) return false;

    if (!swap_ab && !swap_cd) {
        return compute_rys_quartet_deriv2_direct_ordered(
            config, shells, eval_mask, bra_pairs, ket_pairs, out);
    }

    int slot_of_in[4]{};
    QuartetConfig ord_cfg = config;
    unsigned ord_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const int p = pos[static_cast<std::size_t>(k)];
        slot_of_in[p] = k;
        ord_cfg.axis_modes[static_cast<std::size_t>(k)] =
            config.axis_modes[static_cast<std::size_t>(p)];
        if ((eval_mask & (1u << p)) != 0) ord_mask |= (1u << k);
    }
    const auto out_dims = quartet_output_dims(shells, config.axis_modes);
    const auto ord_dims = quartet_output_dims(ord_shells, ord_cfg.axis_modes);
    const std::size_t out_size = dims_size(out_dims);

    struct MapPair {
        const double* src;
        double* dst;
    };
    MapPair maps[78]{};
    int nmaps = 0;
    auto& ord_buf = rys_deriv_scratch().ord_buf;
    ord_buf.resize(78 * out_size);
    std::array<double*, 144> ord_out{};

    for (int X = 0; X < 4; ++X) {
        if ((eval_mask & (1u << X)) == 0) continue;
        for (int Y = X; Y < 4; ++Y) {
            if ((eval_mask & (1u << Y)) == 0) continue;
            const bool same = (X == Y);
            for (int i = 0; i < 3; ++i) {
                for (int j = same ? i : 0; j < 3; ++j) {
                    double* dst = out[static_cast<std::size_t>((3 * X + i) * 12 + (3 * Y + j))];
                    if (dst == nullptr) continue;
                    int po = 3 * slot_of_in[X] + i;
                    int qo = 3 * slot_of_in[Y] + j;
                    if (po > qo) std::swap(po, qo);
                    double* buf = ord_buf.data() + static_cast<std::size_t>(nmaps) * out_size;
                    ord_out[static_cast<std::size_t>(po * 12 + qo)] = buf;
                    maps[nmaps++] = {buf, dst};
                }
            }
        }
    }
    if (!compute_rys_quartet_deriv2_direct_ordered(
            ord_cfg, ord_shells, ord_mask, bra_pairs, ket_pairs, ord_out)) {
        return false;
    }
    for (int m = 0; m < nmaps; ++m) {
        reorder_from_pos_dims(pos, out_dims, ord_dims, maps[m].src, maps[m].dst);
    }
    return true;
}

}  // namespace libaoint::engine
