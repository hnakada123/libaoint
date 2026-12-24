// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for CPHF / CPKS 4-centre 2-electron
// skeleton Coulomb and Exchange 1st nuclear derivative matrices
// (`gpu::contract_fock_deriv1*`) and directional 1st nuclear derivatives
// (`gpu::contract_fock_deriv1_vjp*`, `BraKet::xx_xx`, `deriv_order == 1`, `l <= 5`).

#pragma once

#include "eri4c/deriv1_kernels.cuh"
#include "core/deriv_hermite_common.cuh"
#include "eri4c/fock_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kCphfFockTier2Threads = 128;
inline constexpr int kCphfFockSharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 B = 32,760 B
inline constexpr int kCphfHermiteBufCap = 2025;
inline constexpr int kCphfHermiteScratchCap = 1140;  // >= max(nherm(17)=1140, 3*351=1053)

// ---------------------------------------------------------------------------
// 1. Shared Tier-1 serial Cartesian d1 quartet evaluator + 8-fold Fock scatter
// (`cart_scratch` >= `9 * ncart_4`, `xform_scratch` >= `2 * ncart_4`,
//  `vrr_buf` >= `3 * vrr_vol`, 0 B shared memory).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_fock_deriv1_ao_block_serial_device(
    const GpuShellData& si,
    const GpuShellData& sj,
    const GpuShellData& sk,
    const GpuShellData& sl,
    double scale,
    std::size_t nbf,
    const double* __restrict__ ao_tensor,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J_plane,
    double* __restrict__ K_plane) noexcept
{
    const auto off_i = static_cast<std::size_t>(si.bf_offset);
    const auto off_j = static_cast<std::size_t>(sj.bf_offset);
    const auto off_k = static_cast<std::size_t>(sk.bf_offset);
    const auto off_l = static_cast<std::size_t>(sl.bf_offset);

    int m = 0;
    for (int a = 0; a < si.dim_out; ++a) {
        const std::size_t mu = off_i + static_cast<std::size_t>(a);
        for (int b = 0; b < sj.dim_out; ++b) {
            const std::size_t nu = off_j + static_cast<std::size_t>(b);
            double j_ij_acc = 0.0;
            for (int c = 0; c < sk.dim_out; ++c) {
                const std::size_t kap = off_k + static_cast<std::size_t>(c);
                for (int d = 0; d < sl.dim_out; ++d, ++m) {
                    const std::size_t lam = off_l + static_cast<std::size_t>(d);
                    scatter_fock_element_atomic_device(
                        nbf, mu, nu, kap, lam,
                        scale * ao_tensor[m], D, d_is_sym,
                        J_plane, K_plane,
                        (J_plane != nullptr) ? &j_ij_acc : nullptr);
                }
            }
            if (J_plane != nullptr && j_ij_acc != 0.0) {
                gpu_atomic_add_f64(J_plane + mu * nbf + nu, j_ij_acc);
            }
        }
    }
}

// Evaluates the `3 * (plan.group_count - 1)` non-skipped Cartesian 1st
// nuclear derivative blocks into `cart_scratch[(3 * slot + ax) * ncart_4]`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_quartet_deriv1_cart_serial_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& si,
    const GpuShellData& sj,
    const GpuShellData& sk,
    const GpuShellData& sl,
    const GpuQuartetDeriv1Plan& plan,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* __restrict__ cart_scratch,
    double* __restrict__ vrr_buf) noexcept
{
    const int n_kept = plan.group_count - 1;
    const int la_ext = si.l + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = sj.l + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = sk.l + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = sl.l + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int vrr_vol = (ld_ext + 1) * s_l;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double* Ix = vrr_buf;
    double* Iy = vrr_buf + vrr_vol;
    double* Iz = vrr_buf + 2 * vrr_vol;

    const int na = gpu_ncart(si.l);
    const int nb = gpu_ncart(sj.l);
    const int nc = gpu_ncart(sk.l);
    const int nd = gpu_ncart(sl.l);
    const int ncart_4 = na * nb * nc * nd;
    const int nroots = (si.l + sj.l + sk.l + sl.l + 1) / 2 + 1;

    for (int idx = 0; idx < 3 * n_kept * ncart_4; ++idx) {
        cart_scratch[idx] = 0.0;
    }

    double t2_arr[2 * 11];
    double prefW_arr[2 * 11];

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[4] = {
                bp.two_alpha_a, bp.two_alpha_b,
                kp.two_alpha_a, kp.two_alpha_b,
            };

            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            const int total_roots = fill_rys_rsh_roots_device(
                nroots, T, rho, base_pref, rsh, tables, t2_arr, prefW_arr);

            const double ex41h = 0.5 * ex41;
            const double b10t = bp.zeta * kp.half_inv * ex41;
            const double bp01t = kp.zeta * bp.half_inv * ex41;
            const double cx[3] = {
                bp.zeta * pqx * ex41,
                bp.zeta * pqy * ex41,
                bp.zeta * pqz * ex41,
            };
            const double cpx[3] = {
                kp.zeta * pqx * ex41,
                kp.zeta * pqy * ex41,
                kp.zeta * pqz * ex41,
            };

            for (int r = 0; r < total_roots; ++r) {
                const double tr = t2_arr[r];
                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    la_ext, lb_ext, lc_ext, ld_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(si.l, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(sj.l, ib_c);
                        const int ab_x = cb.lx * s_j + ca.lx;
                        const int ab_y = cb.ly * s_j + ca.ly;
                        const int ab_z = cb.lz * s_j + ca.lz;
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(sk.l, ic);
                            const int abc_x = cc.lx * s_k + ab_x;
                            const int abc_y = cc.ly * s_k + ab_y;
                            const int abc_z = cc.lz * s_k + ab_z;
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const GpuCcaComp cd = gpu_cca_component(sl.l, id);
                                const int ex = cd.lx * s_l + abc_x;
                                const int ey = cd.ly * s_l + abc_y;
                                const int ez = cd.lz * s_l + abc_z;
                                const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                                const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                                const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                                const double ix0 = Ix[ex];
                                const double iy0 = Iy[ey];
                                const double iz0 = Iz[ez];

                                for (int m = 0; m < plan.n_act_pos; ++m) {
                                    const int pos = plan.act_pos[m];
                                    const int slot = plan.act_slot[m];
                                    const int st = step_pos[pos];
                                    const double ta = two_a[pos];

                                    double dx = ta * Ix[ex + st];
                                    if (pw_x[pos] > 0) {
                                        dx -= static_cast<double>(pw_x[pos]) * Ix[ex - st];
                                    }
                                    double dy = ta * Iy[ey + st];
                                    if (pw_y[pos] > 0) {
                                        dy -= static_cast<double>(pw_y[pos]) * Iy[ey - st];
                                    }
                                    double dz = ta * Iz[ez + st];
                                    if (pw_z[pos] > 0) {
                                        dz -= static_cast<double>(pw_z[pos]) * Iz[ez - st];
                                    }

                                    double* b_x = cart_scratch + (3 * slot + 0) * ncart_4;
                                    double* b_y = cart_scratch + (3 * slot + 1) * ncart_4;
                                    double* b_z = cart_scratch + (3 * slot + 2) * ncart_4;
                                    b_x[out_idx] = std::fma(dx * iy0, iz0, b_x[out_idx]);
                                    b_y[out_idx] = std::fma(ix0 * dy, iz0, b_y[out_idx]);
                                    b_z[out_idx] = std::fma(ix0 * iy0, dz, b_z[out_idx]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_and_scatter_fock_deriv1_quartet_batch_serial_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ cart_scratch,   // [>= 9 * ncart_4]
    double* __restrict__ xform_scratch,  // [>= 2 * ncart_4]
    double* __restrict__ vrr_buf,        // [>= 3 * vrr_vol]
    double* __restrict__ J_sub_out,      // [ndens * sub_nc * nbf * nbf] or nullptr
    double* __restrict__ K_sub_out) noexcept
{
    if (ndens == 0 || sub_c0 >= sub_c1 || (J_sub_out == nullptr && K_sub_out == nullptr)) return;

    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;

    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
        atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
        return;
    }

    const int l_arr[4] = {si.l, sj.l, sk.l, sl.l};
    const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0) return;

    const int n_kept = plan.group_count - 1;
    int atom_of_slot[3]{-1, -1, -1};
    for (int g = 0; g < plan.group_count; ++g) {
        const int slot = plan.compact_slot_of_group[g];
        if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
    }
    const int skip_atom =
        (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
            ? plan.atom_of_group[plan.skipped_group]
            : -1;

    bool need_skip[3]{false, false, false};
    bool scatter_kept[3][3]{};
    bool need_ao_kept[3][3]{};
    bool any_axis_needed = false;

    for (int ax = 0; ax < 3; ++ax) {
        if (skip_atom >= 0) {
            const auto xs = static_cast<std::size_t>(3 * skip_atom + ax);
            need_skip[ax] = (xs >= sub_c0 && xs < sub_c1);
        }
        for (int s = 0; s < n_kept; ++s) {
            if (atom_of_slot[s] >= 0) {
                const auto xk = static_cast<std::size_t>(3 * atom_of_slot[s] + ax);
                scatter_kept[s][ax] = (xk >= sub_c0 && xk < sub_c1);
            }
            need_ao_kept[s][ax] = scatter_kept[s][ax] || need_skip[ax];
            if (need_ao_kept[s][ax]) any_axis_needed = true;
        }
    }
    if (!any_axis_needed) return;

    eval_quartet_deriv1_cart_serial_device(
        bp_entry, kp_entry, si, sj, sk, sl, plan,
        prim_pairs, rsh, tables, cart_scratch, vrr_buf);

    const int ncart_4 = gpu_ncart(si.l) * gpu_ncart(sj.l) * gpu_ncart(sk.l) * gpu_ncart(sl.l);
    const double deg =
        ((i == j) ? 0.5 : 1.0) *
        ((k == l) ? 0.5 : 1.0) *
        ((i == k && j == l) ? 0.5 : 1.0);
    const double scale = deg * prescale;
    const int total_out = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;
    const std::size_t mat_elems = nbf * nbf;
    const std::size_t sub_nc = sub_c1 - sub_c0;

    double* xform_tmp = xform_scratch;
    double* ao_skip = xform_scratch + ncart_4;

    for (int ax = 0; ax < 3; ++ax) {
        if (need_skip[ax]) {
            for (int m = 0; m < total_out; ++m) ao_skip[m] = 0.0;
        }
        for (int s = 0; s < n_kept; ++s) {
            if (!need_ao_kept[s][ax]) continue;
            double* cart_blk = cart_scratch + (3 * s + ax) * ncart_4;
            const double* ao_s = transform_quartet_4axis_small_device(
                si.l, sj.l, sk.l, sl.l,
                static_cast<GpuAxisMode>(si.axis_mode),
                static_cast<GpuAxisMode>(sj.axis_mode),
                static_cast<GpuAxisMode>(sk.axis_mode),
                static_cast<GpuAxisMode>(sl.axis_mode),
                *tables.fused_xform, cart_blk, xform_tmp);

            if (scatter_kept[s][ax]) {
                const std::size_t rel_x =
                    static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0;
                for (std::size_t dm = 0; dm < ndens; ++dm) {
                    const double* D_dm = D_batch + dm * mat_elems;
                    const bool sym_dm =
                        (d_sym_flags != nullptr) ? (d_sym_flags[dm] != 0u) : single_d_is_sym;
                    const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                    scatter_fock_deriv1_ao_block_serial_device(
                        si, sj, sk, sl, scale, nbf, ao_s, D_dm, sym_dm,
                        (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                        (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
                }
            }
            if (need_skip[ax]) {
                for (int m = 0; m < total_out; ++m) {
                    ao_skip[m] -= ao_s[m];
                }
            }
        }
        if (need_skip[ax]) {
            const std::size_t rel_x =
                static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0;
            for (std::size_t dm = 0; dm < ndens; ++dm) {
                const double* D_dm = D_batch + dm * mat_elems;
                const bool sym_dm =
                    (d_sym_flags != nullptr) ? (d_sym_flags[dm] != 0u) : single_d_is_sym;
                const std::size_t p_off = (dm * sub_nc + rel_x) * mat_elems;
                scatter_fock_deriv1_ao_block_serial_device(
                    si, sj, sk, sl, scale, nbf, ao_skip, D_dm, sym_dm,
                    (J_sub_out != nullptr) ? (J_sub_out + p_off) : nullptr,
                    (K_sub_out != nullptr) ? (K_sub_out + p_off) : nullptr);
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void eval_and_scatter_fock_deriv1_vjp_quartet_batch_serial_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ cart_scratch,   // [>= 9 * ncart_4]
    double* __restrict__ xform_scratch,  // [>= 2 * ncart_4]
    double* __restrict__ vrr_buf,        // [>= 3 * vrr_vol]
    double* __restrict__ J_vjp_out,      // [ndens * nbf * nbf] or nullptr
    double* __restrict__ K_vjp_out) noexcept
{
    if (ndens == 0 || ncoords == 0 || (J_vjp_out == nullptr && K_vjp_out == nullptr)) return;

    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;

    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
        atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
        return;
    }

    const int l_arr[4] = {si.l, sj.l, sk.l, sl.l};
    const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0) return;

    const int n_kept = plan.group_count - 1;
    int atom_of_slot[3]{-1, -1, -1};
    for (int g = 0; g < plan.group_count; ++g) {
        const int slot = plan.compact_slot_of_group[g];
        if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
    }
    const int skip_atom =
        (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
            ? plan.atom_of_group[plan.skipped_group]
            : -1;

    bool any_nonzero_v = false;
    for (std::size_t dm = 0; dm < ndens && !any_nonzero_v; ++dm) {
        const double* v_dm = v_coords_batch + dm * ncoords;
        for (int s = 0; s < n_kept && !any_nonzero_v; ++s) {
            for (int ax = 0; ax < 3; ++ax) {
                const double vs =
                    (atom_of_slot[s] >= 0) ? v_dm[3 * atom_of_slot[s] + ax] : 0.0;
                const double vskip =
                    (skip_atom >= 0) ? v_dm[3 * skip_atom + ax] : 0.0;
                if (vs != vskip) {
                    any_nonzero_v = true;
                    break;
                }
            }
        }
    }
    if (!any_nonzero_v) return;

    eval_quartet_deriv1_cart_serial_device(
        bp_entry, kp_entry, si, sj, sk, sl, plan,
        prim_pairs, rsh, tables, cart_scratch, vrr_buf);

    const int ncart_4 = gpu_ncart(si.l) * gpu_ncart(sj.l) * gpu_ncart(sk.l) * gpu_ncart(sl.l);
    const double deg =
        ((i == j) ? 0.5 : 1.0) *
        ((k == l) ? 0.5 : 1.0) *
        ((i == k && j == l) ? 0.5 : 1.0);
    const double scale = deg * prescale;
    const std::size_t mat_elems = nbf * nbf;

    double* dir_cart = xform_scratch;
    double* xform_tmp = xform_scratch + ncart_4;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* v_dm = v_coords_batch + dm * ncoords;
        double w[3][3]{};
        bool dm_active = false;
        for (int s = 0; s < n_kept; ++s) {
            for (int ax = 0; ax < 3; ++ax) {
                const double vs =
                    (atom_of_slot[s] >= 0) ? v_dm[3 * atom_of_slot[s] + ax] : 0.0;
                const double vskip =
                    (skip_atom >= 0) ? v_dm[3 * skip_atom + ax] : 0.0;
                w[s][ax] = vs - vskip;
                if (w[s][ax] != 0.0) dm_active = true;
            }
        }
        if (!dm_active) continue;

        for (int m = 0; m < ncart_4; ++m) {
            double acc = 0.0;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double ws = w[s][ax];
                    if (ws != 0.0) {
                        acc = std::fma(ws, cart_scratch[(3 * s + ax) * ncart_4 + m], acc);
                    }
                }
            }
            dir_cart[m] = acc;
        }

        const double* ao_dir = transform_quartet_4axis_small_device(
            si.l, sj.l, sk.l, sl.l,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            *tables.fused_xform, dir_cart, xform_tmp);

        const double* D_dm = D_batch + dm * mat_elems;
        const bool sym_dm =
            (d_sym_flags != nullptr) ? (d_sym_flags[dm] != 0u) : single_d_is_sym;
        scatter_fock_deriv1_ao_block_serial_device(
            si, sj, sk, sl, scale, nbf, ao_dir, D_dm, sym_dm,
            (J_vjp_out != nullptr) ? (J_vjp_out + dm * mat_elems) : nullptr,
            (K_vjp_out != nullptr) ? (K_vjp_out + dm * mat_elems) : nullptr);
    }
}

#if defined(__CUDACC__) || defined(__CUDA__)

// ---------------------------------------------------------------------------
// 2. Shared Tier-2 block-cooperative 128-thread Rys d1 evaluator & Fock scatter
// ---------------------------------------------------------------------------
__device__ inline void scatter_fock_deriv1_ao_block_128_device(
    const GpuShellData& si,
    const GpuShellData& sj,
    const GpuShellData& sk,
    const GpuShellData& sl,
    double scale,
    std::size_t nbf,
    const double* __restrict__ ao_tensor,
    const double* __restrict__ D,
    bool d_is_sym,
    double* s_j_ab,
    double* __restrict__ J_plane,
    double* __restrict__ K_plane) noexcept
{
    const int d0 = si.dim_out;
    const int d1 = sj.dim_out;
    const int d2 = sk.dim_out;
    const int d3 = sl.dim_out;
    const int out_ab = d0 * d1;
    const int out_cd = d2 * d3;
    const int total_out = out_ab * out_cd;

    const auto off_i = static_cast<std::size_t>(si.bf_offset);
    const auto off_j = static_cast<std::size_t>(sj.bf_offset);
    const auto off_k = static_cast<std::size_t>(sk.bf_offset);
    const auto off_l = static_cast<std::size_t>(sl.bf_offset);

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            s_j_ab[ab] = 0.0;
        }
    }
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kCphfFockTier2Threads) {
        const double g = scale * ao_tensor[idx];
        if (g == 0.0) continue;

        const int ab = idx / out_cd;
        const int cd = idx % out_cd;
        const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
        const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
        const std::size_t kap = off_k + static_cast<std::size_t>(cd / d3);
        const std::size_t lam = off_l + static_cast<std::size_t>(cd % d3);

        if (J_plane != nullptr) {
            const double d_ij_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                         : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
            const double d_kl_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                         : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
            gpu_atomic_add_f64(s_j_ab + ab, g * d_kl_sum);
            gpu_atomic_add_f64(J_plane + kap * nbf + lam, g * d_ij_sum);
        }

        if (K_plane != nullptr) {
            gpu_atomic_add_f64(K_plane + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
            gpu_atomic_add_f64(K_plane + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
            gpu_atomic_add_f64(K_plane + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
            gpu_atomic_add_f64(K_plane + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
            if (!d_is_sym) {
                gpu_atomic_add_f64(K_plane + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
                gpu_atomic_add_f64(K_plane + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
                gpu_atomic_add_f64(K_plane + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
                gpu_atomic_add_f64(K_plane + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
            }
        }
    }
    __syncthreads();

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            const double v = s_j_ab[ab];
            if (v != 0.0) {
                const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
                const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
                gpu_atomic_add_f64(J_plane + mu * nbf + nu, v);
            }
        }
        __syncthreads();
    }
}

__device__ inline void eval_quartet_deriv1_cart_tier2_128_device(
    int la, int lb, int lc, int ld,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuQuartetDeriv1Plan& plan,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    double* s_vrr,
    double* s_t2,
    double* s_pw,
    volatile int* s_total_roots,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ block_cart) noexcept
{
    const int n_kept = plan.group_count - 1;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nCD = nc * nd;
    const int nBCD = nb * nCD;
    const int ncart_4 = na * nBCD;
    const int nroots = (la + lb + lc + ld + 1) / 2 + 1;

    const int la_ext = la + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = lb + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = lc + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = ld + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int vrr_vol = (ld_ext + 1) * s_l;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double* vrr_base =
        (vrr_vol <= kCphfFockSharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
    double* vrr_x = vrr_base;
    double* vrr_y = vrr_base + vrr_vol;
    double* vrr_z = vrr_base + 2 * vrr_vol;

    const int cart_kept_elems = 3 * n_kept * ncart_4;
    for (int idx = static_cast<int>(threadIdx.x);
         idx < cart_kept_elems;
         idx += kCphfFockTier2Threads) {
        block_cart[idx] = 0.0;
    }
    __syncthreads();

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[4] = {
                bp.two_alpha_a, bp.two_alpha_b,
                kp.two_alpha_a, kp.two_alpha_b,
            };
            const double pqx = bp.center[0] - kp.center[0];
            const double pqy = bp.center[1] - kp.center[1];
            const double pqz = bp.center[2] - kp.center[2];
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
            const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

            if (threadIdx.x == 0) {
                *s_total_roots = fill_rys_rsh_roots_device(
                    nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
            }
            __syncthreads();

            const int total_roots = *s_total_roots;
            const double ex41h = 0.5 * ex41;
            const double b10t = bp.zeta * kp.half_inv * ex41;
            const double bp01t = kp.zeta * bp.half_inv * ex41;
            const double cx[3] = {
                bp.zeta * pqx * ex41,
                bp.zeta * pqy * ex41,
                bp.zeta * pqz * ex41,
            };
            const double cpx[3] = {
                kp.zeta * pqx * ex41,
                kp.zeta * pqy * ex41,
                kp.zeta * pqz * ex41,
            };

            for (int r = 0; r < total_roots; ++r) {
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                    const double seed = (ax == 1) ? s_pw[r] : 1.0;
                    double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                    build_rys_vrr_1d_device(
                        la_ext, lb_ext, lc_ext, ld_ext, seed,
                        std::fma(cx[ax], tr, kp.minus_first[ax]),
                        std::fma(cx[ax], tr, kp.minus_second[ax]),
                        std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                        std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                        b10, b00, bp01, axis_dst);
                }
                __syncthreads();

                for (int out_idx = static_cast<int>(threadIdx.x);
                     out_idx < ncart_4;
                     out_idx += kCphfFockTier2Threads) {
                    const int ia = out_idx / nBCD;
                    const int rem1 = out_idx % nBCD;
                    const int ib_c = rem1 / nCD;
                    const int rem2 = rem1 % nCD;
                    const int ic = rem2 / nd;
                    const int id = rem2 % nd;

                    const GpuCcaComp ca = gpu_cca_component(la, ia);
                    const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                    const GpuCcaComp cc = gpu_cca_component(lc, ic);
                    const GpuCcaComp cd = gpu_cca_component(ld, id);

                    const int ex = cd.lx * s_l + cc.lx * s_k + cb.lx * s_j + ca.lx;
                    const int ey = cd.ly * s_l + cc.ly * s_k + cb.ly * s_j + ca.ly;
                    const int ez = cd.lz * s_l + cc.lz * s_k + cb.lz * s_j + ca.lz;
                    const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                    const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                    const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                    const double ix0 = vrr_x[ex];
                    const double iy0 = vrr_y[ey];
                    const double iz0 = vrr_z[ez];

                    for (int m = 0; m < plan.n_act_pos; ++m) {
                        const int pos = plan.act_pos[m];
                        const int slot = plan.act_slot[m];
                        const int st = step_pos[pos];
                        const double ta = two_a[pos];

                        double dx = ta * vrr_x[ex + st];
                        if (pw_x[pos] > 0) dx -= static_cast<double>(pw_x[pos]) * vrr_x[ex - st];
                        double dy = ta * vrr_y[ey + st];
                        if (pw_y[pos] > 0) dy -= static_cast<double>(pw_y[pos]) * vrr_y[ey - st];
                        double dz = ta * vrr_z[ez + st];
                        if (pw_z[pos] > 0) dz -= static_cast<double>(pw_z[pos]) * vrr_z[ez - st];

                        double* b_x = block_cart + (3 * slot + 0) * ncart_4;
                        double* b_y = block_cart + (3 * slot + 1) * ncart_4;
                        double* b_z = block_cart + (3 * slot + 2) * ncart_4;
                        b_x[out_idx] = std::fma(dx * iy0, iz0, b_x[out_idx]);
                        b_y[out_idx] = std::fma(ix0 * dy, iz0, b_y[out_idx]);
                        b_z[out_idx] = std::fma(ix0 * iy0, dz, b_z[out_idx]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Unified 128-thread block-cooperative AO-Hermite CPHF / VJP core
// (`IsVjp == false`: skeleton coordinate-plane scatter,
//  `IsVjp == true`:  directional VJP contraction scatter;
//  `la, lb, lc, ld <= 4`, `0 B` global scratch, `< 47.2 KB` static smem).
// ---------------------------------------------------------------------------
struct CphfCoordTarget {
    int n = 0;
    int idx[2]{0, 0};      // `rel_plane` (IsVjp=false) or global `coord` (IsVjp=true)
    double scale[2]{0.0, 0.0};
};

template <bool IsVjp>
__device__ LIBAOINT_GPU_FORCEINLINE void add_cphf_coord_target_device(
    int atom,
    int ax,
    double coeff,
    std::size_t sub_c0,
    std::size_t sub_c1,
    CphfCoordTarget& tgt) noexcept
{
    if (atom < 0 || coeff == 0.0) return;
    int key = 0;
    if constexpr (!IsVjp) {
        const auto coord = static_cast<std::size_t>(3 * atom + ax);
        if (coord < sub_c0 || coord >= sub_c1) return;
        key = static_cast<int>(coord - sub_c0);
    } else {
        (void)sub_c0;
        (void)sub_c1;
        key = 3 * atom + ax;
    }
    for (int i = 0; i < tgt.n; ++i) {
        if (tgt.idx[i] == key) {
            tgt.scale[i] += coeff;
            return;
        }
    }
    if (tgt.n < 2) {
        tgt.idx[tgt.n] = key;
        tgt.scale[tgt.n] = coeff;
        ++tgt.n;
    }
}

__device__ LIBAOINT_GPU_FORCEINLINE bool cphf_vjp_target_has_nonzero_weight_device(
    const CphfCoordTarget& tgt,
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ v_coords_batch) noexcept
{
    if (tgt.n <= 0) return false;
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* v_dm = v_coords_batch + dm * ncoords;
        double w_op = 0.0;
        for (int ti = 0; ti < tgt.n; ++ti) {
            w_op = std::fma(tgt.scale[ti], gpu_ldg(v_dm + tgt.idx[ti]), w_op);
        }
        if (w_op != 0.0) return true;
    }
    return false;
}

template <bool IsVjp>
__device__ inline void scatter_cphf_factorized_operator_tile_block_device(
    int tid,
    int op_kind,  // 0..2: CM_x/y/z, 3..5: D1_x/y/z
    const CphfCoordTarget& tgt,
    int p0,
    int p_cnt,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair& op,
    const double* __restrict__ g_e_out,
    const double* __restrict__ s_e_ax,
    int d1_flag,
    int d2_flag,
    const GpuSmallAxisCsr& s_csr1,
    const GpuSmallAxisCsr& s_csr2,
    const std::uint8_t s_tuv[][3],
    const double* __restrict__ s_S,
    std::size_t nbf,
    std::size_t sub_nc_or_ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_out,
    double* __restrict__ K_out,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_red4) noexcept
{
    if (tgt.n <= 0) return;
    if constexpr (!IsVjp) {
        if (tgt.n == 1 && tgt.scale[0] == 0.0) return;
        if (tgt.n == 2 && tgt.scale[0] == 0.0 && tgt.scale[1] == 0.0) return;
    }

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);
    const std::size_t mat_elems = nbf * nbf;

    const int n_cb = di1 * do2;
    const int n_ca = di1 * do1;
    const int n_db = di2 * do2;
    const int n_da = di2 * do1;
    const int nK = n_cb + n_ca + n_db + n_da;

    double* s_J_out = s_J_acc;
    double* s_J_in = s_J_acc + 225;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const double* Ex = s_e_ax;
    const double* Ey = s_e_ax + kGenHermiteEAxisSize;
    const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

    for (std::size_t dm = 0; dm < ndens; ++dm) {
        double w_vjp = 0.0;
        if constexpr (IsVjp) {
            const double* v_dm = v_coords_batch + dm * sub_nc_or_ncoords;
            for (int ti = 0; ti < tgt.n; ++ti) {
                w_vjp = std::fma(tgt.scale[ti], gpu_ldg(v_dm + tgt.idx[ti]), w_vjp);
            }
            if (w_vjp == 0.0) continue;
        }

        const double* D = D_batch + dm * mat_elems;
        const bool d_is_sym =
            (d_sym_flags != nullptr) ? (gpu_ldg(d_sym_flags + dm) != 0u) : single_d_is_sym;
        const bool want_j = (J_out != nullptr);
        const bool want_k = (K_out != nullptr);
        const int k_passes = (want_k && !d_is_sym) ? 2 : 1;

        for (int kp = 0; kp < k_passes; ++kp) {
            const bool trD = (kp != 0);
            const bool do_j = want_j && !trD;

            if (do_j) {
                for (int i = tid; i < dim_out; i += 128) s_J_out[i] = 0.0;
                for (int i = tid; i < dim_in; i += 128) s_J_in[i] = 0.0;
            }
            if (want_k) {
                for (int i = tid; i < nK; i += 128) s_K[i] = 0.0;
            }
            __syncthreads();

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (op_kind < 3) {
                    int p_sh = -1;
                    if (op_kind == 0 && tp > 0) p_sh = gpu_hermite_index(tp - 1, up, vp);
                    if (op_kind == 1 && up > 0) p_sh = gpu_hermite_index(tp, up - 1, vp);
                    if (op_kind == 2 && vp > 0) p_sh = gpu_hermite_index(tp, up, vp - 1);
                    if (p_sh < 0) continue;
                    const double* src = g_e_out + p_sh * dim_out;
                    for (int ao = tid; ao < dim_out; ao += 128) s_e_row[ao] = gpu_ldg(src + ao);
                } else {
                    const int dax = op_kind - 3;
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const int a = ao / do2;
                        const int b = ao % do2;
                        const int p1_end = s_csr1.row_ptr[a + 1];
                        const int p2_beg = s_csr2.row_ptr[b];
                        const int p2_end = s_csr2.row_ptr[b + 1];
                        double sum = 0.0;
                        for (int p1 = s_csr1.row_ptr[a]; p1 < p1_end; ++p1) {
                            const int ix = s_csr1.lx[p1];
                            const int iy = s_csr1.ly[p1];
                            const int iz = s_csr1.lz[p1];
                            const double v1 = s_csr1.val[p1];
                            for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                                const int jx = s_csr2.lx[p2];
                                const int jy = s_csr2.ly[p2];
                                const int jz = s_csr2.lz[p2];
                                const int sx = ix + jx;
                                const int sy = iy + jy;
                                const int sz = iz + jz;
                                if (sx + (dax == 0 ? 1 : 0) < tp ||
                                    sy + (dax == 1 ? 1 : 0) < up ||
                                    sz + (dax == 2 ? 1 : 0) < vp) {
                                    continue;
                                }
                                const double ex = (dax == 0)
                                    ? eval_gen_hermite_e_deriv_device(Ex, ix, jx, d1_flag, d2_flag, ta1, ta2, tp, false)
                                    : Ex[gen_hermite_e_offset(ix, jx, tp)];
                                if (ex == 0.0) continue;
                                const double ey = (dax == 1)
                                    ? eval_gen_hermite_e_deriv_device(Ey, iy, jy, d1_flag, d2_flag, ta1, ta2, up, false)
                                    : Ey[gen_hermite_e_offset(iy, jy, up)];
                                if (ey == 0.0) continue;
                                const double ez = (dax == 2)
                                    ? eval_gen_hermite_e_deriv_device(Ez, iz, jz, d1_flag, d2_flag, ta1, ta2, vp, false)
                                    : Ez[gen_hermite_e_offset(iz, jz, vp)];
                                sum = std::fma((v1 * s_csr2.val[p2]) * (ex * ey), ez, sum);
                            }
                        }
                        s_e_row[ao] = pref * sum;
                    }
                }
                __syncthreads();

                const double* s_S_row = s_S + r_p * dim_in;

                if (do_j) {
                    double my_v = 0.0;
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                        const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                        const double d_in_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                            : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
                        my_v = std::fma(s_S_row[ai], d_in_s, my_v);
                    }
                    double my_u = 0.0;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                        const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                        const double d_out_s = d_is_sym
                            ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                            : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
                        my_u = std::fma(s_e_row[ao], d_out_s, my_u);
                    }
                    my_v = warp_reduce_sum_f64(my_v);
                    my_u = warp_reduce_sum_f64(my_u);
                    if (lane == 0) {
                        s_red4[wid] = my_v;
                        s_red4[4 + wid] = my_u;
                    }
                    __syncthreads();
                    const double v_tot = s_red4[0] + s_red4[1] + s_red4[2] + s_red4[3];
                    const double u_tot = s_red4[4] + s_red4[5] + s_red4[6] + s_red4[7];
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        s_J_out[ao] = std::fma(s_e_row[ao], v_tot, s_J_out[ao]);
                    }
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        s_J_in[ai] = std::fma(s_S_row[ai], u_tot, s_J_in[ai]);
                    }
                    __syncthreads();
                }

                if (want_k) {
                    for (int idx = tid; idx < nK; idx += 128) {
                        double tv = 0.0;
                        if (idx < n_cb) {
                            const int c = idx / do2;
                            const int b = idx % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca) {
                            const int loc = idx - n_cb;
                            const int c = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int d = 0; d < di2; ++d) {
                                const std::size_t lam = off_i2 + static_cast<std::size_t>(d);
                                const double dv = trD ? gpu_ldg(D + lam * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + lam);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else if (idx < n_cb + n_ca + n_db) {
                            const int loc = idx - (n_cb + n_ca);
                            const int d = loc / do2;
                            const int b = loc % do2;
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(b);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + nu)
                                                      : gpu_ldg(D + nu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        } else {
                            const int loc = idx - (n_cb + n_ca + n_db);
                            const int d = loc / do1;
                            const int a = loc % do1;
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(a);
                            for (int c = 0; c < di1; ++c) {
                                const std::size_t kap = off_i1 + static_cast<std::size_t>(c);
                                const double dv = trD ? gpu_ldg(D + kap * nbf + mu)
                                                      : gpu_ldg(D + mu * nbf + kap);
                                tv = std::fma(s_S_row[c * di2 + d], dv, tv);
                            }
                        }
                        s_T[idx] = tv;
                    }
                    __syncthreads();

                    for (int idx = tid; idx < nK; idx += 128) {
                        double kv = 0.0;
                        if (idx < n_ca) {
                            const int a = idx / di1;
                            const int c = idx % di1;
                            const double* t_cb = s_T + c * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_cb[b], kv);
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            const int b = loc / di1;
                            const int c = loc % di1;
                            const double* t_ca = s_T + n_cb + c * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_ca[a], kv);
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            const int a = loc / di2;
                            const int d = loc % di2;
                            const double* t_db = s_T + n_cb + n_ca + d * do2;
                            const double* e_a = s_e_row + a * do2;
                            for (int b = 0; b < do2; ++b) kv = std::fma(e_a[b], t_db[b], kv);
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            const int b = loc / di2;
                            const int d = loc % di2;
                            const double* t_da = s_T + n_cb + n_ca + n_db + d * do1;
                            for (int a = 0; a < do1; ++a) kv = std::fma(s_e_row[a * do2 + b], t_da[a], kv);
                        }
                        s_K[idx] += kv;
                    }
                    __syncthreads();
                }
            }

            auto scatter_scaled_plane = [&](std::size_t p_off, double sc) noexcept {
                if (do_j) {
                    double* J = J_out + p_off;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double val = sc * s_J_out[ao];
                        if (val != 0.0) {
                            const std::size_t mu = off_o1 + static_cast<std::size_t>(ao / do2);
                            const std::size_t nu = off_o2 + static_cast<std::size_t>(ao % do2);
                            gpu_atomic_add_f64(J + mu * nbf + nu, val);
                        }
                    }
                    for (int ai = tid; ai < dim_in; ai += 128) {
                        const double val = sc * s_J_in[ai];
                        if (val != 0.0) {
                            const std::size_t kap = off_i1 + static_cast<std::size_t>(ai / di2);
                            const std::size_t lam = off_i2 + static_cast<std::size_t>(ai % di2);
                            gpu_atomic_add_f64(J + kap * nbf + lam, val);
                        }
                    }
                }
                if (want_k) {
                    double* K = K_out + p_off;
                    for (int idx = tid; idx < nK; idx += 128) {
                        const double val = sc * s_K[idx];
                        if (val == 0.0) continue;
                        std::size_t r_o = 0, r_i = 0;
                        if (idx < n_ca) {
                            r_o = off_o1 + static_cast<std::size_t>(idx / di1);
                            r_i = off_i1 + static_cast<std::size_t>(idx % di1);
                        } else if (idx < n_ca + n_cb) {
                            const int loc = idx - n_ca;
                            r_o = off_o2 + static_cast<std::size_t>(loc / di1);
                            r_i = off_i1 + static_cast<std::size_t>(loc % di1);
                        } else if (idx < n_ca + n_cb + n_da) {
                            const int loc = idx - (n_ca + n_cb);
                            r_o = off_o1 + static_cast<std::size_t>(loc / di2);
                            r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                        } else {
                            const int loc = idx - (n_ca + n_cb + n_da);
                            r_o = off_o2 + static_cast<std::size_t>(loc / di2);
                            r_i = off_i2 + static_cast<std::size_t>(loc % di2);
                        }
                        const std::size_t row = trD ? r_i : r_o;
                        const std::size_t col = trD ? r_o : r_i;
                        gpu_atomic_add_f64(K + row * nbf + col, val);
                    }
                }
            };

            if constexpr (IsVjp) {
                scatter_scaled_plane(dm * mat_elems, w_vjp);
            } else {
                for (int ti = 0; ti < tgt.n; ++ti) {
                    const double sc = tgt.scale[ti];
                    if (sc == 0.0) continue;
                    const std::size_t p_off =
                        (dm * sub_nc_or_ncoords + static_cast<std::size_t>(tgt.idx[ti])) * mat_elems;
                    scatter_scaled_plane(p_off, sc);
                }
            }
            __syncthreads();
        }
    }
}

template <bool IsVjp>
__device__ inline void eval_fock_deriv1_outer_pass_block_device(
    int tid,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_d1,
    bool diff_second_shell,
    const CphfCoordTarget cm_tgt[3],
    const CphfCoordTarget d1_tgt[3],
    std::size_t nbf,
    std::size_t sub_nc_or_ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_out,
    double* __restrict__ K_out,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_e_row,
    double* __restrict__ s_J_acc,
    double* __restrict__ s_T,
    double* __restrict__ s_K,
    double* __restrict__ s_G,
    double* __restrict__ s_red8) noexcept
{
    bool cm_act[3]{false, false, false};
    bool d1_act[3]{false, false, false};
    for (int ax = 0; ax < 3; ++ax) {
        if constexpr (IsVjp) {
            cm_act[ax] = cphf_vjp_target_has_nonzero_weight_device(
                cm_tgt[ax], ndens, sub_nc_or_ncoords, v_coords_batch);
            if (want_d1) {
                d1_act[ax] = cphf_vjp_target_has_nonzero_weight_device(
                    d1_tgt[ax], ndens, sub_nc_or_ncoords, v_coords_batch);
            }
        } else {
            cm_act[ax] = (cm_tgt[ax].n > 0);
            d1_act[ax] = want_d1 && (d1_tgt[ax].n > 0);
        }
    }
    const bool any_cm = cm_act[0] || cm_act[1] || cm_act[2];
    const bool any_d1 = want_d1 && (d1_act[0] || d1_act[1] || d1_act[2]);
    if (!any_cm && !any_d1) return;

    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);
    const int dim_out = so1.dim_out * so2.dim_out;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    if (any_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kCphfHermiteBufCap / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<128>(
                    tid, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncthreads();
            }

            if (any_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_scratch + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }

            if (any_cm) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (!cm_act[ax]) continue;
                    scatter_cphf_factorized_operator_tile_block_device<IsVjp>(
                        tid, ax, cm_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc_or_ncoords, ndens, D_batch, v_coords_batch,
                        d_sym_flags, single_d_is_sym,
                        J_out, K_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
            if (any_d1) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (!d1_act[ax]) continue;
                    scatter_cphf_factorized_operator_tile_block_device<IsVjp>(
                        tid, 3 + ax, d1_tgt[ax], p0, p_cnt,
                        so1, so2, si1, si2, op, g_e_out, s_scratch, d1_flag, d2_flag,
                        s_csr1, s_csr2, s_tuv, s_S,
                        nbf, sub_nc_or_ncoords, ndens, D_batch, v_coords_batch,
                        d_sym_flags, single_d_is_sym,
                        J_out, K_out, s_e_row, s_J_acc, s_T, s_K, s_red8);
                }
            }
        }
    }
}

template <bool IsVjp>
__device__ inline void run_fock_deriv1_hermite_block_body_device(
    int max_pair_ord1,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1_or_ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    bool single_d_is_sym,
    double* __restrict__ J_out,
    double* __restrict__ K_out,
    double* s_S,
    double* s_scratch,
    double* s_T,
    double* s_K,
    double* s_e_row,
    double* s_J_acc,
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    std::uint8_t s_tuv[220][3],
    double* s_G,
    double* s_red8,
    CphfCoordTarget s_cm_tgt[2][3],
    CphfCoordTarget s_d1_tgt[2][3]) noexcept
{
    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite24, s_tuv);
    }
    __syncthreads();

    const std::size_t sub_nc_or_ncoords =
        IsVjp ? sub_c1_or_ncoords : (sub_c1_or_ncoords - sub_c0);

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        int n_passes = 1;
        bool pass_ket_outer[2]{false, true};
        bool pass_want_d1[2]{false, false};
        bool pass_diff2[2]{false, false};

        if (tid == 0) {
            for (int p = 0; p < 2; ++p) {
                for (int ax = 0; ax < 3; ++ax) {
                    s_cm_tgt[p][ax] = CphfCoordTarget{};
                    s_d1_tgt[p][ax] = CphfCoordTarget{};
                }
            }
            if (bra_same && ket_same) {
                const bool bra_outer = (bp_entry.nprim_pairs <= kp_entry.nprim_pairs);
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_coord_target_device<IsVjp>(
                        bra_outer ? atoms[0] : atoms[2], ax, +scale,
                        sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        bra_outer ? atoms[2] : atoms[0], ax, -scale,
                        sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                }
            } else if (!bra_same && ket_same) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_coord_target_device<IsVjp>(
                        a_oth, ax, +scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        atoms[2], ax, -scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        a_diff, ax, +scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        a_oth, ax, -scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                }
            } else if (bra_same && !ket_same) {
                const int a_diff = diff2_ket ? atoms[3] : atoms[2];
                const int a_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_coord_target_device<IsVjp>(
                        a_oth, ax, +scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        atoms[0], ax, -scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        a_diff, ax, +scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        a_oth, ax, -scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                }
            } else if (self_pair) {
                const int a_diff = diff2_bra ? atoms[1] : atoms[0];
                const int a_oth = diff2_bra ? atoms[0] : atoms[1];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_coord_target_device<IsVjp>(
                        a_diff, ax, +(2.0 * scale), sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        a_oth, ax, -(2.0 * scale), sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                }
            } else {
                const int b_diff = diff2_bra ? atoms[1] : atoms[0];
                const int b_oth = diff2_bra ? atoms[0] : atoms[1];
                const int k_diff = diff2_ket ? atoms[3] : atoms[2];
                const int k_oth = diff2_ket ? atoms[2] : atoms[3];
                for (int ax = 0; ax < 3; ++ax) {
                    add_cphf_coord_target_device<IsVjp>(
                        b_oth, ax, +scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        k_oth, ax, -scale, sub_c0, sub_c1_or_ncoords, s_cm_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        b_diff, ax, +scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        b_oth, ax, -scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[0][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        k_diff, ax, +scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[1][ax]);
                    add_cphf_coord_target_device<IsVjp>(
                        k_oth, ax, -scale, sub_c0, sub_c1_or_ncoords, s_d1_tgt[1][ax]);
                }
            }
        }
        __syncthreads();

        if (bra_same && ket_same) {
            pass_ket_outer[0] = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
            pass_want_d1[0] = false;
        } else if (!bra_same && ket_same) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else if (bra_same && !ket_same) {
            pass_ket_outer[0] = true;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_ket;
        } else if (self_pair) {
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
        } else {
            n_passes = 2;
            pass_ket_outer[0] = false;
            pass_want_d1[0] = true;
            pass_diff2[0] = diff2_bra;
            pass_ket_outer[1] = true;
            pass_want_d1[1] = true;
            pass_diff2[1] = diff2_ket;
        }

        for (int pass = 0; pass < n_passes; ++pass) {
            const bool ko = pass_ket_outer[pass];
            eval_fock_deriv1_outer_pass_block_device<IsVjp>(
                tid,
                ko ? kp_entry : bp_entry,
                ko ? bp_entry : kp_entry,
                ko ? ket_e_base : bra_e_base,
                ko ? bra_e_base : ket_e_base,
                ko ? sk : si,
                ko ? sl : sj,
                ko ? si : sk,
                ko ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                pass_want_d1[pass], pass_diff2[pass],
                s_cm_tgt[pass], s_d1_tgt[pass],
                nbf, sub_nc_or_ncoords, ndens, D_batch, v_coords_batch,
                d_sym_flags, single_d_is_sym,
                J_out, K_out, s_tuv, s_csr1, s_csr2,
                s_S, s_scratch, s_e_row, s_J_acc, s_T, s_K, s_G, s_red8);
        }
        __syncthreads();
    }
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
