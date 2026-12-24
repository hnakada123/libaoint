// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for CPHF / CPKS 4-centre 2-electron
// skeleton Coulomb and Exchange 1st nuclear derivative matrices
// (`gpu::contract_fock_deriv1*`, `BraKet::xx_xx`, `deriv_order == 1`, `l <= 5`).

#pragma once

#include "deriv1_kernels.cuh"
#include "fock_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kCphfFockTier2Threads = 128;
inline constexpr int kCphfFockSharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 B = 32,760 B

// ---------------------------------------------------------------------------
// 4-centre 2-electron `d1` skeleton Fock quartet evaluator + 8-fold scatter
// (`cart_scratch` >= `9 * ncart_4`, `xform_scratch` >= `2 * ncart_4`,
//  `vrr_buf` >= `3 * vrr_vol`).
// Used directly on GPU by Tier-1 threads (`L_total <= 2`, `ncart_4 <= 9`,
// `vrr_vol <= 24`, 0 bytes shared memory) and on host for verification.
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
        if (slot >= 0 && slot < 3) {
            atom_of_slot[slot] = plan.atom_of_group[g];
        }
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

// ---------------------------------------------------------------------------
// Directional 1st nuclear derivative (VJP) Tier-1 serial quartet evaluator +
// fused linear combination before 4-axis AO transform and Fock scatter.
// ---------------------------------------------------------------------------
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
        if (slot >= 0 && slot < 3) {
            atom_of_slot[slot] = plan.atom_of_group[g];
        }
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

}  // namespace libaoint::gpu::detail
