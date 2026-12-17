// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 17 direct bounded-VRAM
// RI-K response exchange (`d0`, `l_aux <= 7, l_obs <= 6`), 3-centre DF 1st
// nuclear derivative MO half-transformations (`d1`, `l_aux <= 6, l_obs <= 5`),
// and direct bounded-VRAM RI-K 1st nuclear derivative skeleton exchange AO
// matrices (`d1`, `l_aux <= 6, l_obs <= 5`):
//   - `ri_k_asym_exchange_accum_serial_device`:
//       `K_b[mu, nu] += sum_{p, m} B_tilde_left[p, mu, m] * B_right[p, nu, col_beg + m]`
//   - `contract_3c_half_transform_deriv1_serial_device`:
//       `B_half_deriv[x - sub_c0, P_rel, mu, m] += sum_{sigma} (d(P | mu sigma)/dR_x) C_mo[sigma, m]`
//   - `eval_df2c_deriv1_slot0_pair_serial_device`:
//       `G_alpha(R, S) = I[atom(R) != atom(S)] * d(R | S)/dR_{P,alpha}` (`l_aux <= 6`)
//   - `ri_k_batched_outer_accum_serial_device`:
//       `K_deriv[z, mu, nu] += scale * sum_{p, m} X[z*x_z + p, mu, m] * Y[z*y_z + p, nu, m]`.

#pragma once

#include "df_mo_deriv_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDfRikDeriv1Threads = 128;
inline constexpr int kDfRikDeriv1GemmThreads = 256;
inline constexpr int kDf3cHalfD1SmallCartCap = 324;   // 29.72 KB static shared memory
inline constexpr int kDf3cHalfD1Tier2TileQ = 16;      // 2 * 21 * 16 = 672 <= 1176 doubles in s_vrr
inline constexpr int kDf2cSlot0MaxCartPair = 784;     // ncart(6)^2 = 28 * 28 = 784 (32.38 KB shmem)

// ---------------------------------------------------------------------------
// 1. Bilinear asymmetric / transition-density RI-K accumulation building block:
//    `K_b[mu * nbf + nu] += sum_{p = 0..p_cnt-1} sum_{m = 0..sub_nmo-1}
//         B_tilde_left[(p * nbf + mu) * sub_nmo + m] *
//         B_right_concat[(p * nbf + nu) * right_nmo_stride + (col_beg + m)]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void ri_k_asym_exchange_accum_serial_device(
    const double* __restrict__ B_tilde_left,
    const double* __restrict__ B_right_concat,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t right_nmo_stride,
    std::size_t col_beg,
    double* __restrict__ K_b_inout) noexcept
{
    if (p_cnt == 0 || nbf == 0 || sub_nmo == 0) return;
    const std::size_t ld_left = nbf * sub_nmo;
    const std::size_t ld_right = nbf * right_nmo_stride;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            double acc = 0.0;
            for (std::size_t p = 0; p < p_cnt; ++p) {
                const double* bl = B_tilde_left + p * ld_left + mu * sub_nmo;
                const double* br = B_right_concat + p * ld_right + nu * right_nmo_stride + col_beg;
                for (std::size_t m = 0; m < sub_nmo; ++m) {
                    acc = std::fma(bl[m], br[m], acc);
                }
            }
            K_b_inout[mu * nbf + nu] += acc;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Batched outer-product contraction across `z = 0..nc_w-1` (used for both
//    the 3-centre derivative term `scale = +1.0` and the `O(N^4)` atom-sliced
//    2-centre metric derivative term `scale = -1.0`):
//    `K_batch[(z * nbf + mu) * nbf + nu] += scale *
//         sum_{p = 0..p_cnt-1} sum_{m = 0..sub_nmo-1}
//             X[((z * x_z_stride + p) * nbf + mu) * sub_nmo + m] *
//             Y[((z * y_z_stride + p) * nbf + nu) * sub_nmo + m]`.
//    Setting `x_z_stride = 0` or `y_z_stride = 0` broadcasts a static
//    `[p_cnt, nbf, sub_nmo]` slice across all `z`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void ri_k_batched_outer_accum_serial_device(
    const double* __restrict__ X,
    std::size_t x_z_stride,
    const double* __restrict__ Y,
    std::size_t y_z_stride,
    std::size_t nc_w,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t sub_nmo,
    double scale,
    double* __restrict__ K_batch_inout) noexcept
{
    if (nc_w == 0 || p_cnt == 0 || nbf == 0 || sub_nmo == 0 || scale == 0.0) return;
    const std::size_t ld_row = nbf * sub_nmo;
    const std::size_t nbf2 = nbf * nbf;
    for (std::size_t z = 0; z < nc_w; ++z) {
        const double* X_z = X + (z * x_z_stride) * ld_row;
        const double* Y_z = Y + (z * y_z_stride) * ld_row;
        double* K_z = K_batch_inout + z * nbf2;
        for (std::size_t mu = 0; mu < nbf; ++mu) {
            for (std::size_t nu = 0; nu < nbf; ++nu) {
                double acc = 0.0;
                for (std::size_t p = 0; p < p_cnt; ++p) {
                    const double* xp = X_z + p * ld_row + mu * sub_nmo;
                    const double* yp = Y_z + p * ld_row + nu * sub_nmo;
                    for (std::size_t m = 0; m < sub_nmo; ++m) {
                        acc = std::fma(xp[m], yp[m], acc);
                    }
                }
                K_z[mu * nbf + nu] = std::fma(scale, acc, K_z[mu * nbf + nu]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Serial host/device 1-pass 3c `d1` MO half-transformation
//    (`l_aux <= 6, l_obs <= 5`):
//    `B_half_deriv[(((x - sub_c0) * sub_naux + P_rel) * nbf + mu) * sub_nmo + m]
//         += sum_{sigma} (d(P | mu sigma)/dR_x) * C_mo[sigma * sub_nmo + m]`,
//    exploiting canonical orbital shell pair `(kp.i >= kp.j)` symmetry and
//    atom-grouped `(sig0, sig1)` translational invariance before the 3-axis
//    Cartesian-to-AO transformation.
// ---------------------------------------------------------------------------
template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_half_transform_deriv1_serial_device(
    const Df3cContractTask& task,
    std::size_t sub_c0,
    std::size_t sub_c1,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_mo,
    std::size_t nbf,
    std::size_t sub_nmo,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart6,
    double* __restrict__ work0,
    double* __restrict__ work1,
    double* __restrict__ d_B_half_deriv_out) noexcept
{
    if (sub_c0 >= sub_c1 || sub_naux == 0 || nbf == 0 || sub_nmo == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    int uniq_atoms[3]{-1, -1, -1};
    const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
    if (n_uniq <= 0) return;

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;

    int drop_c = 0;
    int kept_c[2] = {1, 2};
    choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
    const int c0 = kept_c[0];
    const int c1 = kept_c[1];

    const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
    const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
    const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart3; ++idx) cart6[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;  // <= 9
    const int s_k = lp_ext + 1;
    const int s_l = (lhi_ext + 1) * s_k;
    const int step_c[3] = {1, s_k, s_l};

    double t2_arr[18];
    double prefW_arr[18];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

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
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lhi_ext, llo_ext, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                int elem = 0;
                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        for (int ic = 0; ic < n_lo; ++ic, ++elem) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                Ix, Iy, Iz, d6);
                            for (int s = 0; s < 6; ++s) {
                                cart6[s * ncart3 + elem] += d6[s];
                            }
                        }
                    }
                }
            }
        }
    }

    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);
    const std::size_t aux_plane_elems = nbf * sub_nmo;
    const std::size_t coord_plane_elems = sub_naux * aux_plane_elems;

    for (int ua = 0; ua < n_uniq; ++ua) {
        const int A = uniq_atoms[ua];
        const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
        if (sig0 == 0 && sig1 == 0) continue;

        for (int ax = 0; ax < 3; ++ax) {
            const auto x = static_cast<std::size_t>(3 * A + ax);
            if (x < sub_c0 || x >= sub_c1) continue;

            const double* src0 = cart6 + (0 + ax) * ncart3;
            const double* src1 = cart6 + (3 + ax) * ncart3;
            for (int idx = 0; idx < ncart3; ++idx) {
                work0[idx] =
                    static_cast<double>(sig0) * src0[idx] +
                    static_cast<double>(sig1) * src1[idx];
            }

            const double* blk = transform_3c_axes_serial_device(
                lp, l_hi, l_lo,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, work0, work1);

            double* coord_dst = d_B_half_deriv_out + (x - sub_c0) * coord_plane_elems;

            for (std::size_t q0 = 0;
                 q0 < sub_nmo;
                 q0 += static_cast<std::size_t>(kDf3cMoSerialTileQ)) {
                const std::size_t rem_q = sub_nmo - q0;
                const int q_cnt = static_cast<int>(
                    rem_q < static_cast<std::size_t>(kDf3cMoSerialTileQ)
                        ? rem_q
                        : static_cast<std::size_t>(kDf3cMoSerialTileQ));

                for (int a = 0; a < dim_p; ++a) {
                    const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                    double* dst_P = coord_dst + P_rel * aux_plane_elems;
                    const double* blk_a = blk + a * dim_hi * dim_lo;

                    for (int b = 0; b < dim_hi; ++b) {
                        double acc[kDf3cMoSerialTileQ]{};
                        const double* row_ab = blk_a + b * dim_lo;
                        for (int c = 0; c < dim_lo; ++c) {
                            const double v = row_ab[c];
                            const double* cm =
                                d_C_mo + (bf_lo + static_cast<std::size_t>(c)) * sub_nmo + q0;
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                acc[qt] = std::fma(v, cm[qt], acc[qt]);
                            }
                        }
                        double* dst_mu =
                            dst_P + (bf_hi + static_cast<std::size_t>(b)) * sub_nmo + q0;
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            gpu_atomic_add_f64(dst_mu + qt, acc[qt]);
                        }
                    }

                    if (!same_obs) {
                        for (int c = 0; c < dim_lo; ++c) {
                            double acc[kDf3cMoSerialTileQ]{};
                            for (int b = 0; b < dim_hi; ++b) {
                                const double v = blk_a[b * dim_lo + c];
                                const double* cm =
                                    d_C_mo + (bf_hi + static_cast<std::size_t>(b)) * sub_nmo + q0;
                                for (int qt = 0; qt < q_cnt; ++qt) {
                                    acc[qt] = std::fma(v, cm[qt], acc[qt]);
                                }
                            }
                            double* dst_nu =
                                dst_P + (bf_lo + static_cast<std::size_t>(c)) * sub_nmo + q0;
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                gpu_atomic_add_f64(dst_nu + qt, acc[qt]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Serial host/device 2-centre DF `d1` Slot-0 (centre P) block evaluation
//    (`l_P, l_Q <= 6`, max 1D VRR `(6+1)*(6+2) = 56 <= 64`) for the `O(N^4)`
//    atom-partitioned RI-K metric derivative term:
//      `G_alpha(R, S) = I[atom(R) != atom(S)] * d(R | S)/dR_{P, alpha}`
//    written atomic-free into `d_G3_out[ax * (n_rows * n_cols) + row * n_cols + col]`,
//    with optional anti-symmetric mirror write `-blk[a, b]` into
//    `(mirror_row_off + b, mirror_col_off + a)` when `mirror_row_off >= 0`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_df2c_deriv1_slot0_pair_serial_device(
    const Df2cTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    std::size_t n_rows,
    std::size_t n_cols,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart3,
    double* __restrict__ w0,
    double* __restrict__ w1,
    double* __restrict__ d_G3_out) noexcept
{
    if (n_rows == 0 || n_cols == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.p];
    const GpuAuxShellEntry sq = aux_shells[task.q];
    if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) return;

    const int lp = sp.l;
    const int lq = sq.l;
    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int npq = np * nq;
    for (int idx = 0; idx < 3 * npq; ++idx) cart3[idx] = 0.0;

    const int X = (lp <= lq) ? 0 : 1;
    const int lp_ext = lp + (X == 0 ? 1 : 0);
    const int lq_ext = lq + (X == 1 ? 1 : 0);
    const int s_k = lp_ext + 1;
    const int step_x = (X == 0) ? 1 : s_k;
    const double sign_p = (X == 0) ? 1.0 : -1.0;
    const int nroots = (lp + lq + 1) / 2 + 1;  // <= 7

    double t2_arr[16];
    double prefW_arr[16];
    double Ix[64];
    double Iy[64];
    double Iz[64];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = aux_prim_pairs + sq.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
            const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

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
                    lp_ext, 0, lq_ext, 0, 1.0,
                    cx[0] * tr, cx[0] * tr, -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lq_ext, 0, prefW_arr[r],
                    cx[1] * tr, cx[1] * tr, -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp_ext, 0, lq_ext, 0, 1.0,
                    cx[2] * tr, cx[2] * tr, -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < nq; ++ib_c) {
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        double d1[3];
                        eval_2c_d1_elem_from_vrr_device(
                            cp, cq, s_k, X, step_x, two_aX, Ix, Iy, Iz, d1);
                        const int elem = ia * nq + ib_c;
                        cart3[0 * npq + elem] += sign_p * d1[0];
                        cart3[1 * npq + elem] += sign_p * d1[1];
                        cart3[2 * npq + elem] += sign_p * d1[2];
                    }
                }
            }
        }
    }

    const int dim_p = sp.dim_out;
    const int dim_q = sq.dim_out;
    const std::size_t plane = n_rows * n_cols;
    const auto row0 = static_cast<std::size_t>(task.row_off);
    const auto col0 = static_cast<std::size_t>(task.col_off);
    const bool has_mirror = (task.mirror_row_off >= 0 && task.mirror_col_off >= 0);
    const auto m_row0 = has_mirror ? static_cast<std::size_t>(task.mirror_row_off) : 0u;
    const auto m_col0 = has_mirror ? static_cast<std::size_t>(task.mirror_col_off) : 0u;

    for (int ax = 0; ax < 3; ++ax) {
        for (int idx = 0; idx < npq; ++idx) w0[idx] = cart3[ax * npq + idx];
        const double* blk = transform_2c_axes_serial_device(
            lp, lq,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(sq.axis_mode),
            prescale, *tables.fused_xform, w0, w1);

        double* dst_ax = d_G3_out + static_cast<std::size_t>(ax) * plane;
        for (int a = 0; a < dim_p; ++a) {
            double* dst_row = dst_ax + (row0 + static_cast<std::size_t>(a)) * n_cols + col0;
            const double* src_row = blk + a * dim_q;
            for (int b = 0; b < dim_q; ++b) {
                dst_row[b] = src_row[b];
            }
        }
        if (has_mirror) {
            for (int a = 0; a < dim_p; ++a) {
                const double* src_row = blk + a * dim_q;
                for (int b = 0; b < dim_q; ++b) {
                    dst_ax[(m_row0 + static_cast<std::size_t>(b)) * n_cols +
                           (m_col0 + static_cast<std::size_t>(a))] = -src_row[b];
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
