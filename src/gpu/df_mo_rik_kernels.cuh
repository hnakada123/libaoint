// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 13 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`, `l_aux <= 7, l_obs <= 6`):
//   - `contract_3c_mo_transform_serial_device`: 1-pass 2-index MO transformation
//     `(P | mu nu) -> B_mo[P_rel, p, q] = sum_{mu,nu} (P | mu nu) C_bra[mu, p] C_ket[nu, q]`
//     via 2-stage shell-tile micro-contraction without materializing `[naux, nbf, nmo]`.
//   - `ri_k_metric_mm_serial_device` & `ri_k_exchange_accum_serial_device`:
//     host/device reference building blocks for bounded-VRAM GPU RI-K exchange
//     matrix assembly `K_s[mu, nu] += sum_{P, Q, m in s} B_{P,mu,m} M_{P,Q} B_{Q,nu,m}`.

#pragma once

#include "df_batch_half_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDf3cMoSerialTileQ = 4;
inline constexpr int kDf3cMoTier2TileQ = 16;  // 2 * 28 * 16 = 896 doubles <= 1176 in s_vrr

// ---------------------------------------------------------------------------
// 1. 1-pass 3c DF 2-index MO full transformation (`d0`, `l_aux <= 7, l_obs <= 6`):
//    `B_mo[(P_rel * sub_nbra + p) * sub_nket + q] +=
//         sum_{mu, nu} (P | mu nu) * C_bra[mu * sub_nbra + p] * C_ket[nu * sub_nket + q]`
//    exploiting canonical OBS shell pair `(kp.i >= kp.j)` symmetry and 2-stage
//    micro-tiling along `q` (`kDf3cMoSerialTileQ = 4`).
// ---------------------------------------------------------------------------
template <int VrrCap = 392, int MaxObsDim = 28>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_transform_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart_buf0,
    double* __restrict__ cart_buf1,
    double* __restrict__ d_B_mo_out) noexcept
{
    if (sub_nbra == 0 || sub_nket == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];

    const int lp = sp.l;
    const int l_hi = s_hi.l;
    const int l_lo = s_lo.l;
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < ncart3; ++idx) cart_buf0[idx] = 0.0;

    const int nroots = (lp + l_hi + l_lo) / 2 + 1;  // <= 10
    const int s_k = lp + 1;
    const int s_l = (l_hi + 1) * s_k;

    double t2_arr[20];
    double prefW_arr[20];
    double Ix[VrrCap];
    double Iy[VrrCap];
    double Iz[VrrCap];

    const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = b_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = k_pp[ik];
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
                if (lp == 0 && l_hi == 0 && l_lo == 0) {
                    cart_buf0[0] += prefW_arr[r];
                    continue;
                }

                const double b00 = ex41h * tr;
                const double b10 = std::fma(-b10t, tr, kp.half_inv);
                const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    -cpx[0] * tr, -cpx[0] * tr,
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    -cpx[1] * tr, -cpx[1] * tr,
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    lp, 0, l_hi, l_lo, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    -cpx[2] * tr, -cpx[2] * tr,
                    b10, b00, bp01, Iz);

                for (int ia = 0; ia < np; ++ia) {
                    const GpuCcaComp cp = gpu_cca_component(lp, ia);
                    for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const int base_x = ch.lx * s_k + cp.lx;
                        const int base_y = ch.ly * s_k + cp.ly;
                        const int base_z = ch.lz * s_k + cp.lz;
                        double* dst_row = cart_buf0 + (ia * n_hi + ib_c) * n_lo;
                        for (int ic = 0; ic < n_lo; ++ic) {
                            const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                            const double val =
                                Ix[cl.lx * s_l + base_x] *
                                Iy[cl.ly * s_l + base_y] *
                                Iz[cl.lz * s_l + base_z];
                            dst_row[ic] += val;
                        }
                    }
                }
            }
        }
    }

    const double* blk = transform_3c_axes_serial_device(
        lp, l_hi, l_lo,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart_buf0, cart_buf1);

    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (kp_entry.i == kp_entry.j);

    double t1[MaxObsDim * kDf3cMoSerialTileQ];
    double t2[MaxObsDim * kDf3cMoSerialTileQ];

    for (std::size_t q0 = 0; q0 < sub_nket; q0 += static_cast<std::size_t>(kDf3cMoSerialTileQ)) {
        const std::size_t rem_q = sub_nket - q0;
        const int q_cnt = static_cast<int>(
            rem_q < static_cast<std::size_t>(kDf3cMoSerialTileQ)
                ? rem_q
                : static_cast<std::size_t>(kDf3cMoSerialTileQ));

        for (int a = 0; a < dim_p; ++a) {
            const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
            const double* blk_a = blk + a * dim_hi * dim_lo;

            // Stage 1a: quarter-transform ket on `s_lo` -> `t1[b, qt]`
            for (int b = 0; b < dim_hi; ++b) {
                double acc[kDf3cMoSerialTileQ]{};
                const double* row_ab = blk_a + b * dim_lo;
                for (int c = 0; c < dim_lo; ++c) {
                    const double v = row_ab[c];
                    const double* ck =
                        d_C_ket + (bf_lo + static_cast<std::size_t>(c)) * sub_nket + q0;
                    for (int qt = 0; qt < q_cnt; ++qt) {
                        acc[qt] = std::fma(v, ck[qt], acc[qt]);
                    }
                }
                for (int qt = 0; qt < q_cnt; ++qt) {
                    t1[b * kDf3cMoSerialTileQ + qt] = acc[qt];
                }
            }

            // Stage 1b: quarter-transform ket on `s_hi` when `kp.i != kp.j` -> `t2[c, qt]`
            if (!same_obs) {
                for (int c = 0; c < dim_lo; ++c) {
                    double acc[kDf3cMoSerialTileQ]{};
                    for (int b = 0; b < dim_hi; ++b) {
                        const double v = blk_a[b * dim_lo + c];
                        const double* ck =
                            d_C_ket + (bf_hi + static_cast<std::size_t>(b)) * sub_nket + q0;
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            acc[qt] = std::fma(v, ck[qt], acc[qt]);
                        }
                    }
                    for (int qt = 0; qt < q_cnt; ++qt) {
                        t2[c * kDf3cMoSerialTileQ + qt] = acc[qt];
                    }
                }
            }

            // Stage 2: contract bra `p` and accumulate into `d_B_mo_out[P_rel, p, q0 + qt]`
            double* dst_plane = d_B_mo_out + P_rel * sub_nbra * sub_nket + q0;
            for (std::size_t p = 0; p < sub_nbra; ++p) {
                double out_q[kDf3cMoSerialTileQ]{};
                for (int b = 0; b < dim_hi; ++b) {
                    const double cb =
                        d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                    for (int qt = 0; qt < q_cnt; ++qt) {
                        out_q[qt] = std::fma(cb, t1[b * kDf3cMoSerialTileQ + qt], out_q[qt]);
                    }
                }
                if (!same_obs) {
                    for (int c = 0; c < dim_lo; ++c) {
                        const double cb =
                            d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            out_q[qt] = std::fma(cb, t2[c * kDf3cMoSerialTileQ + qt], out_q[qt]);
                        }
                    }
                }
                double* dst_row = dst_plane + p * sub_nket;
                for (int qt = 0; qt < q_cnt; ++qt) {
                    gpu_atomic_add_f64(dst_row + qt, out_q[qt]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. RI-K auxiliary metric multiplication building block:
//    `W_tile[p * ld_row + k] = sum_{q = 0..naux_b-1} M_tile[p * naux_b + q] * B_b[q * ld_row + k]`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void ri_k_metric_mm_serial_device(
    const double* __restrict__ M_tile,
    const double* __restrict__ B_b,
    std::size_t p_cnt,
    std::size_t naux_b,
    std::size_t ld_row,
    double* __restrict__ W_tile_out) noexcept
{
    for (std::size_t p = 0; p < p_cnt; ++p) {
        double* w_row = W_tile_out + p * ld_row;
        for (std::size_t k = 0; k < ld_row; ++k) w_row[k] = 0.0;
        const double* m_row = M_tile + p * naux_b;
        for (std::size_t q = 0; q < naux_b; ++q) {
            const double mq = m_row[q];
            if (mq == 0.0) continue;
            const double* b_row = B_b + q * ld_row;
            for (std::size_t k = 0; k < ld_row; ++k) {
                w_row[k] = std::fma(mq, b_row[k], w_row[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. RI-K orbital exchange matrix accumulation building block:
//    `K_s[mu * nbf + nu] += sum_{p = 0..p_cnt-1} sum_{m = 0..col_width-1}
//         B_a_slice[(p * nbf + mu) * sub_nmo + (col_beg + m)] *
//         W_tile[(p * nbf + nu) * sub_nmo + (col_beg + m)]`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void ri_k_exchange_accum_serial_device(
    const double* __restrict__ B_a_slice,
    const double* __restrict__ W_tile,
    std::size_t p_cnt,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t col_beg,
    std::size_t col_width,
    double* __restrict__ K_s_inout) noexcept
{
    if (p_cnt == 0 || nbf == 0 || col_width == 0) return;
    const std::size_t ld_row = nbf * sub_nmo;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
        for (std::size_t nu = 0; nu < nbf; ++nu) {
            double acc = 0.0;
            for (std::size_t p = 0; p < p_cnt; ++p) {
                const double* ba = B_a_slice + p * ld_row + mu * sub_nmo + col_beg;
                const double* wt = W_tile + p * ld_row + nu * sub_nmo + col_beg;
                for (std::size_t m = 0; m < col_width; ++m) {
                    acc = std::fma(ba[m], wt[m], acc);
                }
            }
            K_s_inout[mu * nbf + nu] += acc;
        }
    }
}

}  // namespace libaoint::gpu::detail
