// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 13 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`, `l_aux <= 7, l_obs <= 6`):
//   - `contract_3c_mo_transform_serial_device`: 1-pass 2-index MO transformation
//     `(P | mu nu) -> B_mo[P_rel, p, q] = sum_{mu,nu} (P | mu nu) C_bra[mu, p] C_ket[nu, q]`
//     via 2-stage shell-tile micro-contraction without materializing `[naux, nbf, nmo]`.

#pragma once

#include "df/df_batch_half_kernels.cuh"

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

    const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 20> ctx;
    Df3cD0CartSerialAccumPolicy policy{lp, l_hi, l_lo, np, n_hi, n_lo, meta.s_k, meta.s_l, cart_buf0};
    for_each_df3c_rys_vrr_root_device<0>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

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
                    if (out_q[qt] != 0.0) gpu_atomic_add_f64(dst_row + qt, out_q[qt]);
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
