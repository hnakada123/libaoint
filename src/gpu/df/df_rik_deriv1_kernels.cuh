// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 17 direct bounded-VRAM
// RI-K response exchange (`d0`, `l_aux <= 7, l_obs <= 6`), 3-centre DF 1st
// nuclear derivative MO half-transformations (`d1`, `l_aux <= 6, l_obs <= 5`),
// and direct bounded-VRAM RI-K 1st nuclear derivative skeleton exchange AO
// matrices (`d1`, `l_aux <= 6, l_obs <= 5`):
//   - `contract_3c_half_transform_deriv1_serial_device`
//   - `eval_df2c_deriv1_slot0_pair_serial_device`.

#pragma once

#include "df/df_mo_deriv_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDfRikDeriv1Threads = 128;
inline constexpr int kDf3cHalfD1SmallCartCap = 324;   // 29.72 KB static shared memory
inline constexpr int kDf3cHalfD1Tier2TileQ = 16;      // 2 * 21 * 16 = 672 <= 1176 doubles in s_vrr
inline constexpr int kDf2cSlot0MaxCartPair = 784;     // ncart(6)^2 = 28 * 28 = 784 (32.38 KB shmem)

// ---------------------------------------------------------------------------
// Serial host/device 1-pass 3c `d1` MO half-transformation (`l_aux <= 6, l_obs <= 5`)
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
    const int np = gpu_ncart(lp);
    const int n_hi = gpu_ncart(l_hi);
    const int n_lo = gpu_ncart(l_lo);
    const int ncart3 = np * n_hi * n_lo;
    for (int idx = 0; idx < 6 * ncart3; ++idx) cart6[idx] = 0.0;

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cD1Cart6SerialAccumPolicy policy{meta, np, n_hi, n_lo, ncart3, cart6};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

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
        const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
        const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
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
                            if (acc[qt] != 0.0) gpu_atomic_add_f64(dst_mu + qt, acc[qt]);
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
                                if (acc[qt] != 0.0) gpu_atomic_add_f64(dst_nu + qt, acc[qt]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Serial host/device 2-centre DF `d1` Slot-0 (centre P) block evaluation (`l <= 6`)
// ---------------------------------------------------------------------------
struct Df2cSlot0SerialPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    int npq;
    double* cart3;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        double two_aX) const noexcept
    {
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < nq; ++ib_c) {
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d1[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, Ix, Iy, Iz, d1);
                const int elem = ia * nq + ib_c;
                cart3[0 * npq + elem] += meta.sign_p * d1[0];
                cart3[1 * npq + elem] += meta.sign_p * d1[1];
                cart3[2 * npq + elem] += meta.sign_p * d1[2];
            }
        }
    }
};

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

    const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
    DfRysSerialCtx<64, 16> ctx;
    Df2cSlot0SerialPolicy policy{meta, np, nq, npq, cart3};
    for_each_df2c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, sq, aux_prim_pairs, meta, rsh, tables, ctx, policy);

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
