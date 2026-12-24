// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for Phase 16 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`) MO-space 1st / 2nd nuclear derivative
// contractions and 1st nuclear derivative 2-index MO transformations:
//   - `contract_3c_mo_deriv1_serial_device` (`d1`, `l_aux <= 6, l_obs <= 5`)
//   - `contract_3c_mo_deriv2_serial_device` (`d2`, `l_aux <= 5, l_obs <= 4`)
//   - `contract_3c_mo_transform_deriv1_serial_device` (`d1`, `l_aux <= 6, l_obs <= 5`).

#pragma once

#include "df/df_cphf_deriv1_kernels.cuh"
#include "df/df_mo_rik_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

inline constexpr int kDfMoDerivThreads = 128;
inline constexpr int kDfMoDerivSmallCartCap = 1680;  // 35.73 KB static shared memory
inline constexpr int kDfMoTransD1SmallCartCap = 324; // 6*324 + 2*324 -> 29.73 KB static shared memory
inline constexpr int kDfMoTransD1Tier2TileQ = 16;    // 2 * 21 * 16 = 672 <= 1176 doubles in s_vrr

// ---------------------------------------------------------------------------
// 1. Serial 3-axis transposed weight transformation
//    `[dim_p, dim_hi, dim_lo] -> [np, n_hi, n_lo]`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_3c_weight_transpose_serial_device(
    int la,
    int lb,
    int lc,
    GpuAxisMode ma,
    GpuAxisMode mb,
    GpuAxisMode mc,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[3] = {la, lb, lc};
    const GpuAxisMode m_arr[3] = {ma, mb, mc};
    int dims[3] = {
        gpu_axis_output_dim(la, ma),
        gpu_axis_output_dim(lb, mb),
        gpu_axis_output_dim(lc, mc),
    };

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 2; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
        transform_xl_axis_transpose_serial_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        dims[ax] = gpu_ncart(l);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2];
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Folded canonical 3-centre MO->AO->Cartesian triplet weight builder
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_df3c_mo_folded_weight_serial_device(
    std::size_t aux_bf_base,
    const GpuAuxShellEntry& sp,
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_p = sp.dim_out;
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const std::size_t rel_bf_p = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
    const bool same_obs = (sh_hi == sh_lo);
    const std::size_t u_p_stride = nbf * sub_nket;

    for (int a = 0; a < dim_p; ++a) {
        const double* U_P = d_U_sub + (rel_bf_p + static_cast<std::size_t>(a)) * u_p_stride;
        for (int b = 0; b < dim_hi; ++b) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(b);
            const double* u_mu = U_P + mu * sub_nket;
            const double* ck_mu = d_C_ket_sub + mu * sub_nket;
            for (int c = 0; c < dim_lo; ++c) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(c);
                const double* ck_nu = d_C_ket_sub + nu * sub_nket;
                double sum = 0.0;
                for (std::size_t q = 0; q < sub_nket; ++q) {
                    sum = std::fma(u_mu[q], ck_nu[q], sum);
                }
                if (!same_obs) {
                    const double* u_nu = U_P + nu * sub_nket;
                    for (std::size_t q = 0; q < sub_nket; ++q) {
                        sum = std::fma(u_nu[q], ck_mu[q], sum);
                    }
                }
                w_buf0[(a * dim_hi + b) * dim_lo + c] = sum;
            }
        }
    }

    return transform_3c_weight_transpose_serial_device(
        sp.l, s_hi.l, s_lo.l,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, ftab, w_buf0, w_buf1);
}

// ---------------------------------------------------------------------------
// 4. Serial host/device 3c MO-space `d1` nuclear gradient contraction
// ---------------------------------------------------------------------------
struct Df3cMoDeriv1SerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    const double* w_cart;
    double acc6[6];

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic) {
                    const double w = w_cart[(ia * n_hi + ib_c) * n_lo + ic];
                    if (w == 0.0) continue;
                    const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                    double d6[6];
                    eval_df3c_d1_6_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
                        Ix, Iy, Iz, d6);
                    for (int s = 0; s < 6; ++s) {
                        acc6[s] = std::fma(w, d6[s], acc6[s]);
                    }
                }
            }
        }
    }
};

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_deriv1_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    if (sub_nket == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;
    if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) return;

    const double* w_cart = load_df3c_mo_folded_weight_serial_device(
        aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(sp.l, s_hi.l, s_lo.l);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cMoDeriv1SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(s_hi.l), gpu_ncart(s_lo.l),
        w_cart, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    scatter_df3c_d1_contracted_grad_atomic_device(
        atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], policy.acc6, d_grad);
}

// ---------------------------------------------------------------------------
// 5. Serial host/device 3c MO-space `d2` nuclear Hessian contraction
// ---------------------------------------------------------------------------
struct Df3cMoDeriv2SerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    const double* w_cart;
    double acc21[21];

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ Ix,
        const double* __restrict__ Iy,
        const double* __restrict__ Iz,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int ia = 0; ia < np; ++ia) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic) {
                    const double w = w_cart[(ia * n_hi + ib_c) * n_lo + ic];
                    if (w == 0.0) continue;
                    const GpuCcaComp cl = gpu_cca_component(meta.l_lo, ic);
                    double d21[21];
                    eval_df3c_d2_21_from_vrr_device(
                        cp, ch, cl, meta.s_k, meta.s_l,
                        c0, meta.step_c[c0], two_a[c0],
                        c1, meta.step_c[c1], two_a[c1],
                        Ix, Iy, Iz, d21);
                    for (int s = 0; s < 21; ++s) {
                        acc21[s] = std::fma(w, d21[s], acc21[s]);
                    }
                }
            }
        }
    }
};

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_deriv2_serial_device(
    const Df3cContractTask& task,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_U_sub,
    const double* __restrict__ d_C_ket_sub,
    std::size_t nbf,
    std::size_t sub_nket,
    std::size_t ncoords,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    if (sub_nket == 0 || ncoords == 0) return;
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;
    if (atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) return;

    const double* w_cart = load_df3c_mo_folded_weight_serial_device(
        aux_bf_base, sp, kp_entry.i, kp_entry.j, s_hi, s_lo,
        d_U_sub, d_C_ket_sub, nbf, sub_nket,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df3cRysMeta meta = make_df3c_rys_meta<2>(sp.l, s_hi.l, s_lo.l);
    DfRysSerialCtx<VrrCap, 16> ctx;
    Df3cMoDeriv2SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(s_hi.l), gpu_ncart(s_lo.l), w_cart, {}};
    for_each_df3c_rys_vrr_root_device<2>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    scatter_df3c_d2_contracted_hess_atomic_device(
        atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], ncoords, policy.acc21, d_hess);
}

// ---------------------------------------------------------------------------
// 6. Serial host/device 1-pass 3c `d1` 2-index MO transformation
// ---------------------------------------------------------------------------
template <int VrrCap = 392, int MaxObsDim = 21>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_mo_transform_deriv1_serial_device(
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
    const double* __restrict__ d_C_bra,
    std::size_t sub_nbra,
    const double* __restrict__ d_C_ket,
    std::size_t sub_nket,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ cart6,
    double* __restrict__ work0,
    double* __restrict__ work1,
    double* __restrict__ d_B_mo_deriv_out) noexcept
{
    if (sub_c0 >= sub_c1 || sub_naux == 0 || sub_nbra == 0 || sub_nket == 0) return;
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
    const std::size_t mo_pair_elems = sub_nbra * sub_nket;
    const std::size_t coord_plane_elems = sub_naux * mo_pair_elems;

    double t1[MaxObsDim * kDf3cMoSerialTileQ];
    double t2[MaxObsDim * kDf3cMoSerialTileQ];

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

            double* coord_dst = d_B_mo_deriv_out + (x - sub_c0) * coord_plane_elems;

            for (std::size_t q0 = 0;
                 q0 < sub_nket;
                 q0 += static_cast<std::size_t>(kDf3cMoSerialTileQ)) {
                const std::size_t rem_q = sub_nket - q0;
                const int q_cnt = static_cast<int>(
                    rem_q < static_cast<std::size_t>(kDf3cMoSerialTileQ)
                        ? rem_q
                        : static_cast<std::size_t>(kDf3cMoSerialTileQ));

                for (int a = 0; a < dim_p; ++a) {
                    const std::size_t P_rel = rel_bf_p + static_cast<std::size_t>(a);
                    const double* blk_a = blk + a * dim_hi * dim_lo;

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

                    double* dst_plane = coord_dst + P_rel * mo_pair_elems + q0;
                    for (std::size_t p = 0; p < sub_nbra; ++p) {
                        double out_q[kDf3cMoSerialTileQ]{};
                        for (int b = 0; b < dim_hi; ++b) {
                            const double cb =
                                d_C_bra[(bf_hi + static_cast<std::size_t>(b)) * sub_nbra + p];
                            for (int qt = 0; qt < q_cnt; ++qt) {
                                out_q[qt] =
                                    std::fma(cb, t1[b * kDf3cMoSerialTileQ + qt], out_q[qt]);
                            }
                        }
                        if (!same_obs) {
                            for (int c = 0; c < dim_lo; ++c) {
                                const double cb =
                                    d_C_bra[(bf_lo + static_cast<std::size_t>(c)) * sub_nbra + p];
                                for (int qt = 0; qt < q_cnt; ++qt) {
                                    out_q[qt] =
                                        std::fma(cb, t2[c * kDf3cMoSerialTileQ + qt], out_q[qt]);
                                }
                            }
                        }
                        double* dst_row = dst_plane + p * sub_nket;
                        for (int qt = 0; qt < q_cnt; ++qt) {
                            if (out_q[qt] != 0.0) {
                                gpu_atomic_add_f64(dst_row + qt, out_q[qt]);
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
