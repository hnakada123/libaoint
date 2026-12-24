// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for 3-centre Density-Fitting (`BraKet::xs_xx`
// and `BraKet::xx_xs`) direct density-matrix and auxiliary-vector contractions:
//   - `d1` nuclear gradient contraction `sum_{P,mu,nu} c_P D_{mu,nu} (P | mu nu)^[1]`
//     (`l_aux <= 6, l_obs <= 5`, 6 active register scalars via translational invariance)
//   - `d2` nuclear Hessian contraction `sum_{P,mu,nu} c_P D_{mu,nu} (P | mu nu)^[2]`
//     (`l_aux <= 5, l_obs <= 4`, 21 active register scalars via translational invariance)
//
// Exploits the separability `(T_P^T c_P)_a * (prescale * T_hi^T W_obs T_lo)_{b,c}`
// to eliminate 3D Cartesian intermediate tensors completely.

#pragma once

#include "core/scatter_3c_deriv.cuh"
#include "df/df_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Folded canonical OBS shell-pair (`i >= j`) weight loader + 2-axis transpose
// transformation `[dim_hi, dim_lo]` -> `[n_hi, n_lo]`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_obs_pair_folded_weight_serial_device(
    int sh_hi,
    int sh_lo,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_hi = s_hi.dim_out;
    const int dim_lo = s_lo.dim_out;
    const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
    const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);

    if (sh_hi == sh_lo) {
        for (int a = 0; a < dim_hi; ++a) {
            for (int b = 0; b < dim_lo; ++b) {
                w_buf0[a * dim_lo + b] =
                    d_D[(bf_hi + static_cast<std::size_t>(a)) * nbf +
                        (bf_lo + static_cast<std::size_t>(b))];
            }
        }
    } else {
        for (int a = 0; a < dim_hi; ++a) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_lo; ++b) {
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                w_buf0[a * dim_lo + b] = d_D[mu * nbf + nu] + d_D[nu * nbf + mu];
            }
        }
    }

    return transform_2axis_weight_transpose_serial_device(
        s_hi.l, s_lo.l,
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, ftab, w_buf0, w_buf1);
}

// ---------------------------------------------------------------------------
// 1-axis auxiliary shell vector loader + transpose transformation
// `[dim_p]` -> `[ncart(lp)]` (`c_buf1` always receives the transformed vector).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_aux_shell_weight_cart_serial_device(
    const GpuAuxShellEntry& sp,
    const double* __restrict__ d_c_aux,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ c_buf0,
    double* __restrict__ c_buf1) noexcept
{
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    for (int a = 0; a < sp.dim_out; ++a) {
        c_buf0[a] = d_c_aux[bf_p + static_cast<std::size_t>(a)];
    }
    transform_xl_axis_transpose_serial_device(
        sp.l, static_cast<GpuAxisMode>(sp.axis_mode),
        1, 1, scale, ftab, c_buf0, c_buf1);
    return c_buf1;
}


// ---------------------------------------------------------------------------
// Serial host/device 3c DF `d1` & `d2` contractions (`l_aux <= 6/5, l_obs <= 5/4`)
// ---------------------------------------------------------------------------
struct Df3cContractD1SerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    const double* c_cart;
    const double* w_obs_cart;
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
            const double ca = c_cart[ia];
            if (ca == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic) {
                    const double w = ca * w_obs_cart[ib_c * n_lo + ic];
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

struct Df3cContractD2SerialPolicy {
    Df3cRysMeta meta;
    int np;
    int n_hi;
    int n_lo;
    const double* c_cart;
    const double* w_obs_cart;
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
            const double ca = c_cart[ia];
            if (ca == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            for (int ib_c = 0; ib_c < n_hi; ++ib_c) {
                const GpuCcaComp ch = gpu_cca_component(meta.l_hi, ib_c);
                for (int ic = 0; ic < n_lo; ++ic) {
                    const double w = ca * w_obs_cart[ib_c * n_lo + ic];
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
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_d1_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    double c_buf0[28];
    double c_buf1[28];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    const double* w_obs_cart = load_obs_pair_folded_weight_serial_device(
        kp_entry.i, kp_entry.j, s_hi, s_lo, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df3cRysMeta meta = make_df3c_rys_meta<1>(sp.l, s_hi.l, s_lo.l);
    DfRysSerialCtx<VrrCap, 18> ctx;
    Df3cContractD1SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(s_hi.l), gpu_ncart(s_lo.l),
        c_cart, w_obs_cart, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    for_each_df3c_rys_vrr_root_device<1>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    scatter_df3c_d1_contracted_grad_atomic_device(
        atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], policy.acc6, d_grad);
}

template <int VrrCap = 392>
LIBAOINT_GPU_HOST_DEVICE inline void contract_3c_d2_serial_device(
    const Df3cContractTask& task,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
    const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
    if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData s_hi = obs_shells[kp_entry.i];
    const GpuShellData s_lo = obs_shells[kp_entry.j];
    const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
    if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) return;

    double c_buf0[21];
    double c_buf1[21];
    const double* c_cart = load_aux_shell_weight_cart_serial_device(
        sp, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    const double* w_obs_cart = load_obs_pair_folded_weight_serial_device(
        kp_entry.i, kp_entry.j, s_hi, s_lo, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);

    const Df3cRysMeta meta = make_df3c_rys_meta<2>(sp.l, s_hi.l, s_lo.l);
    DfRysSerialCtx<VrrCap, 16> ctx;
    Df3cContractD2SerialPolicy policy{
        meta, gpu_ncart(sp.l), gpu_ncart(s_hi.l), gpu_ncart(s_lo.l),
        c_cart, w_obs_cart, {}};
    for_each_df3c_rys_vrr_root_device<2>(
        sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

    scatter_df3c_d2_contracted_hess_atomic_device(
        atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], ncoords, policy.acc21, d_hess);
}

}  // namespace libaoint::gpu::detail
