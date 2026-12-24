// SPDX-License-Identifier: Apache-2.0
//
// Host/device mathematical building blocks for whole-basis 3-centre 1-electron
// overlap (`ThreeCenterOverlapEngine`, `<P mu nu>`, `d0..d2`) direct contractions:
//   - `contract_overlap_3c_to_aux_serial_device`   (`d0`, `l <= 7`)
//   - `contract_overlap_3c_from_aux_serial_device` (`d0`, `l <= 7`)
//   - `contract_overlap_3c_deriv1_serial_device`   (`d1`, `l <= 6`)
//   - `contract_overlap_3c_deriv2_serial_device`   (`d2`, `l <= 5`)
//
// Exploits `<P mu nu> == <P nu mu>` over canonical orbital shell pairs `(i >= j)`
// and the separability `(T_p^T c_p)_a * (prescale * T_i^T W_obs T_j)_{b,c}` so
// 3D Cartesian intermediate tensors (`21 * 36^3` doubles) are never materialized.

#pragma once

#include "core/scatter_3c_deriv.cuh"
#include "overlap_3c/overlap_3c_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Folded canonical OBS shell-pair (`obs_i >= obs_j`) weight loader + 2-axis
// transpose transformation `[dim_i, dim_j]` -> `[ncart(li), ncart(lj)]`
// (`li, lj <= 7`). Returns nullptr if the transformed Cartesian tile is
// identically zero.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_ovlp3c_obs_pair_weight_serial_device(
    int obs_i,
    int obs_j,
    const GpuOneBodyShell& si,
    const GpuOneBodyShell& sj,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1) noexcept
{
    const int dim_i = si.dim_out;
    const int dim_j = sj.dim_out;
    const auto bf_i = static_cast<std::size_t>(si.bf_offset);
    const auto bf_j = static_cast<std::size_t>(sj.bf_offset);

    bool any_in = false;
    if (obs_i == obs_j) {
        for (int a = 0; a < dim_i; ++a) {
            for (int b = 0; b < dim_j; ++b) {
                const double v =
                    d_D[(bf_i + static_cast<std::size_t>(a)) * nbf +
                        (bf_j + static_cast<std::size_t>(b))];
                w_buf0[a * dim_j + b] = v;
                if (v != 0.0) any_in = true;
            }
        }
    } else {
        for (int a = 0; a < dim_i; ++a) {
            const std::size_t mu = bf_i + static_cast<std::size_t>(a);
            for (int b = 0; b < dim_j; ++b) {
                const std::size_t nu = bf_j + static_cast<std::size_t>(b);
                const double v = d_D[mu * nbf + nu] + d_D[nu * nbf + mu];
                w_buf0[a * dim_j + b] = v;
                if (v != 0.0) any_in = true;
            }
        }
    }
    if (!any_in) return nullptr;

    const double* w_cart = transform_2axis_weight_transpose_serial_device(
        si.l, sj.l,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        prescale, ftab, w_buf0, w_buf1);

    const int ncart_ij = gpu_ncart(si.l) * gpu_ncart(sj.l);
    for (int k = 0; k < ncart_ij; ++k) {
        if (w_cart[k] != 0.0) return w_cart;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// 1-axis auxiliary shell vector loader + transpose transformation
// `[dim_p]` -> `[ncart(lp)]` (`lp <= 7`, `c_buf1` receives transformed vector).
// Returns nullptr if identically zero.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* load_ovlp3c_aux_weight_serial_device(
    const GpuOneBodyShell& sp,
    const double* __restrict__ d_c_aux,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ c_buf0,
    double* __restrict__ c_buf1) noexcept
{
    const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
    bool any_in = false;
    for (int a = 0; a < sp.dim_out; ++a) {
        const double v = d_c_aux[bf_p + static_cast<std::size_t>(a)];
        c_buf0[a] = v;
        if (v != 0.0) any_in = true;
    }
    if (!any_in) return nullptr;

    transform_xl_axis_transpose_serial_device(
        sp.l, static_cast<GpuAxisMode>(sp.axis_mode),
        1, 1, scale, ftab, c_buf0, c_buf1);

    const int np = gpu_ncart(sp.l);
    for (int k = 0; k < np; ++k) {
        if (c_buf1[k] != 0.0) return c_buf1;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Named contraction policies for `for_each_overlap_3c_prim_1d_device`
// ---------------------------------------------------------------------------
struct Ovlp3cToAuxSerialPolicy {
    int la, lb, lc;
    int na, nb, nc;
    int si_raw, sj_raw;
    const double* __restrict__ w_cart;
    double* __restrict__ u_cart;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double /*two_aX*/,
        double /*two_aY*/) noexcept
    {
        for (int ib_c = 0; ib_c < nb; ++ib_c) {
            const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
            for (int ic_c = 0; ic_c < nc; ++ic_c) {
                const double w = w_cart[ib_c * nc + ic_c];
                if (w == 0.0) continue;
                const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                const int base_x = cb_c.lx * sj_raw + cc_c.lx;
                const int base_y = cb_c.ly * sj_raw + cc_c.ly;
                const int base_z = cb_c.lz * sj_raw + cc_c.lz;
                for (int ia_c = 0; ia_c < na; ++ia_c) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
                    const double val =
                        s_x[ca_c.lx * si_raw + base_x] *
                        s_y[ca_c.ly * si_raw + base_y] *
                        s_z[ca_c.lz * si_raw + base_z];
                    u_cart[ia_c] = std::fma(w, val, u_cart[ia_c]);
                }
            }
        }
    }
};

struct Ovlp3cFromAuxSerialPolicy {
    int la, lb, lc;
    int na, nb, nc;
    int si_raw, sj_raw;
    const double* __restrict__ c_cart;
    double* __restrict__ v_buf0;

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double /*two_aX*/,
        double /*two_aY*/) noexcept
    {
        for (int ia_c = 0; ia_c < na; ++ia_c) {
            const double ca_w = c_cart[ia_c];
            if (ca_w == 0.0) continue;
            const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
            const int ax_off = ca_c.lx * si_raw;
            const int ay_off = ca_c.ly * si_raw;
            const int az_off = ca_c.lz * si_raw;
            for (int ib_c = 0; ib_c < nb; ++ib_c) {
                const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                const int bx_off = ax_off + cb_c.lx * sj_raw;
                const int by_off = ay_off + cb_c.ly * sj_raw;
                const int bz_off = az_off + cb_c.lz * sj_raw;
                for (int ic_c = 0; ic_c < nc; ++ic_c) {
                    const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                    const double val =
                        s_x[bx_off + cc_c.lx] *
                        s_y[by_off + cc_c.ly] *
                        s_z[bz_off + cc_c.lz];
                    v_buf0[ib_c * nc + ic_c] =
                        std::fma(ca_w, val, v_buf0[ib_c * nc + ic_c]);
                }
            }
        }
    }
};

template <int DerivOrder>
struct Ovlp3cDerivSerialPolicy {
    static constexpr int kNAct = (DerivOrder == 1) ? 6 : 21;
    int la, lb, lc;
    int na, nb, nc;
    int si_raw, sj_raw;
    int X, stepX, Y, stepY;
    const double* __restrict__ c_cart;
    const double* __restrict__ w_cart;
    double (&acc)[kNAct];

    LIBAOINT_GPU_HOST_DEVICE inline void operator()(
        const double* __restrict__ s_x,
        const double* __restrict__ s_y,
        const double* __restrict__ s_z,
        double two_aX,
        double two_aY) noexcept
    {
        for (int ia_c = 0; ia_c < na; ++ia_c) {
            const double ca_w = c_cart[ia_c];
            if (ca_w == 0.0) continue;
            const GpuCcaComp ca_c = gpu_cca_component(la, ia_c);
            for (int ib_c = 0; ib_c < nb; ++ib_c) {
                const GpuCcaComp cb_c = gpu_cca_component(lb, ib_c);
                for (int ic_c = 0; ic_c < nc; ++ic_c) {
                    const double w = ca_w * w_cart[ib_c * nc + ic_c];
                    if (w == 0.0) continue;
                    const GpuCcaComp cc_c = gpu_cca_component(lc, ic_c);
                    double d_loc[kNAct];
                    if constexpr (DerivOrder == 1) {
                        eval_ovlp3c_d1_6_from_1d_device(
                            ca_c, cb_c, cc_c, si_raw, sj_raw,
                            X, stepX, two_aX, Y, stepY, two_aY,
                            s_x, s_y, s_z, d_loc);
                    } else {
                        eval_ovlp3c_d2_21_from_1d_device(
                            ca_c, cb_c, cc_c, si_raw, sj_raw,
                            X, stepX, two_aX, Y, stepY, two_aY,
                            s_x, s_y, s_z, d_loc);
                    }
                    for (int s = 0; s < kNAct; ++s) {
                        acc[s] = std::fma(w, d_loc[s], acc[s]);
                    }
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 1. `d0` projection `s_P += sum_{mu in i, nu in j} <P mu nu> W_{mu,nu}`
//    Serial host/device evaluator (`lp, li, lj <= 7`).
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_to_aux_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_s_aux) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const double* w_cart = load_ovlp3c_obs_pair_weight_serial_device(
        task.obs_i, task.obs_j, sb, sc, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);
    if (w_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int sj_raw = lc + 1;
    const int si_raw = (lb + 1) * sj_raw;

    double u_cart[36];
    double u_out[36];
    for (int ia = 0; ia < na; ++ia) u_cart[ia] = 0.0;

    double s_1d[3][Cap1D];
    Ovlp3cToAuxSerialPolicy policy{la, lb, lc, na, nb, nc, si_raw, sj_raw, w_cart, u_cart};
    for_each_overlap_3c_prim_1d_device<Ovlp3cSerialExec, Cap1D>(
        0, sa, aux_prims, sb, obs_prims, sc, obs_prims,
        la, lb, lc, 0, 1, s_1d, policy);

    transform_xl_axis_serial_device(
        la, static_cast<GpuAxisMode>(sa.axis_mode),
        1, 1, 1.0, *tables.fused_xform, u_cart, u_out);

    const auto bf_p = static_cast<std::size_t>(sa.bf_offset);
    for (int a = 0; a < sa.dim_out; ++a) {
        gpu_atomic_add_f64(d_s_aux + bf_p + static_cast<std::size_t>(a), u_out[a]);
    }
}

// ---------------------------------------------------------------------------
// 2. `d0` matrix assembly `V_{mu,nu} += sum_{P in p} c_P <P mu nu>`
//    Serial host/device evaluator (`lp, li, lj <= 7`).
// ---------------------------------------------------------------------------
template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_from_aux_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ v_buf0,
    double* __restrict__ v_buf1,
    double* __restrict__ d_V_out) noexcept
{
    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    double c_buf0[36];
    double c_buf1[36];
    const double* c_cart = load_ovlp3c_aux_weight_serial_device(
        sa, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    if (c_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int ncart_obs = nb * nc;
    for (int bc = 0; bc < ncart_obs; ++bc) v_buf0[bc] = 0.0;

    const int sj_raw = lc + 1;
    const int si_raw = (lb + 1) * sj_raw;

    double s_1d[3][Cap1D];
    Ovlp3cFromAuxSerialPolicy policy{la, lb, lc, na, nb, nc, si_raw, sj_raw, c_cart, v_buf0};
    for_each_overlap_3c_prim_1d_device<Ovlp3cSerialExec, Cap1D>(
        0, sa, aux_prims, sb, obs_prims, sc, obs_prims,
        la, lb, lc, 0, 1, s_1d, policy);

    const double* v_blk = transform_2c_axes_serial_device(
        lb, lc,
        static_cast<GpuAxisMode>(sb.axis_mode),
        static_cast<GpuAxisMode>(sc.axis_mode),
        prescale, *tables.fused_xform, v_buf0, v_buf1);

    const int dim_b = sb.dim_out;
    const int dim_c = sc.dim_out;
    const auto bf_b = static_cast<std::size_t>(sb.bf_offset);
    const auto bf_c = static_cast<std::size_t>(sc.bf_offset);
    const bool same_obs = (task.obs_i == task.obs_j);

    for (int a = 0; a < dim_b; ++a) {
        const std::size_t mu = bf_b + static_cast<std::size_t>(a);
        for (int b = 0; b < dim_c; ++b) {
            const std::size_t nu = bf_c + static_cast<std::size_t>(b);
            const double val = v_blk[a * dim_c + b];
            gpu_atomic_add_f64(d_V_out + mu * nbf + nu, val);
            if (!same_obs) {
                gpu_atomic_add_f64(d_V_out + nu * nbf + mu, val);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3 & 4. Unified `d1` gradient (`lp,li,lj <= 6`) & `d2` Hessian (`lp,li,lj <= 5`)
//        serial evaluators
// ---------------------------------------------------------------------------
template <int DerivOrder, int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_deriv_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_out) noexcept
{
    static_assert(DerivOrder == 1 || DerivOrder == 2, "DerivOrder must be 1 or 2");
    constexpr int kMaxAuxCart = (DerivOrder == 1) ? 28 : 21;
    constexpr int kNAct = (DerivOrder == 1) ? 6 : 21;

    const GpuOneBodyShell sa = aux_shells[task.aux_sh];
    const GpuOneBodyShell sb = obs_shells[task.obs_i];
    const GpuOneBodyShell sc = obs_shells[task.obs_j];
    if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) return;

    const int atoms_c[3] = {sa.atom, sb.atom, sc.atom};
    if ((atoms_c[0] < 0 && atoms_c[1] < 0 && atoms_c[2] < 0) ||
        (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2])) {
        return;
    }

    double c_buf0[kMaxAuxCart];
    double c_buf1[kMaxAuxCart];
    const double* c_cart = load_ovlp3c_aux_weight_serial_device(
        sa, d_c_aux, 1.0, *tables.fused_xform, c_buf0, c_buf1);
    if (c_cart == nullptr) return;

    const double* w_cart = load_ovlp3c_obs_pair_weight_serial_device(
        task.obs_i, task.obs_j, sb, sc, d_D, nbf,
        prescale, *tables.fused_xform, w_buf0, w_buf1);
    if (w_cart == nullptr) return;

    const int la = sa.l;
    const int lb = sb.l;
    const int lc = sc.l;
    int Z = 0, X = 1, Y = 2;
    choose_ovlp3c_omitted_center_device(la, lb, lc, Z, X, Y);

    const int imax = la + (Z != 0 ? DerivOrder : 0);
    const int jmax = lb + (Z != 1 ? DerivOrder : 0);
    const int kmax = lc + (Z != 2 ? DerivOrder : 0);
    const int sj_raw = kmax + 1;
    const int si_raw = (jmax + 1) * sj_raw;
    const int steps[3] = {si_raw, sj_raw, 1};

    double s_1d[3][Cap1D];
    double acc[kNAct]{};
    Ovlp3cDerivSerialPolicy<DerivOrder> policy{
        la, lb, lc, gpu_ncart(la), gpu_ncart(lb), gpu_ncart(lc),
        si_raw, sj_raw, X, steps[X], Y, steps[Y], c_cart, w_cart, acc};
    for_each_overlap_3c_prim_1d_device<Ovlp3cSerialExec, Cap1D>(
        DerivOrder, sa, aux_prims, sb, obs_prims, sc, obs_prims,
        imax, jmax, kmax, X, Y, s_1d, policy);

    if constexpr (DerivOrder == 1) {
        (void)ncoords;
        scatter_df3c_d1_contracted_grad_atomic_device(
            atoms_c[X], atoms_c[Y], atoms_c[Z], acc, d_out);
    } else {
        scatter_df3c_d2_contracted_hess_atomic_device(
            atoms_c[X], atoms_c[Y], atoms_c[Z], ncoords, acc, d_out);
    }
}

template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_deriv1_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_grad) noexcept
{
    contract_overlap_3c_deriv_serial_device<1, Cap1D>(
        task, aux_shells, aux_prims, obs_shells, obs_prims,
        d_c_aux, d_D, nbf, 0u, prescale, tables, w_buf0, w_buf1, d_grad);
}

template <int Cap1D = 512>
LIBAOINT_GPU_HOST_DEVICE inline void contract_overlap_3c_deriv2_serial_device(
    const Overlap3cContractTask& task,
    const GpuOneBodyShell* __restrict__ aux_shells,
    const GpuOneBodyPrim* __restrict__ aux_prims,
    const GpuOneBodyShell* __restrict__ obs_shells,
    const GpuOneBodyPrim* __restrict__ obs_prims,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ w_buf0,
    double* __restrict__ w_buf1,
    double* __restrict__ d_hess) noexcept
{
    contract_overlap_3c_deriv_serial_device<2, Cap1D>(
        task, aux_shells, aux_prims, obs_shells, obs_prims,
        d_c_aux, d_D, nbf, ncoords, prescale, tables, w_buf0, w_buf1, d_hess);
}

}  // namespace libaoint::gpu::detail
