// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for `libaoint::gpu::contract_2body_deriv1*`:
//   - Density-weighted 1st-derivative energy screening factors matching
//     `libaoint::ShellBlockNorms::{energy_bra_bound, energy_quartet_factor}`
//   - Transposed 4-axis `W -> W_cart = prescale * (T^T W)` transformation of
//     the quartet energy weight tensor (1 Cartesian buffer)
//   - On-the-fly Direct Rys 1st-derivative contraction (`L_total <= 3` Tier-1
//     register routine + general host/device serial reference routine).

#pragma once

#include "core/ao_transform.cuh"
#include "core/device_tables.cuh"
#include "core/fock_types.cuh"
#include "core/quartet_deriv_plan.cuh"
#include "core/quartet_energy_weight.cuh"
#include "eri4c/eri4c_rys_core.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Serial transposed 4-axis transformation `W` (`[dim0..dim3]`) ->
// `W_cart = prescale * (T^T W)` (`[ncart0..ncart3]`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_quartet_4axis_transpose_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    int d0 = gpu_axis_output_dim(la, ma);
    int d1 = gpu_axis_output_dim(lb, mb);
    int d2 = gpu_axis_output_dim(lc, mc);
    int d3 = gpu_axis_output_dim(ld, md);

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    if (!(ld == 0 || md == GpuAxisMode::xl_cartesian ||
          (ld == 1 && md == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            ld, md, d0 * d1 * d2, 1, prescale, ftab, cur, nxt);
        d3 = gpu_ncart(ld);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(lc == 0 || mc == GpuAxisMode::xl_cartesian ||
          (lc == 1 && mc == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            lc, mc, d0 * d1, d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d2 = gpu_ncart(lc);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            lb, mb, d0, d2 * d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d1 = gpu_ncart(lb);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian))) {
        transform_xl_axis_transpose_serial_device(
            la, ma, 1, d1 * d2 * d3, scaled ? 1.0 : prescale, ftab, cur, nxt);
        d0 = gpu_ncart(la);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = d0 * d1 * d2 * d3;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// Exact upper bound on 1D VRR axis volume `(la_ext+1)*(lb_ext+1)*(lc_ext+1)*(ld_ext+1)`
// for `deriv_order == 1` where translational invariance always omits >= 1 shell center.
LIBAOINT_GPU_HOST_DEVICE constexpr int deriv1_max_vrr_vol(
    int la, int lb, int lc, int ld) noexcept
{
    int best = 1;
    const int l_arr[4] = {la, lb, lc, ld};
    for (int skip = 0; skip < 4; ++skip) {
        int vol = 1;
        for (int p = 0; p < 4; ++p) {
            vol *= (l_arr[p] + ((p == skip) ? 1 : 2));
        }
        if (vol > best) best = vol;
    }
    return best;
}

// Compile-time specialized 1-thread-per-quartet 4c 1st-derivative contraction
// (`1 <= La + Lb + Lc + Ld <= 4`, `kNCart4 <= 81`, `kVrrCap <= 54`, `kNRoots <= 3`).
// `s_vrr_thr` provides `3 * kVrrCap` doubles in on-chip shared memory (`>= kNCart4`),
// overlaying `w_buf1` during the 4-axis transpose and holding `Ix, Iy, Iz` during VRR.
// `s_w_opt` optionally provides `kNCart4` doubles in shared memory so `w_buf0` is
// also 100% on-chip (`0 B` local-memory stack).
template <int La, int Lb, int Lc, int Ld>
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_and_contract_deriv1_tier1_static_device(
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ s_vrr_thr,
    double* __restrict__ s_w_opt,
    double* __restrict__ grad_out) noexcept
{
    static_assert(La + Lb + Lc + Ld >= 1 && La + Lb + Lc + Ld <= 4,
                  "Tier-1 static deriv1 requires 1 <= L_total <= 4");
    constexpr int kNa = gpu_ncart(La);
    constexpr int kNb = gpu_ncart(Lb);
    constexpr int kNc = gpu_ncart(Lc);
    constexpr int kNd = gpu_ncart(Ld);
    constexpr int kNCart4 = kNa * kNb * kNc * kNd;
    constexpr int kNRoots = (La + Lb + Lc + Ld + 1) / 2 + 1;
    constexpr int kVrrCap = deriv1_max_vrr_vol(La, Lb, Lc, Ld);
    static_assert(3 * kVrrCap >= kNCart4, "Shared VRR slot overlays w_buf1");

    if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const int i = bp_entry.i;
    const int j = bp_entry.j;
    const int k = kp_entry.i;
    const int l = kp_entry.j;

    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];
    const GpuShellData sk = shells[k];
    const GpuShellData sl = shells[l];

    if (si.atom == sj.atom && si.atom == sk.atom && si.atom == sl.atom) {
        return;
    }

    double w_local[(kNCart4 + 3 * kVrrCap <= 188) ? 1 : kNCart4];
    double* w_buf0 = (s_w_opt != nullptr) ? s_w_opt : w_local;
    const double mult = gpu_canonical_multiplicity(i, j, k, l);
    const double w_l1 = build_quartet_energy_weights_serial_device(
        nbf,
        si.dim_out, sj.dim_out, sk.dim_out, sl.dim_out,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        mult, D_alpha, da_is_sym, D_beta, db_is_sym, j_scale, k_scale, w_buf0);
    if (!(w_l1 > 0.0)) return;

    const double* w_xform = transform_quartet_4axis_transpose_serial_device(
        La, Lb, Lc, Ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, w_buf0, s_vrr_thr);
    if (w_xform != w_buf0) {
        for (int m = 0; m < kNCart4; ++m) w_buf0[m] = w_xform[m];
    }
    const double* w_cart = w_buf0;

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    const int l_arr[4] = {La, Lb, Lc, Ld};
    const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
    if (plan.group_count <= 1 || plan.n_act_pos <= 0) return;

    const int la_ext = La + static_cast<int>(plan.ext_pos[0]);
    const int lb_ext = Lb + static_cast<int>(plan.ext_pos[1]);
    const int lc_ext = Lc + static_cast<int>(plan.ext_pos[2]);
    const int ld_ext = Ld + static_cast<int>(plan.ext_pos[3]);

    const int s_j = la_ext + 1;
    const int s_k = (lb_ext + 1) * s_j;
    const int s_l = (lc_ext + 1) * s_k;
    const int step_pos[4] = {1, s_j, s_k, s_l};

    double* Ix = s_vrr_thr;
    double* Iy = s_vrr_thr + kVrrCap;
    double* Iz = s_vrr_thr + 2 * kVrrCap;
    double t2_arr[2 * kNRoots];
    double prefW_arr[2 * kNRoots];
    double kept_acc[3][3]{};

    const Eri4cRysSerialCtx ctx{Ix, Iy, Iz, t2_arr, prefW_arr};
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

            Eri4cRysRecursion rec;
            Eri4cRysSlopes slopes;
            const int total_roots = fill_eri4c_rys_prim_quartet_device<Eri4cRysArith::kRsqrt>(
                bp, kp, kNRoots, rsh, tables, ctx, rec, slopes);
            for (int r = 0; r < total_roots; ++r) {
                build_eri4c_rys_axes_device(
                    ctx, r, {la_ext, lb_ext, lc_ext, ld_ext}, bp, kp, rec, slopes);

                int out_idx = 0;
                for (int ia = 0; ia < kNa; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(La, ia);
                    for (int ib_c = 0; ib_c < kNb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(Lb, ib_c);
                        const int ab_x = cb.lx * s_j + ca.lx;
                        const int ab_y = cb.ly * s_j + ca.ly;
                        const int ab_z = cb.lz * s_j + ca.lz;
                        for (int ic = 0; ic < kNc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(Lc, ic);
                            const int abc_x = cc.lx * s_k + ab_x;
                            const int abc_y = cc.ly * s_k + ab_y;
                            const int abc_z = cc.lz * s_k + ab_z;
                            for (int id = 0; id < kNd; ++id, ++out_idx) {
                                const double wv = w_cart[out_idx];
                                if (wv == 0.0) continue;

                                const GpuCcaComp cd = gpu_cca_component(Ld, id);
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

                                    kept_acc[slot][0] =
                                        std::fma(wv, (dx * iy0) * iz0, kept_acc[slot][0]);
                                    kept_acc[slot][1] =
                                        std::fma(wv, (ix0 * dy) * iz0, kept_acc[slot][1]);
                                    kept_acc[slot][2] =
                                        std::fma(wv, (ix0 * iy0) * dz, kept_acc[slot][2]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    finalize_and_scatter_quartet_deriv1_device(plan, kept_acc, natoms, grad_out);
}

}  // namespace libaoint::gpu::detail
