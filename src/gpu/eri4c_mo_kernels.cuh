// SPDX-License-Identifier: Apache-2.0
//
// Host/device kernel building blocks for Phase 18 4-centre GPU drivers:
//   - `libaoint::gpu::compute4c_block` (`BraKet::xx_xx`, `deriv_order` in `{0, 1, 2}`:
//       `nsets = 1` for `d0` `l <= 6`, `nsets = 12` for `d1` `l <= 5`,
//       `nsets = 78` for `d2` `l <= 4`, single- and dual-basis `(bra_basis, ket_basis)`,
//       4-way overlap mirror scatter with translational-invariance slot-3 recovery)
//   - `libaoint::gpu::contract_4c_half_transform*` and
//     `libaoint::gpu::contract_4c_mo_transform*` (`O(N^5)` bounded-VRAM 4-stage
//       Yoshimine quarter-transformation pipeline exploiting 4-fold AO symmetry
//       `(i >= j, k >= l)`).

#pragma once

#include "device_tables.cuh"
#include "fock_kernels.cuh"
#include "fock_types.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Lexicographic upper-triangle index helpers (`0 <= p, q < N`)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline constexpr int eri4c_tri_index(int n, int p, int q) noexcept
{
    const int lo = (p <= q) ? p : q;
    const int hi = (p <= q) ? q : p;
    return lo * (2 * n - lo + 1) / 2 + (hi - lo);
}

// ---------------------------------------------------------------------------
// Task & batch descriptors
// ---------------------------------------------------------------------------
struct Eri4cBlockTask {
    int bra_pair_idx = 0;                 // index into `bra_cache.d_shell_pairs` (`i_hi >= i_lo`)
    int ket_pair_idx = 0;                 // index into `ket_cache.d_shell_pairs` (`k_hi >= k_lo`)
    int n_dests = 0;                      // 1..4 disjoint slice destinations in chunk `d_out`
    int r1[4]{0, 0, 0, 0};                // slice offset along axis 1 (`[0, n1_chunk)`)
    int r2[4]{0, 0, 0, 0};                // slice offset along axis 2 (`[0, n2)`)
    int r3[4]{0, 0, 0, 0};                // slice offset along axis 3 (`[0, n3)`)
    int r4[4]{0, 0, 0, 0};                // slice offset along axis 4 (`[0, n4)`)
    std::uint8_t orient[4]{0, 0, 0, 0};   // bit 0: swap_bra (s1 < s2), bit 1: swap_ket (s3 < s4)
};

struct Eri4cQuarter1Task {
    int bra_pair_idx = 0;                 // index into `basis_cache.d_shell_pairs` (`i >= j`)
    int ket_pair_idx = 0;                 // index into `basis_cache.d_shell_pairs` (`k >= l`)
    int ab_base = 0;                      // row offset in `[0, M_B)` for this bra shell pair
    int pad = 0;
};

struct Eri4cBraBatchMeta {
    int sh_i = 0;                         // canonical `sh_i >= sh_j`
    int sh_j = 0;
    int off_i = 0;                        // full-basis AO offset of `sh_i`
    int off_j = 0;                        // full-basis AO offset of `sh_j`
    int dim_i = 0;
    int dim_j = 0;
    int ab_base = 0;                      // offset in `[0, M_B)`
    int sub_off_i = -1;                   // slice offset if `sh_i` in `[bra_sh_begin, bra_sh_end)`
    int sub_off_j = -1;                   // slice offset if `sh_j` in `[bra_sh_begin, bra_sh_end)`
    int pad = 0;
};

// ---------------------------------------------------------------------------
// Serial 4-axis `xl_cartesian` -> `GpuAxisMode` transformation with `prescale`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_4c_4axis_scaled_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4] = {
        gpu_ncart(la),
        gpu_ncart(lb),
        gpu_ncart(lc),
        gpu_ncart(ld),
    };

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        transform_xl_axis_serial_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2] * dims[3];
        for (int idx = 0; idx < tot; ++idx) {
            cur[idx] *= prescale;
        }
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Scatter helpers for `compute4c_block` (`d0`: 1 set, `d1`: 9 -> 12 sets,
// `d2`: 45 -> 78 sets) for a single canonical element `elem_idx` (`a, b, c, d`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void scatter_4c_elem_d0_device(
    const Eri4cBlockTask& task,
    int a, int b, int c, int d,
    double val,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out) noexcept
{
    for (int m = 0; m < task.n_dests; ++m) {
        const bool swap_bra = (task.orient[m] & 1u) != 0u;
        const bool swap_ket = (task.orient[m] & 2u) != 0u;
        const auto i1 = static_cast<std::size_t>(task.r1[m] + (swap_bra ? b : a));
        const auto i2 = static_cast<std::size_t>(task.r2[m] + (swap_bra ? a : b));
        const auto i3 = static_cast<std::size_t>(task.r3[m] + (swap_ket ? d : c));
        const auto i4 = static_cast<std::size_t>(task.r4[m] + (swap_ket ? c : d));
        const std::size_t dst_off = ((i1 * n2 + i2) * n3 + i3) * n4 + i4;
        d_out[dst_off] = val;
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_4c_elem_d1_device(
    const Eri4cBlockTask& task,
    int a, int b, int c, int d,
    int elem_idx,
    int set_stride,
    const double* __restrict__ kept9,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ d_out) noexcept
{
    double v_can[4][3];
    for (int ax = 0; ax < 3; ++ax) {
        const double v0 = kept9[(0 + ax) * set_stride + elem_idx];
        const double v1 = kept9[(3 + ax) * set_stride + elem_idx];
        const double v2 = kept9[(6 + ax) * set_stride + elem_idx];
        v_can[0][ax] = v0;
        v_can[1][ax] = v1;
        v_can[2][ax] = v2;
        v_can[3][ax] = -(v0 + v1 + v2);
    }

    for (int m = 0; m < task.n_dests; ++m) {
        const bool swap_bra = (task.orient[m] & 1u) != 0u;
        const bool swap_ket = (task.orient[m] & 2u) != 0u;
        const int slot_map[4] = {
            swap_bra ? 1 : 0,
            swap_bra ? 0 : 1,
            swap_ket ? 3 : 2,
            swap_ket ? 2 : 3,
        };
        const auto i1 = static_cast<std::size_t>(task.r1[m] + (swap_bra ? b : a));
        const auto i2 = static_cast<std::size_t>(task.r2[m] + (swap_bra ? a : b));
        const auto i3 = static_cast<std::size_t>(task.r3[m] + (swap_ket ? d : c));
        const auto i4 = static_cast<std::size_t>(task.r4[m] + (swap_ket ? c : d));
        const std::size_t dst_off = ((i1 * n2 + i2) * n3 + i3) * n4 + i4;

        for (int pos_dst = 0; pos_dst < 4; ++pos_dst) {
            const int pos_can = slot_map[pos_dst];
            for (int ax = 0; ax < 3; ++ax) {
                const auto set = static_cast<std::size_t>(3 * pos_dst + ax);
                d_out[set * chunk_vol + dst_off] = v_can[pos_can][ax];
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void scatter_4c_elem_d2_device(
    const Eri4cBlockTask& task,
    int a, int b, int c, int d,
    int elem_idx,
    int set_stride,
    const double* __restrict__ kept45,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ d_out) noexcept
{
    double dst_off_arr[4];
    int slot_map_arr[4][4];
    std::size_t dst_offs[4]{0, 0, 0, 0};
    (void)dst_off_arr;

    for (int m = 0; m < task.n_dests; ++m) {
        const bool swap_bra = (task.orient[m] & 1u) != 0u;
        const bool swap_ket = (task.orient[m] & 2u) != 0u;
        slot_map_arr[m][0] = swap_bra ? 1 : 0;
        slot_map_arr[m][1] = swap_bra ? 0 : 1;
        slot_map_arr[m][2] = swap_ket ? 3 : 2;
        slot_map_arr[m][3] = swap_ket ? 2 : 3;
        const auto i1 = static_cast<std::size_t>(task.r1[m] + (swap_bra ? b : a));
        const auto i2 = static_cast<std::size_t>(task.r2[m] + (swap_bra ? a : b));
        const auto i3 = static_cast<std::size_t>(task.r3[m] + (swap_ket ? d : c));
        const auto i4 = static_cast<std::size_t>(task.r4[m] + (swap_ket ? c : d));
        dst_offs[m] = ((i1 * n2 + i2) * n3 + i3) * n4 + i4;
    }

    for (int p_can = 0; p_can < 12; ++p_can) {
        for (int q_can = p_can; q_can < 12; ++q_can) {
            double val_can = 0.0;
            if (q_can < 9) {
                const int k_idx = eri4c_tri_index(9, p_can, q_can);
                val_can = kept45[k_idx * set_stride + elem_idx];
            } else if (p_can < 9) {
                const int beta = q_can - 9;
                const double g0 = kept45[eri4c_tri_index(9, p_can, 0 + beta) * set_stride + elem_idx];
                const double g1 = kept45[eri4c_tri_index(9, p_can, 3 + beta) * set_stride + elem_idx];
                const double g2 = kept45[eri4c_tri_index(9, p_can, 6 + beta) * set_stride + elem_idx];
                val_can = -(g0 + g1 + g2);
            } else {
                const int alpha = p_can - 9;
                const int beta = q_can - 9;
                double sum = 0.0;
                for (int c1 = 0; c1 < 3; ++c1) {
                    const int u = 3 * c1 + alpha;
                    for (int c2 = 0; c2 < 3; ++c2) {
                        const int v = 3 * c2 + beta;
                        sum += kept45[eri4c_tri_index(9, u, v) * set_stride + elem_idx];
                    }
                }
                val_can = sum;
            }

            const int pos_p = p_can / 3;
            const int ax_p = p_can % 3;
            const int pos_q = q_can / 3;
            const int ax_q = q_can % 3;
            for (int m = 0; m < task.n_dests; ++m) {
                const int p_dst = 3 * slot_map_arr[m][pos_p] + ax_p;
                const int q_dst = 3 * slot_map_arr[m][pos_q] + ax_q;
                const auto set = static_cast<std::size_t>(eri4c_tri_index(12, p_dst, q_dst));
                d_out[set * chunk_vol + dst_offs[m]] = val_can;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1D first & second derivative evaluators on extended Rys VRR axis buffer
// (`slots 0, 1, 2` differentiated; slot 3 omitted by translational invariance)
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_4c_1d_kept3_d1_device(
    const double* __restrict__ I_ax,
    int base_idx,
    const int step[3],
    const int pw[3],
    const double two_a[3],
    double (&d1_out)[3]) noexcept
{
    for (int pos = 0; pos < 3; ++pos) {
        const int st = step[pos];
        const int p = pw[pos];
        double v = two_a[pos] * I_ax[base_idx + st];
        if (p > 0) v -= static_cast<double>(p) * I_ax[base_idx - st];
        d1_out[pos] = v;
    }
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_FORCEINLINE void eval_4c_1d_kept3_d1_d2_device(
    const double* __restrict__ I_ax,
    int base_idx,
    const int step[3],
    const int pw[3],
    const double two_a[3],
    double (&d1_out)[3],
    double (&d2_out)[3][3]) noexcept
{
    const double i0 = I_ax[base_idx];
    for (int pos = 0; pos < 3; ++pos) {
        const int st = step[pos];
        const int p = pw[pos];
        const double ta = two_a[pos];

        double v1 = ta * I_ax[base_idx + st];
        if (p > 0) v1 -= static_cast<double>(p) * I_ax[base_idx - st];
        d1_out[pos] = v1;

        double v2 = (ta * ta) * I_ax[base_idx + 2 * st] -
                    (ta * static_cast<double>(2 * p + 1)) * i0;
        if (p >= 2) {
            v2 += static_cast<double>(p * (p - 1)) * I_ax[base_idx - 2 * st];
        }
        d2_out[pos][pos] = v2;
    }

    for (int c1 = 0; c1 < 3; ++c1) {
        const int s1 = step[c1];
        const int p1 = pw[c1];
        const double ta1 = two_a[c1];
        for (int c2 = c1 + 1; c2 < 3; ++c2) {
            const int s2 = step[c2];
            const int p2 = pw[c2];
            const double ta2 = two_a[c2];

            double cross = (ta1 * ta2) * I_ax[base_idx + s1 + s2];
            if (p2 > 0) {
                cross -= (ta1 * static_cast<double>(p2)) * I_ax[base_idx + s1 - s2];
            }
            if (p1 > 0) {
                cross -= (static_cast<double>(p1) * ta2) * I_ax[base_idx - s1 + s2];
            }
            if (p1 > 0 && p2 > 0) {
                cross += static_cast<double>(p1 * p2) * I_ax[base_idx - s1 - s2];
            }
            d2_out[c1][c2] = cross;
            d2_out[c2][c1] = cross;
        }
    }
}

// ---------------------------------------------------------------------------
// Serial host/device Tier-1 / reference evaluators for `compute4c_block`
// (`d0`, `d1`, `d2`).
//   - `d0`: `cart_buf` size `>= ncart4`, `xform_buf` size `>= ncart4`
//   - `d1`: `cart_buf` size `>= 9 * ncart4`, `xform_buf` size `>= ncart4`
//   - `d2`: `cart_buf` size `>= 45 * ncart4`, `xform_buf` size `>= ncart4`
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void evaluate_4c_block_d0_serial_device(
    const Eri4cBlockTask& task,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ cart_buf,
    double* __restrict__ xform_buf,
    double* __restrict__ vrr_buf,
    double* __restrict__ d_out) noexcept
{
    const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
    const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
    const GpuShellData si = bra_shells[bp_entry.i];
    const GpuShellData sj = bra_shells[bp_entry.j];
    const GpuShellData sk = ket_shells[kp_entry.i];
    const GpuShellData sl = ket_shells[kp_entry.j];

    const int la = si.l;
    const int lb = sj.l;
    const int lc = sk.l;
    const int ld = sl.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncart4 = na * nb * nc * nd;
    const int nroots = (la + lb + lc + ld) / 2 + 1;

    for (int idx = 0; idx < ncart4; ++idx) cart_buf[idx] = 0.0;

    const int s_b = la + 1;
    const int s_c = (lb + 1) * s_b;
    const int s_d = (lc + 1) * s_c;
    const int prod_l1 = (ld + 1) * s_d;
    double* Ix = vrr_buf;
    double* Iy = vrr_buf + prod_l1;
    double* Iz = vrr_buf + 2 * prod_l1;

    double t2_arr[2 * kGpuRysNMax];
    double prefW_arr[2 * kGpuRysNMax];

    const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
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
                    la, lb, lc, ld, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    la, lb, lc, ld, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    la, lb, lc, ld, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(la, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        const int bx = cb.lx * s_b + ca.lx;
                        const int by = cb.ly * s_b + ca.ly;
                        const int bz = cb.lz * s_b + ca.lz;
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(lc, ic);
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const GpuCcaComp cd = gpu_cca_component(ld, id);
                                const double vx = Ix[cd.lx * s_d + cc.lx * s_c + bx];
                                const double vy = Iy[cd.ly * s_d + cc.ly * s_c + by];
                                const double vz = Iz[cd.lz * s_d + cc.lz * s_c + bz];
                                cart_buf[out_idx] = std::fma(vx * vy, vz, cart_buf[out_idx]);
                            }
                        }
                    }
                }
            }
        }
    }

    const double* eri_out = transform_4c_4axis_scaled_serial_device(
        la, lb, lc, ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, cart_buf, xform_buf);

    int elem_idx = 0;
    for (int a = 0; a < si.dim_out; ++a) {
        for (int b = 0; b < sj.dim_out; ++b) {
            for (int c = 0; c < sk.dim_out; ++c) {
                for (int d = 0; d < sl.dim_out; ++d, ++elem_idx) {
                    scatter_4c_elem_d0_device(
                        task, a, b, c, d, eri_out[elem_idx], n2, n3, n4, d_out);
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_4c_block_d1_serial_device(
    const Eri4cBlockTask& task,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ cart_buf,
    double* __restrict__ xform_buf,
    double* __restrict__ vrr_buf,
    double* __restrict__ d_out) noexcept
{
    const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
    const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
    const GpuShellData si = bra_shells[bp_entry.i];
    const GpuShellData sj = bra_shells[bp_entry.j];
    const GpuShellData sk = ket_shells[kp_entry.i];
    const GpuShellData sl = ket_shells[kp_entry.j];

    const int la = si.l;
    const int lb = sj.l;
    const int lc = sk.l;
    const int ld = sl.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncart4 = na * nb * nc * nd;
    const int nroots = (la + lb + lc + ld + 1) / 2 + 1;

    for (int idx = 0; idx < 9 * ncart4; ++idx) cart_buf[idx] = 0.0;

    const int ea = la + 1;
    const int eb = lb + 1;
    const int ec = lc + 1;
    const int ed = ld;
    const int s_b = ea + 1;
    const int s_c = (eb + 1) * s_b;
    const int s_d = (ec + 1) * s_c;
    const int prod_ext = (ed + 1) * s_d;
    const int step[3] = {1, s_b, s_c};

    double* Ix = vrr_buf;
    double* Iy = vrr_buf + prod_ext;
    double* Iz = vrr_buf + 2 * prod_ext;

    double t2_arr[2 * kGpuRysNMax];
    double prefW_arr[2 * kGpuRysNMax];

    const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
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
                    ea, eb, ec, ed, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    ea, eb, ec, ed, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    ea, eb, ec, ed, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(la, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(lc, ic);
                            const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
                            const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
                            const int pw_z[3] = {ca.lz, cb.lz, cc.lz};
                            const int abc_x = cc.lx * s_c + cb.lx * s_b + ca.lx;
                            const int abc_y = cc.ly * s_c + cb.ly * s_b + ca.ly;
                            const int abc_z = cc.lz * s_c + cb.lz * s_b + ca.lz;
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const GpuCcaComp cd = gpu_cca_component(ld, id);
                                const int ex_idx = cd.lx * s_d + abc_x;
                                const int ey_idx = cd.ly * s_d + abc_y;
                                const int ez_idx = cd.lz * s_d + abc_z;

                                const double ix0 = Ix[ex_idx];
                                const double iy0 = Iy[ey_idx];
                                const double iz0 = Iz[ez_idx];
                                double dx[3], dy[3], dz[3];
                                eval_4c_1d_kept3_d1_device(Ix, ex_idx, step, pw_x, two_a, dx);
                                eval_4c_1d_kept3_d1_device(Iy, ey_idx, step, pw_y, two_a, dy);
                                eval_4c_1d_kept3_d1_device(Iz, ez_idx, step, pw_z, two_a, dz);

                                const double yz = iy0 * iz0;
                                const double xz = ix0 * iz0;
                                const double xy = ix0 * iy0;
                                for (int pos = 0; pos < 3; ++pos) {
                                    cart_buf[(3 * pos + 0) * ncart4 + out_idx] += dx[pos] * yz;
                                    cart_buf[(3 * pos + 1) * ncart4 + out_idx] += dy[pos] * xz;
                                    cart_buf[(3 * pos + 2) * ncart4 + out_idx] += dz[pos] * xy;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
    const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
    const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
    const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
    const int nout4 = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;

    for (int u = 0; u < 9; ++u) {
        double* blk = cart_buf + u * ncart4;
        const double* res = transform_4c_4axis_scaled_serial_device(
            la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
        if (res != blk) {
            for (int idx = 0; idx < nout4; ++idx) blk[idx] = res[idx];
        }
    }

    int elem_idx = 0;
    for (int a = 0; a < si.dim_out; ++a) {
        for (int b = 0; b < sj.dim_out; ++b) {
            for (int c = 0; c < sk.dim_out; ++c) {
                for (int d = 0; d < sl.dim_out; ++d, ++elem_idx) {
                    scatter_4c_elem_d1_device(
                        task, a, b, c, d, elem_idx, ncart4, cart_buf,
                        n2, n3, n4, chunk_vol, d_out);
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void evaluate_4c_block_d2_serial_device(
    const Eri4cBlockTask& task,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ cart_buf,
    double* __restrict__ xform_buf,
    double* __restrict__ vrr_buf,
    double* __restrict__ d_out) noexcept
{
    const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
    const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
    const GpuShellData si = bra_shells[bp_entry.i];
    const GpuShellData sj = bra_shells[bp_entry.j];
    const GpuShellData sk = ket_shells[kp_entry.i];
    const GpuShellData sl = ket_shells[kp_entry.j];

    const int la = si.l;
    const int lb = sj.l;
    const int lc = sk.l;
    const int ld = sl.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncart4 = na * nb * nc * nd;
    const int nroots = (la + lb + lc + ld + 2) / 2 + 1;

    for (int idx = 0; idx < 45 * ncart4; ++idx) cart_buf[idx] = 0.0;

    const int ea = la + 2;
    const int eb = lb + 2;
    const int ec = lc + 2;
    const int ed = ld;
    const int s_b = ea + 1;
    const int s_c = (eb + 1) * s_b;
    const int s_d = (ec + 1) * s_c;
    const int prod_ext = (ed + 1) * s_d;
    const int step[3] = {1, s_b, s_c};

    double* Ix = vrr_buf;
    double* Iy = vrr_buf + prod_ext;
    double* Iz = vrr_buf + 2 * prod_ext;

    double t2_arr[2 * kGpuRysNMax];
    double prefW_arr[2 * kGpuRysNMax];

    const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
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
                    ea, eb, ec, ed, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    ea, eb, ec, ed, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    ea, eb, ec, ed, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(la, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(lc, ic);
                            const int pw_x[3] = {ca.lx, cb.lx, cc.lx};
                            const int pw_y[3] = {ca.ly, cb.ly, cc.ly};
                            const int pw_z[3] = {ca.lz, cb.lz, cc.lz};
                            const int abc_x = cc.lx * s_c + cb.lx * s_b + ca.lx;
                            const int abc_y = cc.ly * s_c + cb.ly * s_b + ca.ly;
                            const int abc_z = cc.lz * s_c + cb.lz * s_b + ca.lz;
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const GpuCcaComp cd = gpu_cca_component(ld, id);
                                const int ex_idx = cd.lx * s_d + abc_x;
                                const int ey_idx = cd.ly * s_d + abc_y;
                                const int ez_idx = cd.lz * s_d + abc_z;

                                const double ix0 = Ix[ex_idx];
                                const double iy0 = Iy[ey_idx];
                                const double iz0 = Iz[ez_idx];
                                double d1x[3], d1y[3], d1z[3];
                                double d2x[3][3], d2y[3][3], d2z[3][3];
                                eval_4c_1d_kept3_d1_d2_device(
                                    Ix, ex_idx, step, pw_x, two_a, d1x, d2x);
                                eval_4c_1d_kept3_d1_d2_device(
                                    Iy, ey_idx, step, pw_y, two_a, d1y, d2y);
                                eval_4c_1d_kept3_d1_d2_device(
                                    Iz, ez_idx, step, pw_z, two_a, d1z, d2z);

                                const double yz = iy0 * iz0;
                                const double xz = ix0 * iz0;
                                const double xy = ix0 * iy0;

                                int k_tri = 0;
                                for (int u = 0; u < 9; ++u) {
                                    const int c1 = u / 3;
                                    const int ax1 = u % 3;
                                    for (int v = u; v < 9; ++v, ++k_tri) {
                                        const int c2 = v / 3;
                                        const int ax2 = v % 3;
                                        double val = 0.0;
                                        if (ax1 == ax2) {
                                            if (ax1 == 0) {
                                                val = d2x[c1][c2] * yz;
                                            } else if (ax1 == 1) {
                                                val = d2y[c1][c2] * xz;
                                            } else {
                                                val = d2z[c1][c2] * xy;
                                            }
                                        } else if (ax1 == 0 && ax2 == 1) {
                                            val = (d1x[c1] * d1y[c2]) * iz0;
                                        } else if (ax1 == 1 && ax2 == 0) {
                                            val = (d1y[c1] * d1x[c2]) * iz0;
                                        } else if (ax1 == 0 && ax2 == 2) {
                                            val = (d1x[c1] * d1z[c2]) * iy0;
                                        } else if (ax1 == 2 && ax2 == 0) {
                                            val = (d1z[c1] * d1x[c2]) * iy0;
                                        } else if (ax1 == 1 && ax2 == 2) {
                                            val = (d1y[c1] * d1z[c2]) * ix0;
                                        } else {
                                            val = (d1z[c1] * d1y[c2]) * ix0;
                                        }
                                        cart_buf[k_tri * ncart4 + out_idx] += val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
    const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
    const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
    const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
    const int nout4 = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;

    for (int k_tri = 0; k_tri < 45; ++k_tri) {
        double* blk = cart_buf + k_tri * ncart4;
        const double* res = transform_4c_4axis_scaled_serial_device(
            la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
        if (res != blk) {
            for (int idx = 0; idx < nout4; ++idx) blk[idx] = res[idx];
        }
    }

    int elem_idx = 0;
    for (int a = 0; a < si.dim_out; ++a) {
        for (int b = 0; b < sj.dim_out; ++b) {
            for (int c = 0; c < sk.dim_out; ++c) {
                for (int d = 0; d < sl.dim_out; ++d, ++elem_idx) {
                    scatter_4c_elem_d2_device(
                        task, a, b, c, d, elem_idx, ncart4, cart_buf,
                        n2, n3, n4, chunk_vol, d_out);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 quarter-transformation (`(mu nu | kap lam) * C4[lam, s]` ->
// `T[(ab * s_len + s) * nbf + kap]`) for canonical quartet `(i >= j, k >= l)`.
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void contract_4c_quarter1_from_transformed_device(
    int ab_base,
    int ni, int nj, int nk, int nl,
    int off_k, int off_l,
    bool ket_offdiag,
    const double* __restrict__ eri_out,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ T_out) noexcept
{
    const int n_ab = ni * nj;
    const int n_cd = nk * nl;
    for (int ab = 0; ab < n_ab; ++ab) {
        const double* eri_ab = eri_out + ab * n_cd;
        const std::size_t row_ab = static_cast<std::size_t>(ab_base + ab) * s_len;
        for (std::size_t s = 0; s < s_len; ++s) {
            double* t_row = T_out + (row_ab + s) * nbf;
            for (int c = 0; c < nk; ++c) {
                double acc = 0.0;
                const double* eri_abc = eri_ab + c * nl;
                for (int d = 0; d < nl; ++d) {
                    acc = std::fma(
                        eri_abc[d],
                        gpu_ldg(C4_sub + static_cast<std::size_t>(off_l + d) * s_len + s),
                        acc);
                }
                if (acc != 0.0) {
                    gpu_atomic_add_f64(t_row + off_k + c, acc);
                }
            }
            if (ket_offdiag) {
                for (int d = 0; d < nl; ++d) {
                    double acc2 = 0.0;
                    for (int c = 0; c < nk; ++c) {
                        acc2 = std::fma(
                            eri_ab[c * nl + d],
                            gpu_ldg(C4_sub + static_cast<std::size_t>(off_k + c) * s_len + s),
                            acc2);
                    }
                    if (acc2 != 0.0) {
                        gpu_atomic_add_f64(t_row + off_l + d, acc2);
                    }
                }
            }
        }
    }
}

LIBAOINT_GPU_HOST_DEVICE inline void contract_4c_quarter1_serial_device(
    const Eri4cQuarter1Task& task,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ cart_buf,
    double* __restrict__ xform_buf,
    double* __restrict__ vrr_buf,
    double* __restrict__ T_out) noexcept
{
    const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
    const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];
    const GpuShellData si = shells[bp_entry.i];
    const GpuShellData sj = shells[bp_entry.j];
    const GpuShellData sk = shells[kp_entry.i];
    const GpuShellData sl = shells[kp_entry.j];

    const int la = si.l;
    const int lb = sj.l;
    const int lc = sk.l;
    const int ld = sl.l;
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncart4 = na * nb * nc * nd;
    const int nroots = (la + lb + lc + ld) / 2 + 1;

    for (int idx = 0; idx < ncart4; ++idx) cart_buf[idx] = 0.0;

    const int s_b = la + 1;
    const int s_c = (lb + 1) * s_b;
    const int s_d = (lc + 1) * s_c;
    const int prod_l1 = (ld + 1) * s_d;
    double* Ix = vrr_buf;
    double* Iy = vrr_buf + prod_l1;
    double* Iz = vrr_buf + 2 * prod_l1;

    double t2_arr[2 * kGpuRysNMax];
    double prefW_arr[2 * kGpuRysNMax];

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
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
                    la, lb, lc, ld, 1.0,
                    std::fma(cx[0], tr, kp.minus_first[0]),
                    std::fma(cx[0], tr, kp.minus_second[0]),
                    std::fma(-cpx[0], tr, bp.minus_first[0]),
                    std::fma(-cpx[0], tr, bp.minus_second[0]),
                    b10, b00, bp01, Ix);
                build_rys_vrr_1d_device(
                    la, lb, lc, ld, prefW_arr[r],
                    std::fma(cx[1], tr, kp.minus_first[1]),
                    std::fma(cx[1], tr, kp.minus_second[1]),
                    std::fma(-cpx[1], tr, bp.minus_first[1]),
                    std::fma(-cpx[1], tr, bp.minus_second[1]),
                    b10, b00, bp01, Iy);
                build_rys_vrr_1d_device(
                    la, lb, lc, ld, 1.0,
                    std::fma(cx[2], tr, kp.minus_first[2]),
                    std::fma(cx[2], tr, kp.minus_second[2]),
                    std::fma(-cpx[2], tr, bp.minus_first[2]),
                    std::fma(-cpx[2], tr, bp.minus_second[2]),
                    b10, b00, bp01, Iz);

                int out_idx = 0;
                for (int ia = 0; ia < na; ++ia) {
                    const GpuCcaComp ca = gpu_cca_component(la, ia);
                    for (int ib_c = 0; ib_c < nb; ++ib_c) {
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        const int bx = cb.lx * s_b + ca.lx;
                        const int by = cb.ly * s_b + ca.ly;
                        const int bz = cb.lz * s_b + ca.lz;
                        for (int ic = 0; ic < nc; ++ic) {
                            const GpuCcaComp cc = gpu_cca_component(lc, ic);
                            for (int id = 0; id < nd; ++id, ++out_idx) {
                                const GpuCcaComp cd = gpu_cca_component(ld, id);
                                const double vx = Ix[cd.lx * s_d + cc.lx * s_c + bx];
                                const double vy = Iy[cd.ly * s_d + cc.ly * s_c + by];
                                const double vz = Iz[cd.lz * s_d + cc.lz * s_c + bz];
                                cart_buf[out_idx] = std::fma(vx * vy, vz, cart_buf[out_idx]);
                            }
                        }
                    }
                }
            }
        }
    }

    const double* eri_out = transform_4c_4axis_scaled_serial_device(
        la, lb, lc, ld,
        static_cast<GpuAxisMode>(si.axis_mode),
        static_cast<GpuAxisMode>(sj.axis_mode),
        static_cast<GpuAxisMode>(sk.axis_mode),
        static_cast<GpuAxisMode>(sl.axis_mode),
        prescale, *tables.fused_xform, cart_buf, xform_buf);

    contract_4c_quarter1_from_transformed_device(
        task.ab_base, si.dim_out, sj.dim_out, sk.dim_out, sl.dim_out,
        sk.bf_offset, sl.bf_offset, (kp_entry.i != kp_entry.j),
        eri_out, C4_sub, s_len, nbf, T_out);
}

// ---------------------------------------------------------------------------
// Stage 3 bra folded quarter-transformation (`H_tilde[ab, s, r]` * `C1_sub[mu, p]`
// -> `V[(p * (r_len * s_len) + r * s_len + s) * nbf + nu]`) for one canonical
// bra pair `meta` (`sh_i >= sh_j`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eri4c_stage3_bra_accum_serial_device(
    const Eri4cBraBatchMeta& meta,
    const double* __restrict__ H_tilde,
    const double* __restrict__ C1_sub,
    std::size_t p_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ V_out) noexcept
{
    const std::size_t k_rs = r_len * s_len;
    for (std::size_t p = 0; p < p_len; ++p) {
        for (std::size_t r = 0; r < r_len; ++r) {
            for (std::size_t s = 0; s < s_len; ++s) {
                const std::size_t sr = s * r_len + r;
                double* v_row = V_out + ((p * k_rs) + r * s_len + s) * nbf;

                for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                    double acc = 0.0;
                    for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                        const auto ab = static_cast<std::size_t>(
                            meta.ab_base + a_ao * meta.dim_j + b_ao);
                        const double h_val = H_tilde[ab * k_rs + sr];
                        const double c_val = gpu_ldg(
                            C1_sub + static_cast<std::size_t>(meta.off_i + a_ao) * p_len + p);
                        acc = std::fma(c_val, h_val, acc);
                    }
                    if (acc != 0.0) {
                        gpu_atomic_add_f64(v_row + meta.off_j + b_ao, acc);
                    }
                }

                if (meta.sh_i != meta.sh_j) {
                    for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                        double acc2 = 0.0;
                        for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                            const auto ab = static_cast<std::size_t>(
                                meta.ab_base + a_ao * meta.dim_j + b_ao);
                            const double h_val = H_tilde[ab * k_rs + sr];
                            const double c_val = gpu_ldg(
                                C1_sub + static_cast<std::size_t>(meta.off_j + b_ao) * p_len + p);
                            acc2 = std::fma(c_val, h_val, acc2);
                        }
                        if (acc2 != 0.0) {
                            gpu_atomic_add_f64(v_row + meta.off_i + a_ao, acc2);
                        }
                    }
                }
            }
        }
    }
}

}  // namespace libaoint::gpu::detail
