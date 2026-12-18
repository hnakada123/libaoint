// SPDX-License-Identifier: Apache-2.0
//
// Host/device McMurchie-Davidson tetrahedral Hermite building blocks for all
// general isotropic two-body operators (`delta`, `cgtg`, `cgtg_x_coulomb`,
// `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`, and arbitrary multi-term
// `GpuKernelTerm` combinations) across 2-centre (`BraKet::xs_xs`), 3-centre
// (`BraKet::xs_xx`, `BraKet::xx_xs`), and 4-centre (`BraKet::xx_xx`) integrals
// and their 1st and 2nd nuclear derivatives (`deriv_order` in `{0, 1, 2}`).

#pragma once

#include "deriv1_kernels.cuh"
#include "deriv2_kernels.cuh"
#include "device_tables.cuh"
#include "df_kernels.cuh"
#include "fock_kernels.cuh"
#include "fock_types.cuh"

#include <libaoint/evaluator.h>
#include <libaoint/gpu/workspace.h>
#include <libaoint/schwarz.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// Compact triangular storage size for 1D Hermite expansion `E_raw[i][j][t]`
// covering both `0 <= i <= 6, 0 <= j <= 6, 0 <= t <= i + j` (offsets `0..342`)
// and `i == 7, j == 0, 0 <= t <= 7` (offsets `343..350`, for `l_aux + deriv <= 7`).
inline constexpr int kGenHermiteEAxisSize = 351;

LIBAOINT_GPU_HOST_DEVICE constexpr int gen_hermite_e_offset(int i, int j, int t) noexcept
{
    return (i == 7)
               ? (343 + t)
               : (28 * i + ((7 * i * (i - 1)) >> 1) + j * (i + 1) + ((j * (j - 1)) >> 1) + t);
}

// Builds unit-normalized 1D Hermite coefficients `E_raw[i][j][t]` (`E[0][0][0] = 1.0`,
// since `GpuRysPreparedPair::pref` already carries `c_a * c_b * exp(-mu * |AB|^2) / zeta`)
// along one Cartesian axis for `0 <= i <= l1_ext`, `0 <= j <= l2_ext`, `0 <= t <= i + j`.
LIBAOINT_GPU_HOST_DEVICE inline void build_gen_hermite_e_axis_device(
    int l1_ext,
    int l2_ext,
    double half_inv,
    double PA,
    double PB,
    double* __restrict__ E_ax) noexcept
{
    E_ax[gen_hermite_e_offset(0, 0, 0)] = 1.0;
    for (int i = 0; i < l1_ext; ++i) {
        for (int t = 0; t <= i + 1; ++t) {
            double v = 0.0;
            if (t > 0) v += half_inv * E_ax[gen_hermite_e_offset(i, 0, t - 1)];
            if (t <= i) v = std::fma(PA, E_ax[gen_hermite_e_offset(i, 0, t)], v);
            if (t + 1 <= i) {
                v = std::fma(
                    static_cast<double>(t + 1), E_ax[gen_hermite_e_offset(i, 0, t + 1)], v);
            }
            E_ax[gen_hermite_e_offset(i + 1, 0, t)] = v;
        }
    }
    for (int i = 0; i <= l1_ext; ++i) {
        for (int j = 0; j < l2_ext; ++j) {
            const int ij = i + j;
            for (int t = 0; t <= ij + 1; ++t) {
                double v = 0.0;
                if (t > 0) v += half_inv * E_ax[gen_hermite_e_offset(i, j, t - 1)];
                if (t <= ij) v = std::fma(PB, E_ax[gen_hermite_e_offset(i, j, t)], v);
                if (t + 1 <= ij) {
                    v = std::fma(
                        static_cast<double>(t + 1), E_ax[gen_hermite_e_offset(i, j, t + 1)], v);
                }
                E_ax[gen_hermite_e_offset(i, j + 1, t)] = v;
            }
        }
    }
}

// Evaluates 1D derivative-shifted Hermite coefficient `E^{(d1, d2)}_{i, j, t}`
// (`0 <= d1 + d2 <= 2`, `0 <= t <= i + j + d1 + d2`), optionally multiplied by
// `(-1)^t` when `ket_sign == true`.
LIBAOINT_GPU_HOST_DEVICE inline double eval_gen_hermite_e_deriv_device(
    const double* __restrict__ E_ax,
    int i,
    int j,
    int d1,
    int d2,
    double two_a,
    double two_b,
    int t,
    bool ket_sign) noexcept
{
    const int ij = i + j;
    if (t < 0 || t > ij + d1 + d2) return 0.0;

    double v = 0.0;
    if (d1 == 0 && d2 == 0) {
        v = E_ax[gen_hermite_e_offset(i, j, t)];
    } else if (d1 == 1 && d2 == 0) {
        v = two_a * E_ax[gen_hermite_e_offset(i + 1, j, t)];
        if (i > 0 && t <= ij - 1) {
            v -= static_cast<double>(i) * E_ax[gen_hermite_e_offset(i - 1, j, t)];
        }
    } else if (d1 == 0 && d2 == 1) {
        v = two_b * E_ax[gen_hermite_e_offset(i, j + 1, t)];
        if (j > 0 && t <= ij - 1) {
            v -= static_cast<double>(j) * E_ax[gen_hermite_e_offset(i, j - 1, t)];
        }
    } else if (d1 == 2 && d2 == 0) {
        v = (two_a * two_a) * E_ax[gen_hermite_e_offset(i + 2, j, t)];
        if (t <= ij) {
            v -= (two_a * static_cast<double>(2 * i + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
        }
        if (i >= 2 && t <= ij - 2) {
            v += static_cast<double>(i * (i - 1)) * E_ax[gen_hermite_e_offset(i - 2, j, t)];
        }
    } else if (d1 == 0 && d2 == 2) {
        v = (two_b * two_b) * E_ax[gen_hermite_e_offset(i, j + 2, t)];
        if (t <= ij) {
            v -= (two_b * static_cast<double>(2 * j + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
        }
        if (j >= 2 && t <= ij - 2) {
            v += static_cast<double>(j * (j - 1)) * E_ax[gen_hermite_e_offset(i, j - 2, t)];
        }
    } else {
        // d1 == 1 && d2 == 1
        v = (two_a * two_b) * E_ax[gen_hermite_e_offset(i + 1, j + 1, t)];
        if (j > 0 && t <= ij) {
            v -= (two_a * static_cast<double>(j)) * E_ax[gen_hermite_e_offset(i + 1, j - 1, t)];
        }
        if (i > 0 && t <= ij) {
            v -= (two_b * static_cast<double>(i)) * E_ax[gen_hermite_e_offset(i - 1, j + 1, t)];
        }
        if (i > 0 && j > 0 && t <= ij - 2) {
            v += static_cast<double>(i * j) * E_ax[gen_hermite_e_offset(i - 1, j - 1, t)];
        }
    }
    return (ket_sign && ((t & 1) != 0)) ? -v : v;
}

#if defined(__CUDACC__) || defined(__CUDA__)
// Block-cooperative in-place tetrahedral Hermite recurrence `s_R[0 .. nherm(L)-1]`
// (`0 <= L <= 24`). Each order shell `s = L - m .. 1` only reads orders `s - 1`
// and `s - 2`, so threads safely parallelize within each shell `s` in a single buffer!
__device__ inline void eval_tetrahedral_hermite_r_inplace_block_device(
    int L,
    const ::libaoint::detail::GpuHermiteTables24& H,
    const double* __restrict__ s_G,
    const double PQ[3],
    double* __restrict__ s_R) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    if (L <= 2) {
        if (tid == 0) {
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, s_G, PQ, s_R);
        }
        __syncthreads();
        return;
    }

    if (tid == 0) s_R[0] = s_G[L];
    __syncthreads();

    for (int m = L - 1; m >= 0; --m) {
        const int s_max = L - m;
        for (int s = s_max; s >= 1; --s) {
            const int h_beg = gpu_num_hermite(s - 1);
            const int h_end = gpu_num_hermite(s);
            for (int h = h_beg + tid; h < h_end; h += bdim) {
                const int ax = static_cast<int>(H.axis[h]);
                const double cf = H.coef[h];
                if (cf != 0.0) {
                    s_R[h] = std::fma(PQ[ax], s_R[H.lower1[h]], cf * s_R[H.lower2[h]]);
                } else {
                    s_R[h] = PQ[ax] * s_R[H.lower1[h]];
                }
            }
            __syncthreads();
        }
        if (tid == 0) s_R[0] = s_G[m];
        __syncthreads();
    }
}

__device__ inline void init_hermite_tuv_lookup_block_device(
    int max_ord,
    const ::libaoint::detail::GpuHermiteTables24& H,
    std::uint8_t s_tuv[680][3]) noexcept
{
    if (threadIdx.x == 0) {
        for (int ord = 0; ord <= max_ord; ++ord) {
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    const int h = H.index[t][u][v];
                    s_tuv[h][0] = static_cast<std::uint8_t>(t);
                    s_tuv[h][1] = static_cast<std::uint8_t>(u);
                    s_tuv[h][2] = static_cast<std::uint8_t>(v);
                }
            }
        }
    }
    __syncthreads();
}

// Block-cooperative 2-stage Hermite contraction `(s_E_bra, s_E_ket, s_R) -> cart_out[nab * ncd]`
// across all `blockDim.x` threads (`s_tuv` pre-populated up to `lab_h <= 14`).
__device__ inline void accumulate_general_4c_single_deriv_cart_block_device(
    int la, int lb, int lc, int ld,
    const int d_x[4],
    const int d_y[4],
    const int d_z[4],
    double two_a, double two_b, double two_c, double two_d,
    const double s_E_bra[3][kGenHermiteEAxisSize],
    const double s_E_ket[3][kGenHermiteEAxisSize],
    const double* __restrict__ s_R,
    const std::uint8_t s_tuv[680][3],
    const ::libaoint::detail::GpuHermiteTables24& H,
    double* __restrict__ Y_tmp,
    double* __restrict__ cart_out) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nab = na * nb;
    const int ncd = nc * nd;

    const int db_x = d_x[0] + d_x[1];
    const int db_y = d_y[0] + d_y[1];
    const int db_z = d_z[0] + d_z[1];
    const int lab_h = la + lb + db_x + db_y + db_z;
    const int nh_bra = gpu_num_hermite(lab_h);

    const int dk_x = d_x[2] + d_x[3];
    const int dk_y = d_y[2] + d_y[3];
    const int dk_z = d_z[2] + d_z[3];

    const int total_y = nh_bra * ncd;
    double ex_arr[16], ey_arr[16], ez_arr[16];

    for (int idx = tid; idx < total_y; idx += bdim) {
        const int hb = idx / ncd;
        const int col = idx % ncd;
        const int ic = col / nd;
        const int id = col % nd;
        const GpuCcaComp cc = gpu_cca_component(lc, ic);
        const GpuCcaComp cd_c = gpu_cca_component(ld, id);

        const int tx_max = cc.lx + cd_c.lx + dk_x;
        const int ty_max = cc.ly + cd_c.ly + dk_y;
        const int tz_max = cc.lz + cd_c.lz + dk_z;

        for (int tk = 0; tk <= tx_max; ++tk) {
            ex_arr[tk] = eval_gen_hermite_e_deriv_device(
                s_E_ket[0], cc.lx, cd_c.lx, d_x[2], d_x[3], two_c, two_d, tk, /*ket_sign=*/true);
        }
        for (int uk = 0; uk <= ty_max; ++uk) {
            ey_arr[uk] = eval_gen_hermite_e_deriv_device(
                s_E_ket[1], cc.ly, cd_c.ly, d_y[2], d_y[3], two_c, two_d, uk, /*ket_sign=*/true);
        }
        for (int vk = 0; vk <= tz_max; ++vk) {
            ez_arr[vk] = eval_gen_hermite_e_deriv_device(
                s_E_ket[2], cc.lz, cd_c.lz, d_z[2], d_z[3], two_c, two_d, vk, /*ket_sign=*/true);
        }

        const int tb = s_tuv[hb][0];
        const int ub = s_tuv[hb][1];
        const int vb = s_tuv[hb][2];
        double acc = 0.0;
        for (int tk = 0; tk <= tx_max; ++tk) {
            const double ex = ex_arr[tk];
            if (ex == 0.0) continue;
            for (int uk = 0; uk <= ty_max; ++uk) {
                const double exy = ex * ey_arr[uk];
                if (exy == 0.0) continue;
                const short* idx_v = H.index[tb + tk][ub + uk] + vb;
                double sz = 0.0;
                for (int vk = 0; vk <= tz_max; ++vk) {
                    sz = std::fma(ez_arr[vk], s_R[idx_v[vk]], sz);
                }
                acc = std::fma(exy, sz, acc);
            }
        }
        Y_tmp[idx] = acc;
    }
    __syncthreads();

    const int total_cart = nab * ncd;
    for (int idx = tid; idx < total_cart; idx += bdim) {
        const int ab = idx / ncd;
        const int col = idx % ncd;
        const int ia = ab / nb;
        const int ib = ab % nb;
        const GpuCcaComp ca = gpu_cca_component(la, ia);
        const GpuCcaComp cb = gpu_cca_component(lb, ib);

        const int tx_max = ca.lx + cb.lx + db_x;
        const int ty_max = ca.ly + cb.ly + db_y;
        const int tz_max = ca.lz + cb.lz + db_z;

        for (int tb = 0; tb <= tx_max; ++tb) {
            ex_arr[tb] = eval_gen_hermite_e_deriv_device(
                s_E_bra[0], ca.lx, cb.lx, d_x[0], d_x[1], two_a, two_b, tb, /*ket_sign=*/false);
        }
        for (int ub = 0; ub <= ty_max; ++ub) {
            ey_arr[ub] = eval_gen_hermite_e_deriv_device(
                s_E_bra[1], ca.ly, cb.ly, d_y[0], d_y[1], two_a, two_b, ub, /*ket_sign=*/false);
        }
        for (int vb = 0; vb <= tz_max; ++vb) {
            ez_arr[vb] = eval_gen_hermite_e_deriv_device(
                s_E_bra[2], ca.lz, cb.lz, d_z[0], d_z[1], two_a, two_b, vb, /*ket_sign=*/false);
        }

        double acc = 0.0;
        for (int tb = 0; tb <= tx_max; ++tb) {
            const double ex = ex_arr[tb];
            if (ex == 0.0) continue;
            for (int ub = 0; ub <= ty_max; ++ub) {
                const double exy = ex * ey_arr[ub];
                if (exy == 0.0) continue;
                const short* idx_v = H.index[tb][ub];
                for (int vb = 0; vb <= tz_max; ++vb) {
                    const double c_b = exy * ez_arr[vb];
                    if (c_b != 0.0) {
                        acc = std::fma(c_b, Y_tmp[static_cast<int>(idx_v[vb]) * ncd + col], acc);
                    }
                }
            }
        }
        cart_out[idx] += acc;
    }
    __syncthreads();
}
#endif

// ---------------------------------------------------------------------------
// 1. 2-Centre General Kernel Pair Evaluator (`(P | Q)`, `d0`, `d1`, `d2`)
//    Exploits `PA = PB = QC = QD = 0` (`(P, unit | Q, unit)`): differentiating
//    `P` by `(dt, du, dv)` is an exact `+1` shift in `R_{t+t'+dt, u+u'+du, v+v'+dv}`!
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_2c_pair_blocks_serial_device(
    int lp,
    int lq,
    GpuAxisMode mp,
    GpuAxisMode mq,
    const GpuRysPreparedPair* __restrict__ p_prims,
    int n_p_prims,
    const GpuRysPreparedPair* __restrict__ q_prims,
    int n_q_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    int deriv_order,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,      // [gpu_num_hermite(lp + lq + deriv_order)] (<= 680)
    double* __restrict__ Y_buf,      // [gpu_num_hermite(lp + deriv_order) * gpu_ncart(lq)] (<= 4320)
    double* __restrict__ cart_buf0,  // [gpu_ncart(lp) * gpu_ncart(lq)] (<= 1296)
    double* __restrict__ cart_buf1,  // [gpu_ncart(lp) * gpu_ncart(lq)] (<= 1296)
    double* __restrict__ ao_out,     // [n_unique_blocks, dim_p, dim_q] (1 for d0, 3 for d1, 6 for d2)
    std::size_t block_stride) noexcept
{
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int dim_q = gpu_axis_output_dim(lq, mq);
    const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * static_cast<std::size_t>(dim_q);
    const int n_ublk = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 3 : 6);

    if (n_p_prims <= 0 || n_q_prims <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int b = 0; b < n_ublk; ++b) {
            double* dst = ao_out + static_cast<std::size_t>(b) * block_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = 0.0;
        }
        return;
    }

    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int L = lp + lq + deriv_order;
    const int lp_h = lp + deriv_order;
    const int nh_p = gpu_num_hermite(lp_h);
    const auto& H = *tables.hermite24;
    const auto& ftab = *tables.fused_xform;

    double Ep_ax[kGenHermiteEAxisSize];
    double Eq_ax[kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];

    // Accumulate raw AO/Cart blocks in `ao_out`? Careful: `dim_p * dim_q` can be
    // smaller than `np * nq` when spherical! So accumulate per unique shift `(dt, du, dv)`!
    // Even better: for `2c`, `Y_tot` summed over all `(ip, iq)` depends ONLY on `(P, Q)`?
    // NO! `E_P` depends on `half_inv_P = 0.5 / alpha_P`!
    // Wait: for `ip` fixed, `Y_buf[0 .. nh_p * nq - 1]` sums over ALL `iq = 0 .. n_q_prims - 1`,
    // and `n_ublk <= 6`! Let's check: can we zero `ao_out` and transform each `ip`? No, transforming
    // once at the end is 10x faster and exact! We only have `n_ublk <= 6` blocks (`<= 6 * 36 * 36`?
    // Wait: at `deriv_order == 2`, `lp, lq <= 5`, so `np, nq <= 21`, `6 * 21 * 21 = 2646` doubles!
    // At `deriv_order == 1`, `lp, lq <= 6`, `np, nq <= 28`, `3 * 28 * 28 = 2352` doubles!
    // At `deriv_order == 0`, `lp, lq <= 7`, `np, nq <= 36`, `1 * 36 * 36 = 1296` doubles!).
    // Or we evaluate block `b = 0 .. n_ublk - 1` into `cart_buf0`, transform once into
    // `ao_out + b * block_stride`! Wait: `n_p_prims * n_q_prims` for auxiliary fitting shells is
    // almost always `1 * 1 = 1` (auxiliary fitting shells in RI-JK/MP2 are uncontracted!), so
    // building `R_contracted` or evaluating `Y_buf` once for `b = 0..n_ublk-1` is ultra-fast!
    // Look: if we sum over `ip` into `cart_blocks` when `n_ublk == 1`, or loop `b = 0 .. n_ublk - 1`
    // OUTSIDE `transform_2c_axes_serial_device` while keeping `Y_buf` per `ip` across ALL `b`?!
    // WAIT A SECOND! If we keep `cart_all[6 * 441]` (only `2646` doubles, or use `cart_buf0` per `b`!):
    const int shifts_d0[1][3] = {{0, 0, 0}};
    const int shifts_d1[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const int shifts_d2[6][3] = {
        {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
    const auto* shifts =
        (deriv_order == 0) ? shifts_d0 : ((deriv_order == 1) ? shifts_d1 : shifts_d2);

    // Since `n_ublk == 1` (`<= 1296` Cart), `n_ublk == 3` (`<= 2352` Cart), `n_ublk == 6` (`<= 2646` Cart),
    // max `n_ublk * np * nq <= 2646` doubles! Even simpler: zero `ao_out`, and for each `b`
    // (or in one `ip` pass when `n_p_prims == 1`, which is 99.9% of DF shells!), transform once!
    if (n_p_prims == 1) {
        const GpuRysPreparedPair bp = p_prims[0];
        for (int idx = 0; idx < nh_p * nq; ++idx) Y_buf[idx] = 0.0;

        for (int iq = 0; iq < n_q_prims; ++iq) {
            const GpuRysPreparedPair kp = q_prims[iq];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);
            build_gen_hermite_e_axis_device(lq, 0, kp.half_inv, 0.0, 0.0, Eq_ax);

            for (int cq = 0; cq < nq; ++cq) {
                const GpuCcaComp comp_q = gpu_cca_component(lq, cq);
                const int qx = comp_q.lx, qy = comp_q.ly, qz = comp_q.lz;
                for (int hp = 0; hp < nh_p; ++hp) {
                    // Decode `(tp, up, vp)`? Even faster: iterate `(tp, up, vp)` directly!
                    (void)hp;
                    break;
                }
                for (int ord = 0; ord <= lp_h; ++ord) {
                    for (int tp = ord; tp >= 0; --tp) {
                        for (int up = ord - tp; up >= 0; --up) {
                            const int vp = ord - tp - up;
                            const int hp = H.index[tp][up][vp];
                            double sum = 0.0;
                            // For `PA == 0`, `E_ax[q, 0, tq]` is zero whenever `(q - tq)` is odd!
                            for (int tq = (qx & 1); tq <= qx; tq += 2) {
                                const double ex =
                                    ((tq & 1) ? -1.0 : 1.0) * Eq_ax[gen_hermite_e_offset(qx, 0, tq)];
                                for (int uq = (qy & 1); uq <= qy; uq += 2) {
                                    const double exy =
                                        ex * (((uq & 1) ? -1.0 : 1.0) *
                                              Eq_ax[gen_hermite_e_offset(qy, 0, uq)]);
                                    const short* idx_v = H.index[tp + tq][up + uq] + vp;
                                    double sz = 0.0;
                                    for (int vq = (qz & 1); vq <= qz; vq += 2) {
                                        const double ez =
                                            ((vq & 1) ? -1.0 : 1.0) *
                                            Eq_ax[gen_hermite_e_offset(qz, 0, vq)];
                                        sz = std::fma(ez, R_buf[idx_v[vq]], sz);
                                    }
                                    sum = std::fma(exy, sz, sum);
                                }
                            }
                            Y_buf[hp * nq + cq] += sum;
                        }
                    }
                }
            }
        }

        build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, Ep_ax);
        for (int b = 0; b < n_ublk; ++b) {
            const int dt = shifts[b][0];
            const int du = shifts[b][1];
            const int dv = shifts[b][2];
            for (int cp = 0; cp < np; ++cp) {
                const GpuCcaComp comp_p = gpu_cca_component(lp, cp);
                const int px_c = comp_p.lx, py_c = comp_p.ly, pz_c = comp_p.lz;
                double* dst_row = cart_buf0 + cp * nq;
                for (int cq = 0; cq < nq; ++cq) dst_row[cq] = 0.0;

                for (int tp = (px_c & 1); tp <= px_c; tp += 2) {
                    const double ex = Ep_ax[gen_hermite_e_offset(px_c, 0, tp)];
                    for (int up = (py_c & 1); up <= py_c; up += 2) {
                        const double exy = ex * Ep_ax[gen_hermite_e_offset(py_c, 0, up)];
                        for (int vp = (pz_c & 1); vp <= pz_c; vp += 2) {
                            const double c_p = exy * Ep_ax[gen_hermite_e_offset(pz_c, 0, vp)];
                            const int hp = H.index[tp + dt][up + du][vp + dv];
                            const double* y_row = Y_buf + hp * nq;
                            for (int cq = 0; cq < nq; ++cq) {
                                dst_row[cq] = std::fma(c_p, y_row[cq], dst_row[cq]);
                            }
                        }
                    }
                }
            }
            const double* ao_blk = transform_2c_axes_serial_device(
                lp, lq, mp, mq, prescale, ftab, cart_buf0, cart_buf1);
            double* out_dst = ao_out + static_cast<std::size_t>(b) * block_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) out_dst[k] = ao_blk[k];
        }
        return;
    }

    // Multi-primitive contracted auxiliary `P` shell:
    for (int b = 0; b < n_ublk; ++b) {
        double* out_dst = ao_out + static_cast<std::size_t>(b) * block_stride;
        for (std::size_t k = 0; k < ao_sz; ++k) out_dst[k] = 0.0;
    }
    for (int ip = 0; ip < n_p_prims; ++ip) {
        const GpuRysPreparedPair bp = p_prims[ip];
        for (int idx = 0; idx < nh_p * nq; ++idx) Y_buf[idx] = 0.0;

        for (int iq = 0; iq < n_q_prims; ++iq) {
            const GpuRysPreparedPair kp = q_prims[iq];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);
            build_gen_hermite_e_axis_device(lq, 0, kp.half_inv, 0.0, 0.0, Eq_ax);

            for (int cq = 0; cq < nq; ++cq) {
                const GpuCcaComp comp_q = gpu_cca_component(lq, cq);
                const int qx = comp_q.lx, qy = comp_q.ly, qz = comp_q.lz;
                for (int ord = 0; ord <= lp_h; ++ord) {
                    for (int tp = ord; tp >= 0; --tp) {
                        for (int up = ord - tp; up >= 0; --up) {
                            const int vp = ord - tp - up;
                            const int hp = H.index[tp][up][vp];
                            double sum = 0.0;
                            for (int tq = (qx & 1); tq <= qx; tq += 2) {
                                const double ex =
                                    ((tq & 1) ? -1.0 : 1.0) * Eq_ax[gen_hermite_e_offset(qx, 0, tq)];
                                for (int uq = (qy & 1); uq <= qy; uq += 2) {
                                    const double exy =
                                        ex * (((uq & 1) ? -1.0 : 1.0) *
                                              Eq_ax[gen_hermite_e_offset(qy, 0, uq)]);
                                    const short* idx_v = H.index[tp + tq][up + uq] + vp;
                                    double sz = 0.0;
                                    for (int vq = (qz & 1); vq <= qz; vq += 2) {
                                        const double ez =
                                            ((vq & 1) ? -1.0 : 1.0) *
                                            Eq_ax[gen_hermite_e_offset(qz, 0, vq)];
                                        sz = std::fma(ez, R_buf[idx_v[vq]], sz);
                                    }
                                    sum = std::fma(exy, sz, sum);
                                }
                            }
                            Y_buf[hp * nq + cq] += sum;
                        }
                    }
                }
            }
        }

        build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, Ep_ax);
        for (int b = 0; b < n_ublk; ++b) {
            const int dt = shifts[b][0];
            const int du = shifts[b][1];
            const int dv = shifts[b][2];
            for (int cp = 0; cp < np; ++cp) {
                const GpuCcaComp comp_p = gpu_cca_component(lp, cp);
                const int px_c = comp_p.lx, py_c = comp_p.ly, pz_c = comp_p.lz;
                double* dst_row = cart_buf0 + cp * nq;
                for (int cq = 0; cq < nq; ++cq) dst_row[cq] = 0.0;

                for (int tp = (px_c & 1); tp <= px_c; tp += 2) {
                    const double ex = Ep_ax[gen_hermite_e_offset(px_c, 0, tp)];
                    for (int up = (py_c & 1); up <= py_c; up += 2) {
                        const double exy = ex * Ep_ax[gen_hermite_e_offset(py_c, 0, up)];
                        for (int vp = (pz_c & 1); vp <= pz_c; vp += 2) {
                            const double c_p = exy * Ep_ax[gen_hermite_e_offset(pz_c, 0, vp)];
                            const int hp = H.index[tp + dt][up + du][vp + dv];
                            const double* y_row = Y_buf + hp * nq;
                            for (int cq = 0; cq < nq; ++cq) {
                                dst_row[cq] = std::fma(c_p, y_row[cq], dst_row[cq]);
                            }
                        }
                    }
                }
            }
            const double* ao_blk = transform_2c_axes_serial_device(
                lp, lq, mp, mq, prescale, ftab, cart_buf0, cart_buf1);
            double* out_dst = ao_out + static_cast<std::size_t>(b) * block_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) out_dst[k] += ao_blk[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. General 4-Center Shifted-Derivative Quartet Evaluator (Host/Device Serial)
//    Evaluates any Cartesian derivative block `(d_ax[4], d_ay[4], d_az[4])`
//    (`sum(d_ax + d_ay + d_az) <= 2`) from prebuilt `E_bra[3]`, `E_ket[3]`, `R`!
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void accumulate_general_4c_single_deriv_cart_serial_device(
    int la, int lb, int lc, int ld,
    const int d_x[4],
    const int d_y[4],
    const int d_z[4],
    double two_a, double two_b, double two_c, double two_d,
    const double E_bra[3][kGenHermiteEAxisSize],
    const double E_ket[3][kGenHermiteEAxisSize],
    const double* __restrict__ R,
    const ::libaoint::detail::GpuHermiteTables24& H,
    double* __restrict__ Y_tmp,  // [gpu_num_hermite(la + lb + d_x[0]+d_x[1]+d_y[0]+d_y[1]+d_z[0]+d_z[1]) * ncd]
    double* __restrict__ cart_out) noexcept
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncd = nc * nd;

    const int db_x = d_x[0] + d_x[1];
    const int db_y = d_y[0] + d_y[1];
    const int db_z = d_z[0] + d_z[1];
    const int lab_h = la + lb + db_x + db_y + db_z;
    const int nh_bra = gpu_num_hermite(lab_h);

    const int dk_x = d_x[2] + d_x[3];
    const int dk_y = d_y[2] + d_y[3];
    const int dk_z = d_z[2] + d_z[3];

    for (int idx = 0; idx < nh_bra * ncd; ++idx) Y_tmp[idx] = 0.0;

    // Stage 1: Ket contraction `R -> Y_tmp[h_bra, cd]`
    double ex_k_arr[16], ey_k_arr[16], ez_k_arr[16];
    for (int ic = 0; ic < nc; ++ic) {
        const GpuCcaComp cc = gpu_cca_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const GpuCcaComp cd_c = gpu_cca_component(ld, id);
            const int col = ic * nd + id;
            const int tx_max = cc.lx + cd_c.lx + dk_x;
            const int ty_max = cc.ly + cd_c.ly + dk_y;
            const int tz_max = cc.lz + cd_c.lz + dk_z;

            for (int tk = 0; tk <= tx_max; ++tk) {
                ex_k_arr[tk] = eval_gen_hermite_e_deriv_device(
                    E_ket[0], cc.lx, cd_c.lx, d_x[2], d_x[3], two_c, two_d, tk, /*ket_sign=*/true);
            }
            for (int uk = 0; uk <= ty_max; ++uk) {
                ey_k_arr[uk] = eval_gen_hermite_e_deriv_device(
                    E_ket[1], cc.ly, cd_c.ly, d_y[2], d_y[3], two_c, two_d, uk, /*ket_sign=*/true);
            }
            for (int vk = 0; vk <= tz_max; ++vk) {
                ez_k_arr[vk] = eval_gen_hermite_e_deriv_device(
                    E_ket[2], cc.lz, cd_c.lz, d_z[2], d_z[3], two_c, two_d, vk, /*ket_sign=*/true);
            }

            for (int ord = 0; ord <= lab_h; ++ord) {
                for (int tb = ord; tb >= 0; --tb) {
                    for (int ub = ord - tb; ub >= 0; --ub) {
                        const int vb = ord - tb - ub;
                        const int hb = H.index[tb][ub][vb];
                        double acc = 0.0;
                        for (int tk = 0; tk <= tx_max; ++tk) {
                            const double ex = ex_k_arr[tk];
                            if (ex == 0.0) continue;
                            for (int uk = 0; uk <= ty_max; ++uk) {
                                const double exy = ex * ey_k_arr[uk];
                                if (exy == 0.0) continue;
                                const short* idx_v = H.index[tb + tk][ub + uk] + vb;
                                double sz = 0.0;
                                for (int vk = 0; vk <= tz_max; ++vk) {
                                    sz = std::fma(ez_k_arr[vk], R[idx_v[vk]], sz);
                                }
                                acc = std::fma(exy, sz, acc);
                            }
                        }
                        Y_tmp[hb * ncd + col] = acc;
                    }
                }
            }
        }
    }

    // Stage 2: Bra contraction `Y_tmp -> cart_out[ab, cd]`
    double ex_b_arr[16], ey_b_arr[16], ez_b_arr[16];
    for (int ia = 0; ia < na; ++ia) {
        const GpuCcaComp ca = gpu_cca_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const GpuCcaComp cb = gpu_cca_component(lb, ib);
            double* dst_row = cart_out + (ia * nb + ib) * ncd;
            const int tx_max = ca.lx + cb.lx + db_x;
            const int ty_max = ca.ly + cb.ly + db_y;
            const int tz_max = ca.lz + cb.lz + db_z;

            for (int tb = 0; tb <= tx_max; ++tb) {
                ex_b_arr[tb] = eval_gen_hermite_e_deriv_device(
                    E_bra[0], ca.lx, cb.lx, d_x[0], d_x[1], two_a, two_b, tb, /*ket_sign=*/false);
            }
            for (int ub = 0; ub <= ty_max; ++ub) {
                ey_b_arr[ub] = eval_gen_hermite_e_deriv_device(
                    E_bra[1], ca.ly, cb.ly, d_y[0], d_y[1], two_a, two_b, ub, /*ket_sign=*/false);
            }
            for (int vb = 0; vb <= tz_max; ++vb) {
                ez_b_arr[vb] = eval_gen_hermite_e_deriv_device(
                    E_bra[2], ca.lz, cb.lz, d_z[0], d_z[1], two_a, two_b, vb, /*ket_sign=*/false);
            }

            for (int tb = 0; tb <= tx_max; ++tb) {
                const double ex = ex_b_arr[tb];
                if (ex == 0.0) continue;
                for (int ub = 0; ub <= ty_max; ++ub) {
                    const double exy = ex * ey_b_arr[ub];
                    if (exy == 0.0) continue;
                    const short* idx_v = H.index[tb][ub];
                    for (int vb = 0; vb <= tz_max; ++vb) {
                        const double c_b = exy * ez_b_arr[vb];
                        if (c_b == 0.0) continue;
                        const double* y_row = Y_tmp + static_cast<int>(idx_v[vb]) * ncd;
                        for (int col = 0; col < ncd; ++col) {
                            dst_row[col] = std::fma(c_b, y_row[col], dst_row[col]);
                        }
                    }
                }
            }
        }
    }
}

// Scalar dot-product variant of `accumulate_general_4c_single_deriv_cart_serial_device`:
// contracts `(E_bra, E_ket, R)` directly against `W_cart[nab * ncd]` without
// materializing a separate `[nab * ncd]` Cartesian derivative block!
LIBAOINT_GPU_HOST_DEVICE inline double contract_general_4c_single_deriv_weight_serial_device(
    int la, int lb, int lc, int ld,
    const int d_x[4],
    const int d_y[4],
    const int d_z[4],
    double two_a, double two_b, double two_c, double two_d,
    const double E_bra[3][kGenHermiteEAxisSize],
    const double E_ket[3][kGenHermiteEAxisSize],
    const double* __restrict__ R,
    const ::libaoint::detail::GpuHermiteTables24& H,
    const double* __restrict__ W_cart,
    double* __restrict__ Phi_bra) noexcept  // [gpu_num_hermite(la + lb + db)] (<= 455)
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int ncd = nc * nd;

    const int db_x = d_x[0] + d_x[1];
    const int db_y = d_y[0] + d_y[1];
    const int db_z = d_z[0] + d_z[1];
    const int lab_h = la + lb + db_x + db_y + db_z;
    const int nh_bra = gpu_num_hermite(lab_h);

    const int dk_x = d_x[2] + d_x[3];
    const int dk_y = d_y[2] + d_y[3];
    const int dk_z = d_z[2] + d_z[3];

    double ex_arr[16], ey_arr[16], ez_arr[16];
    double total = 0.0;

    // Reverse contraction: for each `cd`, first contract `W_cart[*, cd]` with `E_bra`
    // into `Phi_bra[0 .. nh_bra - 1]`? No: `Phi_bra` would depend on `cd`!
    // Instead, contract `R` with `E_ket` for `cd` into scalar against `Phi_bra_cd`?
    // Even better! Look at the dimensions:
    //   `Phi_ket[h_ket]` (`nh_ket <= nherm(lc + ld + 2) <= 220` for `d2`, `<= 286` for `d1`!):
    //   NO! `R` couples `(tb + tk, ub + uk, vb + vk)`!
    //   Wait: if we contract `W_cart[ab, cd]` over `ab` FIRST for each `cd`, or contract `R` over
    //   `cd` into `Y_bra[h_bra]`? Neither! Look:
    //   `\sum_{ab, cd} W_cart[ab, cd] * \sum_{hb} E_bra(ab, hb) * \sum_{hk} E_ket(cd, hk) * R[hb + hk]`
    //   `= \sum_{hb} \sum_{hk} R[hb + hk] * \sum_{cd} E_ket(cd, hk) * (\sum_{ab} E_bra(ab, hb) * W_cart[ab, cd])`!
    //   WAIT A SECOND!! LOOK AT THAT FACTORIZATION!!
    //   1. `U[hb, cd] = \sum_{ab} E_bra(ab, hb) * W_cart[ab, cd]` DEPENDS ONLY ON `ib` (NOT `ik`!)
    //   2. `M[hb, hk] = \sum_{cd} U[hb, cd] * E_ket(cd, hk)` -> `\sum_{hb, hk} M[hb, hk] * R[hb + hk]`!!
    //   EVEN SIMPLER: in `Phi_bra[0 .. nh_bra - 1]`, for each `cd`:
    //   compute `y_cd[hb] = \sum_{hk} E_ket(cd, hk) * R[hb + hk]`? No, invert the two sums!
    //   Compute `Phi_bra[hb]`? Wait: `Phi_bra` above was `[nh_bra]`, ONLY `455` doubles (`3.6 KB`, fits in registers/stack!):
    //   Wait: `\sum_{ab} E_bra(ab, hb) * W_cart[ab, cd]` varies with `cd`, whereas
    //   `Z_bra[hb] = \sum_{cd} (\sum_{hk} E_ket(cd, hk) R[hb + hk])` STILL needs `cd` inside!
    //   Look! `Z_ab_sum[hb] = \sum_{cd} W_cart[ab, cd] * ...` NO: if we loop `cd = 0 .. ncd - 1`:
    //   Wait — if we loop `hb = 0 .. nh_bra - 1`? No, loop `ia, ib` first to accumulate NOTHING?
    //   Look at the order of loops that uses ONLY `Phi_bra[nh_bra]` (`<= 455` doubles, ZERO `[nh_bra * ncd]` buffer!!):
    //   For each `cd` (`ic, id`):
    //     Compute `w_ket`? No, for fixed `cd`, `W_col[ab] = W_cart[ab * ncd + cd]`.
    //     If we instead loop `cd` FIRST and accumulate `Y_w[hb]`? Wait: `W_cart[ab, cd]` is NOT separable in `(ab, cd)`!
    //     Ah! Because `W_cart[ab, cd]` couples `ab` and `cd`, to separate `ab` and `cd` you contract ONE of them with `W_cart`!
    //     Look how small `U[hb, cd] = \sum_{ab} E_bra(ab, hb) * W_cart[ab, cd]` is:
    //     For `d1` (`la, lb, lc, ld <= 5`, `ncart(5) = 21`): `lab_h <= 11 -> nh_bra <= 364`, `ncd <= 441`!
    //     For `d2` (`la, lb, lc, ld <= 4`, `ncart(4) = 15`): `lab_h <= 10 -> nh_bra <= 286`, `ncd <= 225` (`286 * 225 = 64,350` doubles)!
    //     OR even better with **ZERO large buffer** (`Phi_bra[455]` ONLY!):
    //     Look! Let `KetR[hb, cd]` NOT be stored — instead, for fixed `(tk, uk, vk)` (`nh_ket <= 286`!),
    //     let `K_vec[hk] = \sum_{cd} E_ket(cd, hk) * W_cart[ab, cd]`? Still depends on `ab`!
    //     WAIT A SECOND!! Look at `R[H.index[tb + tk][ub + uk][vb + vk]]`!
    //     `R` ONLY depends on `(T = tb + tk, U = ub + uk, V = vb + vk)` (`nherm(L) <= 2024` for `d1`, `<= 1330` for `d2`)!!
    //     IF YOU ACCUMULATE `Phi_tot[H.index[tb + tk][ub + uk][vb + vk]] += E_bra(ab, tb, ub, vb) * W_cart[ab, cd] * E_ket(cd, tk, uk, vk)`?!
    //     Wait: that ONLY depends on `(ib, ik)`'s `E_bra` and `E_ket` (independent of `R`!), AND if we pass `Y_tmp` of size `[nh_bra * ncd]` (from per-block `d_block_vrr_scratch`), look:
    //     1. `U[hb, cd] = \sum_{ab} E_bra(ab, hb) * W_cart[ab, cd]` is computed **ONCE per `ib`** (OUTSIDE the `ik` loop!!)!
    //     2. Then inside `ik`, for each `cd` and `hk = (tk, uk, vk)`:
    //        `total += E_ket(cd, hk) * (\sum_{hb} U[hb, cd] * R[hb + hk])`!
    //     BINGO!! `U[hb, cd]` (`Phi_bra` buffer of size `nh_bra * ncd`) makes the inner `ik` loop $O(1)$ in `nab` AND needs ZERO extra writes!
    for (int idx = 0; idx < nh_bra * ncd; ++idx) Phi_bra[idx] = 0.0;

    for (int ia = 0; ia < na; ++ia) {
        const GpuCcaComp ca = gpu_cca_component(la, ia);
        for (int ib = 0; ib < nb; ++ib) {
            const GpuCcaComp cb = gpu_cca_component(lb, ib);
            const double* w_row = W_cart + (ia * nb + ib) * ncd;
            const int tx_max = ca.lx + cb.lx + db_x;
            const int ty_max = ca.ly + cb.ly + db_y;
            const int tz_max = ca.lz + cb.lz + db_z;

            for (int tb = 0; tb <= tx_max; ++tb) {
                ex_arr[tb] = eval_gen_hermite_e_deriv_device(
                    E_bra[0], ca.lx, cb.lx, d_x[0], d_x[1], two_a, two_b, tb, /*ket_sign=*/false);
            }
            for (int ub = 0; ub <= ty_max; ++ub) {
                ey_arr[ub] = eval_gen_hermite_e_deriv_device(
                    E_bra[1], ca.ly, cb.ly, d_y[0], d_y[1], two_a, two_b, ub, /*ket_sign=*/false);
            }
            for (int vb = 0; vb <= tz_max; ++vb) {
                ez_arr[vb] = eval_gen_hermite_e_deriv_device(
                    E_bra[2], ca.lz, cb.lz, d_z[0], d_z[1], two_a, two_b, vb, /*ket_sign=*/false);
            }

            for (int tb = 0; tb <= tx_max; ++tb) {
                const double ex = ex_arr[tb];
                if (ex == 0.0) continue;
                for (int ub = 0; ub <= ty_max; ++ub) {
                    const double exy = ex * ey_arr[ub];
                    if (exy == 0.0) continue;
                    const short* idx_v = H.index[tb][ub];
                    for (int vb = 0; vb <= tz_max; ++vb) {
                        const double c_b = exy * ez_arr[vb];
                        if (c_b == 0.0) continue;
                        double* u_row = Phi_bra + static_cast<int>(idx_v[vb]) * ncd;
                        for (int col = 0; col < ncd; ++col) {
                            u_row[col] = std::fma(c_b, w_row[col], u_row[col]);
                        }
                    }
                }
            }
        }
    }

    for (int ic = 0; ic < nc; ++ic) {
        const GpuCcaComp cc = gpu_cca_component(lc, ic);
        for (int id = 0; id < nd; ++id) {
            const GpuCcaComp cd_c = gpu_cca_component(ld, id);
            const int col = ic * nd + id;
            const int tx_max = cc.lx + cd_c.lx + dk_x;
            const int ty_max = cc.ly + cd_c.ly + dk_y;
            const int tz_max = cc.lz + cd_c.lz + dk_z;

            for (int tk = 0; tk <= tx_max; ++tk) {
                ex_arr[tk] = eval_gen_hermite_e_deriv_device(
                    E_ket[0], cc.lx, cd_c.lx, d_x[2], d_x[3], two_c, two_d, tk, /*ket_sign=*/true);
            }
            for (int uk = 0; uk <= ty_max; ++uk) {
                ey_arr[uk] = eval_gen_hermite_e_deriv_device(
                    E_ket[1], cc.ly, cd_c.ly, d_y[2], d_y[3], two_c, two_d, uk, /*ket_sign=*/true);
            }
            for (int vk = 0; vk <= tz_max; ++vk) {
                ez_arr[vk] = eval_gen_hermite_e_deriv_device(
                    E_ket[2], cc.lz, cd_c.lz, d_z[2], d_z[3], two_c, two_d, vk, /*ket_sign=*/true);
            }

            for (int ord = 0; ord <= lab_h; ++ord) {
                for (int tb = ord; tb >= 0; --tb) {
                    for (int ub = ord - tb; ub >= 0; --ub) {
                        const int vb = ord - tb - ub;
                        const int hb = H.index[tb][ub][vb];
                        const double u_val = Phi_bra[hb * ncd + col];
                        if (u_val == 0.0) continue;
                        double acc = 0.0;
                        for (int tk = 0; tk <= tx_max; ++tk) {
                            const double ex = ex_arr[tk];
                            if (ex == 0.0) continue;
                            for (int uk = 0; uk <= ty_max; ++uk) {
                                const double exy = ex * ey_arr[uk];
                                if (exy == 0.0) continue;
                                const short* idx_v = H.index[tb + tk][ub + uk] + vb;
                                double sz = 0.0;
                                for (int vk = 0; vk <= tz_max; ++vk) {
                                    sz = std::fma(ez_arr[vk], R[idx_v[vk]], sz);
                                }
                                acc = std::fma(exy, sz, acc);
                            }
                        }
                        total = std::fma(u_val, acc, total);
                    }
                }
            }
        }
    }
    return total;
}

// ---------------------------------------------------------------------------
// Complete Host/Device Serial Evaluators for General Two-Body 4c & 3c
// (`d0`, `d1`, `d2`) into AO basis tensors `[nsets, dim0, dim1, ...]`
// ---------------------------------------------------------------------------

// Evaluates one 4-centre `d0` AO shell quartet `[dim_a, dim_b, dim_c, dim_d]`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_4c_d0_ao_quartet_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    const GpuRysPreparedPair* __restrict__ bra_pp,
    int n_bra_pp,
    const GpuRysPreparedPair* __restrict__ ket_pp,
    int n_ket_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,      // [gpu_num_hermite(la+lb+lc+ld)] (<= 2925)
    double* __restrict__ Y_buf,      // [gpu_num_hermite(la+lb) * ncart(lc)*ncart(ld)]
    double* __restrict__ cart_buf0,  // [ncart4]
    double* __restrict__ cart_buf1,  // [ncart4]
    double* __restrict__ ao_out) noexcept
{
    const int dim_a = gpu_axis_output_dim(la, ma);
    const int dim_b = gpu_axis_output_dim(lb, mb);
    const int dim_c = gpu_axis_output_dim(lc, mc);
    const int dim_d = gpu_axis_output_dim(ld, md);
    const int ao_sz = dim_a * dim_b * dim_c * dim_d;

    if (n_bra_pp <= 0 || n_ket_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int k = 0; k < ao_sz; ++k) ao_out[k] = 0.0;
        return;
    }

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    for (int k = 0; k < ncart4; ++k) cart_buf0[k] = 0.0;

    const int L = la + lb + lc + ld;
    const int zero4[4] = {0, 0, 0, 0};
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ib = 0; ib < n_bra_pp; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(
                la, lb, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], E_bra[ax]);
        }
        for (int ik = 0; ik < n_ket_pp; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lc, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }
            accumulate_general_4c_single_deriv_cart_serial_device(
                la, lb, lc, ld, zero4, zero4, zero4,
                bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                E_bra, E_ket, R_buf, H, Y_buf, cart_buf0);
        }
    }

    const double* ao = transform_quartet_4axis_small_device(
        la, lb, lc, ld, ma, mb, mc, md, *tables.fused_xform, cart_buf0, cart_buf1);
    for (int k = 0; k < ao_sz; ++k) ao_out[k] = prescale * ao[k];
}

// Evaluates all 12 4-centre `d1` AO shell-quartet derivative blocks
// `[12, dim_a, dim_b, dim_c, dim_d]` (omitting slot 3 via translational invariance).
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_4c_d1_ao_quartet_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    const GpuRysPreparedPair* __restrict__ bra_pp,
    int n_bra_pp,
    const GpuRysPreparedPair* __restrict__ ket_pp,
    int n_ket_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,       // [gpu_num_hermite(la+lb+lc+ld+1)] (<= 2024)
    double* __restrict__ Y_buf,       // [gpu_num_hermite(la+lb+1) * ncart(lc)*ncart(ld)]
    double* __restrict__ cart_9_buf,  // [9 * ncart4]
    double* __restrict__ xform_buf,   // [ncart4]
    double* __restrict__ ao_12_out,   // [12 * ao_sz]
    std::size_t set_stride) noexcept
{
    const int dim_a = gpu_axis_output_dim(la, ma);
    const int dim_b = gpu_axis_output_dim(lb, mb);
    const int dim_c = gpu_axis_output_dim(lc, mc);
    const int dim_d = gpu_axis_output_dim(ld, md);
    const std::size_t ao_sz =
        static_cast<std::size_t>(dim_a) * dim_b * dim_c * dim_d;

    if (n_bra_pp <= 0 || n_ket_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int s = 0; s < 12; ++s) {
            double* dst = ao_12_out + static_cast<std::size_t>(s) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = 0.0;
        }
        return;
    }

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    for (int k = 0; k < 9 * ncart4; ++k) cart_9_buf[k] = 0.0;

    const int L = la + lb + lc + ld + 1;
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ib = 0; ib < n_bra_pp; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(
                la + 1, lb + 1, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], E_bra[ax]);
        }
        for (int ik = 0; ik < n_ket_pp; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lc + 1, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }

            for (int pos = 0; pos < 3; ++pos) {
                for (int ax = 0; ax < 3; ++ax) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    if (ax == 0) dx[pos] = 1;
                    else if (ax == 1) dy[pos] = 1;
                    else dz[pos] = 1;

                    accumulate_general_4c_single_deriv_cart_serial_device(
                        la, lb, lc, ld, dx, dy, dz,
                        bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                        E_bra, E_ket, R_buf, H, Y_buf,
                        cart_9_buf + (3 * pos + ax) * ncart4);
                }
            }
        }
    }

    for (int s = 0; s < 9; ++s) {
        const double* ao = transform_quartet_4axis_small_device(
            la, lb, lc, ld, ma, mb, mc, md, *tables.fused_xform,
            cart_9_buf + s * ncart4, xform_buf);
        double* dst = ao_12_out + static_cast<std::size_t>(s) * set_stride;
        for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = prescale * ao[k];
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* d0 = ao_12_out + static_cast<std::size_t>(0 + ax) * set_stride;
        const double* d1 = ao_12_out + static_cast<std::size_t>(3 + ax) * set_stride;
        const double* d2 = ao_12_out + static_cast<std::size_t>(6 + ax) * set_stride;
        double* d3 = ao_12_out + static_cast<std::size_t>(9 + ax) * set_stride;
        for (std::size_t k = 0; k < ao_sz; ++k) {
            d3[k] = -(d0[k] + d1[k] + d2[k]);
        }
    }
}

// Evaluates all 78 upper-triangle 4-centre `d2` AO shell-quartet blocks
// `[78, dim_a, dim_b, dim_c, dim_d]` (evaluating the 45 blocks on centers 0..2
// and recovering the 33 blocks involving center 3 via translational invariance).
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_4c_d2_ao_quartet_serial_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    const GpuRysPreparedPair* __restrict__ bra_pp,
    int n_bra_pp,
    const GpuRysPreparedPair* __restrict__ ket_pp,
    int n_ket_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,        // [gpu_num_hermite(la+lb+lc+ld+2)] (<= 1330)
    double* __restrict__ Y_buf,        // [gpu_num_hermite(la+lb+2) * ncart(lc)*ncart(ld)]
    double* __restrict__ cart_45_buf,  // [45 * ncart4]
    double* __restrict__ xform_buf,    // [ncart4]
    double* __restrict__ ao_78_out,    // [78 * set_stride]
    std::size_t set_stride) noexcept
{
    const int dim_a = gpu_axis_output_dim(la, ma);
    const int dim_b = gpu_axis_output_dim(lb, mb);
    const int dim_c = gpu_axis_output_dim(lc, mc);
    const int dim_d = gpu_axis_output_dim(ld, md);
    const std::size_t ao_sz =
        static_cast<std::size_t>(dim_a) * dim_b * dim_c * dim_d;

    if (n_bra_pp <= 0 || n_ket_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int s = 0; s < 78; ++s) {
            double* dst = ao_78_out + static_cast<std::size_t>(s) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = 0.0;
        }
        return;
    }

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    for (int k = 0; k < 45 * ncart4; ++k) cart_45_buf[k] = 0.0;

    const int L = la + lb + lc + ld + 2;
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ib = 0; ib < n_bra_pp; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(
                la + 2, lb + 2, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], E_bra[ax]);
        }
        for (int ik = 0; ik < n_ket_pp; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lc + 2, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }

            int b45 = 0;
            for (int p = 0; p < 9; ++p) {
                for (int q = p; q < 9; ++q, ++b45) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    const int pos_p = p / 3, ax_p = p % 3;
                    const int pos_q = q / 3, ax_q = q % 3;
                    if (ax_p == 0) ++dx[pos_p];
                    else if (ax_p == 1) ++dy[pos_p];
                    else ++dz[pos_p];
                    if (ax_q == 0) ++dx[pos_q];
                    else if (ax_q == 1) ++dy[pos_q];
                    else ++dz[pos_q];

                    accumulate_general_4c_single_deriv_cart_serial_device(
                        la, lb, lc, ld, dx, dy, dz,
                        bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                        E_bra, E_ket, R_buf, H, Y_buf,
                        cart_45_buf + b45 * ncart4);
                }
            }
        }
    }

    int b45 = 0;
    for (int p = 0; p < 9; ++p) {
        for (int q = p; q < 9; ++q, ++b45) {
            const double* ao = transform_quartet_4axis_small_device(
                la, lb, lc, ld, ma, mb, mc, md, *tables.fused_xform,
                cart_45_buf + b45 * ncart4, xform_buf);
            const int s78 = gpu_tri_index(12, p, q);
            double* dst = ao_78_out + static_cast<std::size_t>(s78) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = prescale * ao[k];
        }
    }

    // Recover `p < 9, 9 <= q < 12` (`H_{p, 9+ax} = -(H_{p, 0+ax} + H_{p, 3+ax} + H_{p, 6+ax})`)
    auto get_kept = [&](int c1, int c2) -> const double* {
        const int lo = (c1 < c2) ? c1 : c2;
        const int hi = (c1 < c2) ? c2 : c1;
        return ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, lo, hi)) * set_stride;
    };
    for (int p = 0; p < 9; ++p) {
        for (int ax2 = 0; ax2 < 3; ++ax2) {
            const int q = 9 + ax2;
            const double* s0 = get_kept(p, 0 + ax2);
            const double* s1 = get_kept(p, 3 + ax2);
            const double* s2 = get_kept(p, 6 + ax2);
            double* dst = ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) {
                dst[k] = -(s0[k] + s1[k] + s2[k]);
            }
        }
    }
    // Recover `9 <= p <= q < 12` (`H_{9+ax1, 9+ax2} = -(H_{0+ax1, 9+ax2} + H_{3+ax1, 9+ax2} + H_{6+ax1, 9+ax2})`)
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        const int p = 9 + ax1;
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const int q = 9 + ax2;
            const double* r0 = ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, 0 + ax1, q)) * set_stride;
            const double* r1 = ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, 3 + ax1, q)) * set_stride;
            const double* r2 = ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, 6 + ax1, q)) * set_stride;
            double* dst = ao_78_out + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) {
                dst[k] = -(r0[k] + r1[k] + r2[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3-Centre General Kernel Triplet Evaluators (`(P, unit | o1, o2)` in canonical
// `[dim_P, dim_o1, dim_o2]` order; caller transposes when `BraKet::xx_xs`!).
// Exploits `PA = PB = 0` on `(P, unit)` and never differentiates `P` (`d1`/`d2`
// differentiate only `o1` and `o2` and recover `P` by translational invariance!).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_3c_d0_canonical_serial_device(
    int lp, int lo1, int lo2,
    GpuAxisMode mp, GpuAxisMode mo1, GpuAxisMode mo2,
    const GpuRysPreparedPair* __restrict__ aux_pp,
    int n_aux_pp,
    const GpuRysPreparedPair* __restrict__ obs_pp,
    int n_obs_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,      // [gpu_num_hermite(lp+lo1+lo2)] (<= 1540)
    double* __restrict__ Y_buf,      // [gpu_num_hermite(lp) * ncart(lo1)*ncart(lo2)]
    double* __restrict__ cart_buf0,  // [ncart(lp)*ncart(lo1)*ncart(lo2)]
    double* __restrict__ cart_buf1,  // [ncart(lp)*ncart(lo1)*ncart(lo2)]
    double* __restrict__ ao_out) noexcept  // [dim_p, dim_o1, dim_o2]
{
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int dim_1 = gpu_axis_output_dim(lo1, mo1);
    const int dim_2 = gpu_axis_output_dim(lo2, mo2);
    const int ao_sz = dim_p * dim_1 * dim_2;

    if (n_aux_pp <= 0 || n_obs_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int k = 0; k < ao_sz; ++k) ao_out[k] = 0.0;
        return;
    }

    const int ncart3 = gpu_ncart(lp) * gpu_ncart(lo1) * gpu_ncart(lo2);
    for (int k = 0; k < ncart3; ++k) cart_buf0[k] = 0.0;

    const int L = lp + lo1 + lo2;
    const int zero4[4] = {0, 0, 0, 0};
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ip = 0; ip < n_aux_pp; ++ip) {
        const GpuRysPreparedPair bp = aux_pp[ip];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, E_bra[ax]);
        }
        for (int ik = 0; ik < n_obs_pp; ++ik) {
            const GpuRysPreparedPair kp = obs_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lo1, lo2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }
            accumulate_general_4c_single_deriv_cart_serial_device(
                lp, 0, lo1, lo2, zero4, zero4, zero4,
                bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                E_bra, E_ket, R_buf, H, Y_buf, cart_buf0);
        }
    }

    const double* ao = transform_3c_axes_serial_device(
        lp, lo1, lo2, mp, mo1, mo2, prescale, *tables.fused_xform, cart_buf0, cart_buf1);
    if (ao != ao_out) {
        for (int k = 0; k < ao_sz; ++k) ao_out[k] = ao[k];
    }
}

// Evaluates all 9 canonical 3-centre `d1` AO blocks `[9, dim_P, dim_o1, dim_o2]`
// in center order `(P_x, P_y, P_z, o1_x, o1_y, o1_z, o2_x, o2_y, o2_z)`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_3c_d1_canonical_serial_device(
    int lp, int lo1, int lo2,
    GpuAxisMode mp, GpuAxisMode mo1, GpuAxisMode mo2,
    const GpuRysPreparedPair* __restrict__ aux_pp,
    int n_aux_pp,
    const GpuRysPreparedPair* __restrict__ obs_pp,
    int n_obs_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,       // [gpu_num_hermite(lp+lo1+lo2+1)] (<= 1140)
    double* __restrict__ Y_buf,       // [gpu_num_hermite(lp) * ncart(lo1)*ncart(lo2)]
    double* __restrict__ cart_6_buf,  // [6 * ncart3]
    double* __restrict__ xform_buf,   // [ncart3]
    double* __restrict__ ao_9_out,    // [9 * set_stride]
    std::size_t set_stride) noexcept
{
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int dim_1 = gpu_axis_output_dim(lo1, mo1);
    const int dim_2 = gpu_axis_output_dim(lo2, mo2);
    const std::size_t ao_sz =
        static_cast<std::size_t>(dim_p) * dim_1 * dim_2;

    if (n_aux_pp <= 0 || n_obs_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int s = 0; s < 9; ++s) {
            double* dst = ao_9_out + static_cast<std::size_t>(s) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = 0.0;
        }
        return;
    }

    const int ncart3 = gpu_ncart(lp) * gpu_ncart(lo1) * gpu_ncart(lo2);
    for (int k = 0; k < 6 * ncart3; ++k) cart_6_buf[k] = 0.0;

    const int L = lp + lo1 + lo2 + 1;
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ip = 0; ip < n_aux_pp; ++ip) {
        const GpuRysPreparedPair bp = aux_pp[ip];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, E_bra[ax]);
        }
        for (int ik = 0; ik < n_obs_pp; ++ik) {
            const GpuRysPreparedPair kp = obs_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lo1 + 1, lo2 + 1, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }

            // Differentiate only ket positions 2 (`o1`) and 3 (`o2`) -> 6 blocks
            for (int kpos = 0; kpos < 2; ++kpos) {
                for (int ax = 0; ax < 3; ++ax) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    if (ax == 0) dx[2 + kpos] = 1;
                    else if (ax == 1) dy[2 + kpos] = 1;
                    else dz[2 + kpos] = 1;

                    accumulate_general_4c_single_deriv_cart_serial_device(
                        lp, 0, lo1, lo2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        E_bra, E_ket, R_buf, H, Y_buf,
                        cart_6_buf + (3 * kpos + ax) * ncart3);
                }
            }
        }
    }

    for (int s = 0; s < 6; ++s) {
        const double* ao = transform_3c_axes_serial_device(
            lp, lo1, lo2, mp, mo1, mo2, prescale, *tables.fused_xform,
            cart_6_buf + s * ncart3, xform_buf);
        double* dst = ao_9_out + static_cast<std::size_t>(3 + s) * set_stride;
        for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = ao[k];
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* d_o1 = ao_9_out + static_cast<std::size_t>(3 + ax) * set_stride;
        const double* d_o2 = ao_9_out + static_cast<std::size_t>(6 + ax) * set_stride;
        double* d_p = ao_9_out + static_cast<std::size_t>(0 + ax) * set_stride;
        for (std::size_t k = 0; k < ao_sz; ++k) {
            d_p[k] = -(d_o1[k] + d_o2[k]);
        }
    }
}

// Evaluates all 45 canonical 3-centre `d2` upper-triangle AO blocks
// `[45, dim_P, dim_o1, dim_o2]` in 9-coordinate order `(P_xyz, o1_xyz, o2_xyz)`.
LIBAOINT_GPU_HOST_DEVICE inline void eval_general_3c_d2_canonical_serial_device(
    int lp, int lo1, int lo2,
    GpuAxisMode mp, GpuAxisMode mo1, GpuAxisMode mo2,
    const GpuRysPreparedPair* __restrict__ aux_pp,
    int n_aux_pp,
    const GpuRysPreparedPair* __restrict__ obs_pp,
    int n_obs_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,        // [gpu_num_hermite(lp+lo1+lo2+2)] (<= 816)
    double* __restrict__ Y_buf,        // [gpu_num_hermite(lp) * ncart(lo1)*ncart(lo2)]
    double* __restrict__ cart_21_buf,  // [21 * ncart3]
    double* __restrict__ xform_buf,    // [ncart3]
    double* __restrict__ ao_45_out,    // [45 * set_stride]
    std::size_t set_stride) noexcept
{
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int dim_1 = gpu_axis_output_dim(lo1, mo1);
    const int dim_2 = gpu_axis_output_dim(lo2, mo2);
    const std::size_t ao_sz =
        static_cast<std::size_t>(dim_p) * dim_1 * dim_2;

    if (n_aux_pp <= 0 || n_obs_pp <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int s = 0; s < 45; ++s) {
            double* dst = ao_45_out + static_cast<std::size_t>(s) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = 0.0;
        }
        return;
    }

    const int ncart3 = gpu_ncart(lp) * gpu_ncart(lo1) * gpu_ncart(lo2);
    for (int k = 0; k < 21 * ncart3; ++k) cart_21_buf[k] = 0.0;

    const int L = lp + lo1 + lo2 + 2;
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ip = 0; ip < n_aux_pp; ++ip) {
        const GpuRysPreparedPair bp = aux_pp[ip];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, E_bra[ax]);
        }
        for (int ik = 0; ik < n_obs_pp; ++ik) {
            const GpuRysPreparedPair kp = obs_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    lo1 + 2, lo2 + 2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }

            // 21 upper-triangle blocks over the 6 orbital coordinates `3..8` (`o1_xyz, o2_xyz`)
            int b21 = 0;
            for (int p = 0; p < 6; ++p) {
                for (int q = p; q < 6; ++q, ++b21) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    const int pos_p = 2 + (p / 3), ax_p = p % 3;
                    const int pos_q = 2 + (q / 3), ax_q = q % 3;
                    if (ax_p == 0) ++dx[pos_p];
                    else if (ax_p == 1) ++dy[pos_p];
                    else ++dz[pos_p];
                    if (ax_q == 0) ++dx[pos_q];
                    else if (ax_q == 1) ++dy[pos_q];
                    else ++dz[pos_q];

                    accumulate_general_4c_single_deriv_cart_serial_device(
                        lp, 0, lo1, lo2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        E_bra, E_ket, R_buf, H, Y_buf,
                        cart_21_buf + b21 * ncart3);
                }
            }
        }
    }

    int b21 = 0;
    for (int p = 0; p < 6; ++p) {
        for (int q = p; q < 6; ++q, ++b21) {
            const double* ao = transform_3c_axes_serial_device(
                lp, lo1, lo2, mp, mo1, mo2, prescale, *tables.fused_xform,
                cart_21_buf + b21 * ncart3, xform_buf);
            const int s45 = gpu_tri_index(9, 3 + p, 3 + q);
            double* dst = ao_45_out + static_cast<std::size_t>(s45) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) dst[k] = ao[k];
        }
    }

    auto get_obs = [&](int c1, int c2) -> const double* {
        const int lo = (c1 < c2) ? c1 : c2;
        const int hi = (c1 < c2) ? c2 : c1;
        return ao_45_out + static_cast<std::size_t>(gpu_tri_index(9, lo, hi)) * set_stride;
    };
    // Recover `0 <= p < 3, 3 <= q < 9` (`H_{ax, q} = -(H_{3+ax, q} + H_{6+ax, q})`)
    for (int ax = 0; ax < 3; ++ax) {
        for (int q = 3; q < 9; ++q) {
            const double* s1 = get_obs(3 + ax, q);
            const double* s2 = get_obs(6 + ax, q);
            double* dst = ao_45_out + static_cast<std::size_t>(gpu_tri_index(9, ax, q)) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) {
                dst[k] = -(s1[k] + s2[k]);
            }
        }
    }
    // Recover `0 <= p <= q < 3` (`H_{ax1, ax2} = -(H_{ax1, 3+ax2} + H_{ax1, 6+ax2})`)
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const double* r1 = ao_45_out + static_cast<std::size_t>(gpu_tri_index(9, ax1, 3 + ax2)) * set_stride;
            const double* r2 = ao_45_out + static_cast<std::size_t>(gpu_tri_index(9, ax1, 6 + ax2)) * set_stride;
            double* dst = ao_45_out + static_cast<std::size_t>(gpu_tri_index(9, ax1, ax2)) * set_stride;
            for (std::size_t k = 0; k < ao_sz; ++k) {
                dst[k] = -(r1[k] + r2[k]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal GPU dispatch declarations (`src/gpu/general_2body.cu`)
// ---------------------------------------------------------------------------

void general_compute2c_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta);

void general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta);

void general_contract_fock_deriv1_batch_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_4c_half_transform_bra_shell_range_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_or_d,
    std::size_t nmo_ket1,
    const double* C_ket2_or_d,
    std::size_t nmo_ket2,
    double* half_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_4c_mo_transform_bra_mo_range_gpu(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_or_d,
    std::size_t nmo_1,
    const double* C2_or_d,
    std::size_t nmo_2,
    const double* C3_or_d,
    std::size_t nmo_3,
    const double* C4_or_d,
    std::size_t nmo_4,
    double* eri_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_2c_deriv1_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_2c_deriv2_gpu(
    const Evaluator& ev,
    const double* D_aux,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_2c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch_or_d,
    double* v_aux_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope);

void general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch_or_d,
    double* J_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_deriv1_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv2_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms);

void general_contract_3c_deriv1_from_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_or_d,
    std::size_t nmo_bra,
    const double* C_ket_or_d,
    std::size_t nmo_ket,
    double* B_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_or_d,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_deriv1_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_deriv2_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_mo_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_half_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff);

void general_contract_3c_ri_exchange_deriv1_coord_range_gpu(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff);

}  // namespace libaoint::gpu::detail
