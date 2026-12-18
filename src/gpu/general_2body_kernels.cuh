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
        if (i == 0 && j == 0 && t == 0) {
            const double g_a = two_a * E_ax[gen_hermite_e_offset(1, 0, 0)];
            v = std::fma(g_a, g_a, -(two_a * two_b * E_ax[gen_hermite_e_offset(1, 0, 1)]));
        } else {
            v = (two_a * two_a) * E_ax[gen_hermite_e_offset(i + 2, j, t)];
            if (t <= ij) {
                v -= (two_a * static_cast<double>(2 * i + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
            }
            if (i >= 2 && t <= ij - 2) {
                v += static_cast<double>(i * (i - 1)) * E_ax[gen_hermite_e_offset(i - 2, j, t)];
            }
        }
    } else if (d1 == 0 && d2 == 2) {
        if (i == 0 && j == 0 && t == 0) {
            const double g_b = two_b * E_ax[gen_hermite_e_offset(0, 1, 0)];
            v = std::fma(g_b, g_b, -(two_a * two_b * E_ax[gen_hermite_e_offset(0, 1, 1)]));
        } else {
            v = (two_b * two_b) * E_ax[gen_hermite_e_offset(i, j + 2, t)];
            if (t <= ij) {
                v -= (two_b * static_cast<double>(2 * j + 1)) * E_ax[gen_hermite_e_offset(i, j, t)];
            }
            if (j >= 2 && t <= ij - 2) {
                v += static_cast<double>(j * (j - 1)) * E_ax[gen_hermite_e_offset(i, j - 2, t)];
            }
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
