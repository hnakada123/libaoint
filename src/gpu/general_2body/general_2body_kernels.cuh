// SPDX-License-Identifier: Apache-2.0
//
// Host/device McMurchie-Davidson tetrahedral Hermite building blocks for all
// general isotropic two-body operators (`delta`, `cgtg`, `cgtg_x_coulomb`,
// `delcgtg2`, `r12`, `stg`, `stg_x_coulomb` / `yukawa`, and arbitrary multi-term
// `GpuKernelTerm` combinations) across 2-centre (`BraKet::xs_xs`), 3-centre
// (`BraKet::xs_xx`, `BraKet::xx_xs`), and 4-centre (`BraKet::xx_xx`) integrals
// and their 1st and 2nd nuclear derivatives (`deriv_order` in `{0, 1, 2}`).

#pragma once

#include "core/ao_transform.cuh"
#include "core/device_tables.cuh"
#include "core/fock_types.cuh"
#include "general_2body/general_2body_drivers.hpp"
#include "core/hermite_e_1d.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)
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
// ---------------------------------------------------------------------------
// 1. Block-Cooperative 2-Centre General Kernel Pair Evaluator (`(P | Q)`, `d0..d2`)
//    Exploits `PA = PB = QC = QD = 0` parity sparsity and translational invariance,
//    using caller shared memory (`s_Ep_ax[351]`, `s_Eq_ax[351]`, `s_G[26]`) with
//    zero per-thread local-memory array spills.
// ---------------------------------------------------------------------------
__device__ inline void eval_general_2c_pair_blocks_block_device(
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
    double* __restrict__ s_R,         // [gpu_num_hermite(lp + lq + deriv_order)] (<= 680)
    double* __restrict__ s_Ep_ax,     // [kGenHermiteEAxisSize] (351)
    double* __restrict__ s_Eq_ax,     // [kGenHermiteEAxisSize] (351)
    double* __restrict__ s_G,         // [kGpuMaxHermiteOrder + 1] (26)
    double* __restrict__ Y_buf,       // [gpu_num_hermite(lp + deriv_order) * gpu_ncart(lq)] (<= 4320)
    double* __restrict__ s_cart0,     // [gpu_ncart(lp) * gpu_ncart(lq)] (<= 1296)
    double* __restrict__ s_cart1,     // [gpu_ncart(lp) * gpu_ncart(lq)] (<= 1296)
    double* __restrict__ ao_out,      // [n_unique_blocks, dim_p, dim_q]
    std::size_t block_stride) noexcept
{
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const int dim_p = gpu_axis_output_dim(lp, mp);
    const int dim_q = gpu_axis_output_dim(lq, mq);
    const std::size_t ao_sz = static_cast<std::size_t>(dim_p) * static_cast<std::size_t>(dim_q);
    const int n_ublk = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 3 : 6);

    if (n_p_prims <= 0 || n_q_prims <= 0 || nterms <= 0 || prescale == 0.0) {
        for (int b = 0; b < n_ublk; ++b) {
            double* dst = ao_out + static_cast<std::size_t>(b) * block_stride;
            for (std::size_t k = static_cast<std::size_t>(tid); k < ao_sz; k += bdim) {
                dst[k] = 0.0;
            }
        }
        __syncthreads();
        return;
    }

    const int np = gpu_ncart(lp);
    const int nq = gpu_ncart(lq);
    const int L = lp + lq + deriv_order;
    const int lp_h = lp + deriv_order;
    const int nh_p = gpu_num_hermite(lp_h);
    const auto& H = *tables.hermite24;
    const auto& ftab = *tables.fused_xform;
    const std::uint8_t* tuv165 = tables.hermite_tuv165;

    static constexpr int kShiftsD0[1][3] = {{0, 0, 0}};
    static constexpr int kShiftsD1[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static constexpr int kShiftsD2[6][3] = {
        {2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}};
    const int (*shifts)[3] =
        (deriv_order == 0) ? kShiftsD0 : ((deriv_order == 1) ? kShiftsD1 : kShiftsD2);

    const int y_tot = nh_p * nq;
    const int cart_tot = np * nq;

    for (int ip = 0; ip < n_p_prims; ++ip) {
        const GpuRysPreparedPair bp = p_prims[ip];
        for (int idx = tid; idx < y_tot; idx += bdim) Y_buf[idx] = 0.0;
        if (tid == 0) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_Ep_ax);
        }
        __syncthreads();

        for (int iq = 0; iq < n_q_prims; ++iq) {
            const GpuRysPreparedPair kp = q_prims[iq];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            if (tid == 0) {
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                eval_kernel_terms_core_device(
                    terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                    tables, s_G);
            }
            if (tid == 1 || bdim == 1) {
                build_gen_hermite_e_axis_device(lq, 0, kp.half_inv, 0.0, 0.0, s_Eq_ax);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            for (int idx = tid; idx < y_tot; idx += bdim) {
                const int hp = idx / nq;
                const int cq = idx % nq;
                const int tp = static_cast<int>(tuv165[3 * hp + 0]);
                const int up = static_cast<int>(tuv165[3 * hp + 1]);
                const int vp = static_cast<int>(tuv165[3 * hp + 2]);
                const GpuCcaComp comp_q = gpu_cca_component(lq, cq);
                const int qx = comp_q.lx, qy = comp_q.ly, qz = comp_q.lz;

                double sum = 0.0;
                for (int tq = (qx & 1); tq <= qx; tq += 2) {
                    const double ex =
                        ((tq & 1) ? -1.0 : 1.0) * s_Eq_ax[gen_hermite_e_offset(qx, 0, tq)];
                    for (int uq = (qy & 1); uq <= qy; uq += 2) {
                        const double exy =
                            ex * (((uq & 1) ? -1.0 : 1.0) *
                                  s_Eq_ax[gen_hermite_e_offset(qy, 0, uq)]);
                        const short* idx_v = H.index[tp + tq][up + uq] + vp;
                        double sz = 0.0;
                        for (int vq = (qz & 1); vq <= qz; vq += 2) {
                            const double ez =
                                ((vq & 1) ? -1.0 : 1.0) *
                                s_Eq_ax[gen_hermite_e_offset(qz, 0, vq)];
                            sz = std::fma(ez, s_R[idx_v[vq]], sz);
                        }
                        sum = std::fma(exy, sz, sum);
                    }
                }
                Y_buf[idx] += sum;
            }
            __syncthreads();
        }

        for (int b = 0; b < n_ublk; ++b) {
            const int dt = shifts[b][0];
            const int du = shifts[b][1];
            const int dv = shifts[b][2];
            for (int idx = tid; idx < cart_tot; idx += bdim) {
                const int cp = idx / nq;
                const int cq = idx % nq;
                const GpuCcaComp comp_p = gpu_cca_component(lp, cp);
                const int px_c = comp_p.lx, py_c = comp_p.ly, pz_c = comp_p.lz;
                double val = 0.0;
                for (int tp = (px_c & 1); tp <= px_c; tp += 2) {
                    const double ex = s_Ep_ax[gen_hermite_e_offset(px_c, 0, tp)];
                    for (int up = (py_c & 1); up <= py_c; up += 2) {
                        const double exy = ex * s_Ep_ax[gen_hermite_e_offset(py_c, 0, up)];
                        for (int vp = (pz_c & 1); vp <= pz_c; vp += 2) {
                            const double c_p = exy * s_Ep_ax[gen_hermite_e_offset(pz_c, 0, vp)];
                            const int hp = H.index[tp + dt][up + du][vp + dv];
                            val = std::fma(c_p, Y_buf[hp * nq + cq], val);
                        }
                    }
                }
                s_cart0[idx] = val;
            }
            __syncthreads();

            const double* ao_blk = block_transform_2axis_scaled_device(
                lp, lq, mp, mq, prescale, ftab, s_cart0, s_cart1);
            double* out_dst = ao_out + static_cast<std::size_t>(b) * block_stride;
            if (ip == 0) {
                for (std::size_t k = static_cast<std::size_t>(tid); k < ao_sz; k += bdim) {
                    out_dst[k] = ao_blk[k];
                }
            } else {
                for (std::size_t k = static_cast<std::size_t>(tid); k < ao_sz; k += bdim) {
                    out_dst[k] += ao_blk[k];
                }
            }
            __syncthreads();
        }
    }
}
#endif

}  // namespace libaoint::gpu::detail
