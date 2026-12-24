// SPDX-License-Identifier: Apache-2.0
//
// AO-Hermite McMurchie-Davidson 4-centre 2nd nuclear derivative Hessian
// contraction kernels (2-warp and block-cooperative) and host launcher.

#include "eri4c/deriv2_hermite.hpp"

#include "eri4c/deriv2_kernels.cuh"
#include "core/deriv_hermite_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

namespace {

// ---------------------------------------------------------------------------
// 3. 2-Warp (`64` threads = 2 quartets/block) AO-Hermite `deriv2` kernel
//    (`la..ld <= 2`, `dim_bra * dim_ket <= 625`, packed SMEM `s_H_warp[2][45]`,
//     `< 47.2 KB` shared memory -> 2 blocks/SM!).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv2WarpBufCap = 650;
inline constexpr int kDeriv2WarpD1InCap = 350;
inline constexpr int kDeriv2WarpScratchCap = 1056;

__device__ inline void eval_deriv2_outer_pass_warp_w_device(
    int lane,
    bool ket_outer,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double* __restrict__ s_H) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2WarpBufCap / dim_in;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const double op_cx = o_pp[io].center[0];
        const double op_cy = o_pp[io].center[1];
        const double op_cz = o_pp[io].center[2];
        const double op_zeta = o_pp[io].zeta;
        const double op_hinv = o_pp[io].half_inv;
        const double op_pref = o_pp[io].pref;
        const double op_ta1 = o_pp[io].two_alpha_a;
        const double op_ta2 = o_pp[io].two_alpha_b;
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - i_pp[ii].center[0],
                    op_cy - i_pp[ii].center[1],
                    op_cz - i_pp[ii].center[2],
                };
                const double ip_zeta = i_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<32>(
                    lane, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncwarp(kFullMask);
            }

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * kGenHermiteEAxisSize);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    if (tp >= 2) my_cm6[0] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 2, up, vp) * dim_out + ao), u_val, my_cm6[0]);
                    if (tp >= 1 && up >= 1) my_cm6[1] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up - 1, vp) * dim_out + ao), u_val, my_cm6[1]);
                    if (tp >= 1 && vp >= 1) my_cm6[2] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp - 1, up, vp - 1) * dim_out + ao), u_val, my_cm6[2]);
                    if (up >= 2) my_cm6[3] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 2, vp) * dim_out + ao), u_val, my_cm6[3]);
                    if (up >= 1 && vp >= 1) my_cm6[4] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up - 1, vp - 1) * dim_out + ao), u_val, my_cm6[4]);
                    if (vp >= 2) my_cm6[5] = std::fma(gpu_ldg(g_e_out + gpu_hermite_index(tp, up, vp - 2) * dim_out + ao), u_val, my_cm6[5]);
                }

                if (want_d_out) {
                    const double uv = op_pref * u_val;
                    double d2_6[6], dcm_9[9];
                    eval_pair_csr_d2_and_cm_device(
                        ao / do2, ao % do2, tp, up, vp,
                        d1_f, d2_f, op_ta1, op_ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                        d2_6, dcm_9);
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < 6; ++k) my_oa2_6[k] = std::fma(uv, d2_6[k], my_oa2_6[k]);
                    LIBAOINT_GPU_UNROLL
                    for (int k = 0; k < 9; ++k) my_oacm[k] = std::fma(uv, dcm_9[k], my_oacm[k]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    if (want_cm) {
        double* dst_cm = s_H + kDeriv2HOffCm;
        for (int k = 0; k < 6; ++k) {
            const double v = warp_reduce_sum_f64(my_cm6[k]);
            if (lane == 0) dst_cm[k] = v;
        }
    }
    if (want_d_out) {
        double* dst_aa = s_H + (ket_outer ? kDeriv2HOffKaa : kDeriv2HOffBaa);
        double* dst_acm = s_H + (ket_outer ? kDeriv2HOffKacm : kDeriv2HOffBacm);
        for (int k = 0; k < 6; ++k) {
            const double v = warp_reduce_sum_f64(my_oa2_6[k]);
            if (lane == 0) dst_aa[k] = v;
        }
        for (int k = 0; k < 9; ++k) {
            const double v = warp_reduce_sum_f64(my_oacm[k]);
            if (lane == 0) dst_acm[k] = v;
        }
    }
    __syncwarp(kFullMask);
}

__device__ inline void eval_deriv2_cross_pass_warp_w_device(
    int lane,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr_b1,
    const GpuAxisCsrL3& s_csr_b2,
    const GpuAxisCsrL3& s_csr_k1,
    const GpuAxisCsrL3& s_csr_k2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double* __restrict__ s_H) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do2 = sb2.dim_out;
    const int dim_out = sb1.dim_out * do2;
    const int di2 = sk2.dim_out;
    const int dim_in = sk1.dim_out * di2;

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2WarpBufCap / dim_in3;
    const int q_tile = kDeriv2WarpD1InCap / dim_in3;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[9]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const double op_cx = b_pp[io].center[0];
        const double op_cy = b_pp[io].center[1];
        const double op_cz = b_pp[io].center[2];
        const double op_zeta = b_pp[io].zeta;
        const double op_hinv = b_pp[io].half_inv;
        const double op_pref = b_pp[io].pref;
        const double op_ta1 = b_pp[io].two_alpha_a;
        const double op_ta2 = b_pp[io].two_alpha_b;

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = lane; idx < s_tot; idx += 32) s_S[idx] = 0.0;
            __syncwarp(kFullMask);

            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const double pq[3] = {
                    op_cx - k_pp[ii].center[0],
                    op_cy - k_pp[ii].center[1],
                    op_cz - k_pp[ii].center[2],
                };
                const double ip_zeta = k_pp[ii].zeta;
                const double rsqrt_s = gpu_rsqrt(op_zeta + ip_zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (op_zeta * ip_zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_scratch, s_G);

                double* s_ket_e_ax = s_scratch + nh_r;
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        k_pp[ii].half_inv,
                        k_pp[ii].minus_first[lane], k_pp[ii].minus_second[lane],
                        s_ket_e_ax + lane * kDeriv2KetD1AxisStride);
                }
                __syncwarp(kFullMask);

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = k_pp[ii].pref;
                const double kta1 = k_pp[ii].two_alpha_a;
                const double kta2 = k_pp[ii].two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = lane; idx < d1_tot; idx += 32) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        eval_pair_csr_d1_3_device(
                            ai / di2, ai % di2, tq, uq, vq,
                            kd1, kd2, kta1, kta2, Kx, Ky, Kz, s_csr_k1, s_csr_k2,
                            sum0, sum1, sum2);
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncwarp(kFullMask);

                    accumulate_hermite_cross_stage1_4wide_device<32>(
                        lane, p0, p_cnt, q0, q_cnt, dim_in, s_tuv, s_scratch, s_D1_in, s_S);
                    __syncwarp(kFullMask);
                }
            }

            double* s_e_ax = s_scratch;
            if (lane < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op_hinv,
                    b_pp[io].minus_first[lane], b_pp[io].minus_second[lane],
                    s_e_ax + lane * kGenHermiteEAxisSize);
            }
            __syncwarp(kFullMask);

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row0 = s_S + r_p * dim_in;
                const double* s_row1 = s_row0 + s_stride;
                const double* s_row2 = s_row1 + s_stride;
                const double* w_ao = s_W + ao * dim_in;
                double u0 = 0.0, u1 = 0.0, u2 = 0.0;
                for (int ai = 0; ai < dim_in; ++ai) {
                    const double wv = w_ao[ai];
                    u0 = std::fma(wv, s_row0[ai], u0);
                    u1 = std::fma(wv, s_row1[ai], u1);
                    u2 = std::fma(wv, s_row2[ai], u2);
                }
                if (u0 == 0.0 && u1 == 0.0 && u2 == 0.0) continue;

                const int p = p0 + r_p;
                double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                eval_pair_csr_d1_3_device(
                    ao / do2, ao % do2,
                    static_cast<int>(s_tuv[p][0]),
                    static_cast<int>(s_tuv[p][1]),
                    static_cast<int>(s_tuv[p][2]),
                    bd1, bd2, op_ta1, op_ta2, Ex, Ey, Ez, s_csr_b1, s_csr_b2,
                    dx_s, dy_s, dz_s);

                const double uv0 = op_pref * u0;
                const double uv1 = op_pref * u1;
                const double uv2 = op_pref * u2;
                my_cross[0] = std::fma(uv0, dx_s, my_cross[0]);
                my_cross[3] = std::fma(uv0, dy_s, my_cross[3]);
                my_cross[6] = std::fma(uv0, dz_s, my_cross[6]);
                my_cross[1] = std::fma(uv1, dx_s, my_cross[1]);
                my_cross[4] = std::fma(uv1, dy_s, my_cross[4]);
                my_cross[7] = std::fma(uv1, dz_s, my_cross[7]);
                my_cross[2] = std::fma(uv2, dx_s, my_cross[2]);
                my_cross[5] = std::fma(uv2, dy_s, my_cross[5]);
                my_cross[8] = std::fma(uv2, dz_s, my_cross[8]);
            }
            __syncwarp(kFullMask);
        }
    }

    double* dst_x = s_H + kDeriv2HOffCross;
    for (int k = 0; k < 9; ++k) {
        const double v = warp_reduce_sum_f64(my_cross[k]);
        if (lane == 0) dst_x[k] = v;
    }
    __syncwarp(kFullMask);
}

__global__ __launch_bounds__(64, 2) void deriv2_hermite_2warp_w_kernel(
    int max_pair_ord2,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S_warp[2][kDeriv2WarpBufCap];
    __shared__ double s_W_warp[2][625];
    __shared__ double s_D1_in_warp[2][kDeriv2WarpD1InCap];
    __shared__ double s_scratch_warp[2][kDeriv2WarpScratchCap];
    __shared__ double s_G_warp[2][16];
    __shared__ double s_H_warp[2][kDeriv2SharedHElems];
    __shared__ GpuAxisCsrL3 s_csr_tab[3][4];
    __shared__ std::uint8_t s_tuv[84][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 12) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord2, *tables.hermite12, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp = blockIdx.x * 2u + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * 2u;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_D1_in = s_D1_in_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];
    double* s_H = s_H_warp[warp_id];

    for (unsigned int t_idx = global_warp; t_idx < n_tasks; t_idx += warp_step) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        const int di_b = sj.dim_out;
        const int di_d = sl.dim_out;
        const int dim_bra = si.dim_out * di_b;
        const int dim_ket = sk.dim_out * di_d;
        const int tot_w = dim_bra * dim_ket;

        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        double my_w_l1 = 0.0;
        for (int idx = lane; idx < tot_w; idx += 32) {
            const int ab = idx / dim_ket;
            const int cd = idx % dim_ket;
            const std::size_t mu = off_i + static_cast<std::size_t>(ab / di_b);
            const std::size_t nu = off_j + static_cast<std::size_t>(ab % di_b);
            const std::size_t kap = off_k + static_cast<std::size_t>(cd / di_d);
            const std::size_t lam = off_l + static_cast<std::size_t>(cd % di_d);
            const double wv = compute_uhf_quartet_energy_weight_elem_device(
                nbf, mu, nu, kap, lam,
                D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
            s_W[idx] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (!(__shfl_sync(kFullMask, my_w_l1, 0) > 0.0)) continue;

        for (int idx = lane; idx < kDeriv2SharedHElems; idx += 32) s_H[idx] = 0.0;
        __syncwarp(kFullMask);

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            eval_deriv2_outer_pass_warp_w_device(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d_out, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, s_H);
        }

        if (self_pair && !bra_same && lane == 0) {
            for (int k = 0; k < 6; ++k) s_H[kDeriv2HOffKaa + k] = s_H[kDeriv2HOffBaa + k];
            for (int k = 0; k < 9; ++k) s_H[kDeriv2HOffKacm + k] = s_H[kDeriv2HOffBacm + k];
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_warp_w_device(
                lane, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                diff2_bra, diff2_ket,
                s_tuv,
                s_csr_tab[si.l][si.axis_mode & 3],
                s_csr_tab[sj.l][sj.axis_mode & 3],
                s_csr_tab[sk.l][sk.axis_mode & 3],
                s_csr_tab[sl.l][sl.axis_mode & 3],
                s_W, s_S, s_D1_in, s_scratch, s_G, s_H);
        }

        for (int idx = lane; idx < 144; idx += 32) s_S[idx] = 0.0;
        __syncwarp(kFullMask);

        if (lane == 0) {
            assemble_and_scatter_deriv2_quartet_hess_device(
                atoms, bra_same, ket_same, diff2_bra, diff2_ket,
                s_H, s_S, s_S + 144, natoms, d_hess);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 4. 128-thread block-cooperative AO-Hermite `deriv2` kernel (`la..ld <= 4`,
//    `L_r <= 18`, `0 B` DRAM scratch, packed SMEM `s_H[45]`, `< 47.5 KB` SMEM).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv2BlockBufCap = 2400;
inline constexpr int kDeriv2BlockScratchCap = 2112;
inline constexpr int kDeriv2BlockD1InCap = 900;

__device__ inline void eval_deriv2_outer_pass_block_device(
    int tid,
    bool ket_outer,
    const GpuShellPairEntry& op_entry,
    const GpuShellPairEntry& ip_entry,
    std::int64_t o_e_base,
    std::int64_t i_e_base,
    const GpuShellData& so1,
    const GpuShellData& so2,
    const GpuShellData& si1,
    const GpuShellData& si2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const double* __restrict__ d_e_tilde,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k,
    bool want_cm,
    bool want_d_out,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double* __restrict__ s_H) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 2;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out2 = gpu_num_hermite(l_out + 2);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do1 = so1.dim_out;
    const int do2 = so2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = si1.dim_out;
    const int di2 = si2.dim_out;
    const int dim_in = di1 * di2;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const auto off_o1 = static_cast<std::size_t>(so1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(so2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(si1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(si2.bf_offset);

    if (want_d_out && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv2BlockBufCap / dim_in;
    const int d1_f = diff_second_shell ? 0 : 1;
    const int d2_f = diff_second_shell ? 1 : 0;

    double my_cm6[6]{};
    double my_oa2_6[6]{};
    double my_oacm[9]{};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out2; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out2) ? p_tile : (nherm_out2 - p0);
            const int s_tot = p_cnt * dim_in;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < ip_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = i_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                const double* g_e_in =
                    d_e_tilde + i_e_base + static_cast<std::int64_t>(ii) * e_in_sz;
                accumulate_hermite_stage1_4wide_device<128>(
                    tid, p0, p_cnt, dim_in, nherm_in, s_tuv, s_scratch, g_e_in, s_S);
                __syncthreads();
            }

            double* s_e_ax = s_scratch;
            if (want_d_out) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + 2 * d1_f, so2.l + 2 * d2_f,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d_out ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                compute_factorized_energy_u_row_coop_device<128>(
                    tid, s_S + r_p * dim_in,
                    do1, do2, di1, di2,
                    off_o1, off_o2, off_i1, off_i2,
                    nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                    c_j, c_k_sym, c_k_gen, has_j, has_k,
                    s_T, s_u_row, vj_shared);

                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp >= 2)) {
                    const int p_xx = (tp >= 2) ? gpu_hermite_index(tp - 2, up, vp) : -1;
                    const int p_xy = (tp >= 1 && up >= 1) ? gpu_hermite_index(tp - 1, up - 1, vp) : -1;
                    const int p_xz = (tp >= 1 && vp >= 1) ? gpu_hermite_index(tp - 1, up, vp - 1) : -1;
                    const int p_yy = (up >= 2) ? gpu_hermite_index(tp, up - 2, vp) : -1;
                    const int p_yz = (up >= 1 && vp >= 1) ? gpu_hermite_index(tp, up - 1, vp - 1) : -1;
                    const int p_zz = (vp >= 2) ? gpu_hermite_index(tp, up, vp - 2) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (p_xx >= 0) my_cm6[0] = std::fma(gpu_ldg(g_e_out + p_xx * dim_out + ao), uv, my_cm6[0]);
                        if (p_xy >= 0) my_cm6[1] = std::fma(gpu_ldg(g_e_out + p_xy * dim_out + ao), uv, my_cm6[1]);
                        if (p_xz >= 0) my_cm6[2] = std::fma(gpu_ldg(g_e_out + p_xz * dim_out + ao), uv, my_cm6[2]);
                        if (p_yy >= 0) my_cm6[3] = std::fma(gpu_ldg(g_e_out + p_yy * dim_out + ao), uv, my_cm6[3]);
                        if (p_yz >= 0) my_cm6[4] = std::fma(gpu_ldg(g_e_out + p_yz * dim_out + ao), uv, my_cm6[4]);
                        if (p_zz >= 0) my_cm6[5] = std::fma(gpu_ldg(g_e_out + p_zz * dim_out + ao), uv, my_cm6[5]);
                    }
                }

                if (want_d_out) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        double d2_6[6], dcm_9[9];
                        eval_pair_csr_d2_and_cm_device(
                            ao / do2, ao % do2, tp, up, vp,
                            d1_f, d2_f, ta1, ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                            d2_6, dcm_9);
                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < 6; ++k) my_oa2_6[k] = std::fma(uv, d2_6[k], my_oa2_6[k]);
                        LIBAOINT_GPU_UNROLL
                        for (int k = 0; k < 9; ++k) my_oacm[k] = std::fma(uv, dcm_9[k], my_oacm[k]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;

    if (want_cm || want_d_out) {
        for (int k = 0; k < 6; ++k) {
            const double v1 = want_cm ? warp_reduce_sum_f64(my_cm6[k]) : 0.0;
            const double v2 = want_d_out ? warp_reduce_sum_f64(my_oa2_6[k]) : 0.0;
            if (lane == 0) {
                s_red[wid][k] = v1;
                s_red[wid][6 + k] = v2;
            }
        }
        __syncthreads();
        if (tid == 0) {
            if (want_cm) {
                double* dst_cm = s_H + kDeriv2HOffCm;
                for (int k = 0; k < 6; ++k) {
                    dst_cm[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
                }
            }
            if (want_d_out) {
                double* dst_aa = s_H + (ket_outer ? kDeriv2HOffKaa : kDeriv2HOffBaa);
                for (int k = 0; k < 6; ++k) {
                    dst_aa[k] = s_red[0][6 + k] + s_red[1][6 + k] + s_red[2][6 + k] + s_red[3][6 + k];
                }
            }
        }
        __syncthreads();
    }

    if (want_d_out) {
        for (int k = 0; k < 9; ++k) {
            const double v = warp_reduce_sum_f64(my_oacm[k]);
            if (lane == 0) s_red[wid][k] = v;
        }
        __syncthreads();
        if (tid == 0) {
            double* dst_acm = s_H + (ket_outer ? kDeriv2HOffKacm : kDeriv2HOffBacm);
            for (int k = 0; k < 9; ++k) {
                dst_acm[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
            }
        }
        __syncthreads();
    }
}

__device__ inline void eval_deriv2_cross_pass_block_device(
    int tid,
    const GpuShellPairEntry& bp_entry,
    const GpuShellPairEntry& kp_entry,
    const GpuShellData& sb1,
    const GpuShellData& sb2,
    const GpuShellData& sk1,
    const GpuShellData& sk2,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const GpuRshParams& rsh,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    const double* __restrict__ D_alpha,
    bool da_is_sym,
    const double* __restrict__ D_beta,
    bool db_is_sym,
    double c_j,
    double c_k_sym,
    double c_k_gen,
    bool has_j,
    bool has_k,
    bool diff2_bra,
    bool diff2_ket,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr_b1,
    GpuSmallAxisCsr& s_csr_b2,
    GpuSmallAxisCsr& s_csr_k1,
    GpuSmallAxisCsr& s_csr_k2,
    double* __restrict__ s_S,
    double* __restrict__ s_D1_in,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][16],
    double* __restrict__ s_H) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_bra = sb1.l + sb2.l;
    const int l_ket = sk1.l + sk2.l;
    const int L_r = l_bra + l_ket + 2;
    const int nherm_bra1 = gpu_num_hermite(l_bra + 1);
    const int nherm_ket1 = gpu_num_hermite(l_ket + 1);
    const int nh_r = gpu_num_hermite(L_r);

    const int do1 = sb1.dim_out;
    const int do2 = sb2.dim_out;
    const int dim_out = do1 * do2;
    const int di1 = sk1.dim_out;
    const int di2 = sk2.dim_out;
    const int dim_in = di1 * di2;

    const auto off_o1 = static_cast<std::size_t>(sb1.bf_offset);
    const auto off_o2 = static_cast<std::size_t>(sb2.bf_offset);
    const auto off_i1 = static_cast<std::size_t>(sk1.bf_offset);
    const auto off_i2 = static_cast<std::size_t>(sk2.bf_offset);

    if (tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            sb1.l, static_cast<GpuAxisMode>(sb1.axis_mode), ftab, s_csr_b1);
        init_small_axis_csr_serial_device(
            sb2.l, static_cast<GpuAxisMode>(sb2.axis_mode), ftab, s_csr_b2);
        init_small_axis_csr_serial_device(
            sk1.l, static_cast<GpuAxisMode>(sk1.axis_mode), ftab, s_csr_k1);
        init_small_axis_csr_serial_device(
            sk2.l, static_cast<GpuAxisMode>(sk2.axis_mode), ftab, s_csr_k2);
    }
    __syncthreads();

    const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

    const int dim_in3 = 3 * dim_in;
    const int p_tile = kDeriv2BlockBufCap / dim_in3;
    const int q_tile = kDeriv2BlockD1InCap / dim_in3;
    const int bd1 = diff2_bra ? 0 : 1;
    const int bd2 = diff2_bra ? 1 : 0;
    const int kd1 = diff2_ket ? 0 : 1;
    const int kd2 = diff2_ket ? 1 : 0;

    double my_cross[9]{};

    for (int io = 0; io < bp_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = b_pp[io];

        for (int p0 = 0; p0 < nherm_bra1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_bra1) ? p_tile : (nherm_bra1 - p0);
            const int s_stride = p_cnt * dim_in;
            const int s_tot = 3 * s_stride;
            for (int idx = tid; idx < s_tot; idx += 128) s_S[idx] = 0.0;
            __syncthreads();

            for (int ii = 0; ii < kp_entry.nprim_pairs; ++ii) {
                const GpuRysPreparedPair ip = k_pp[ii];
                const double pq[3] = {
                    op.center[0] - ip.center[0],
                    op.center[1] - ip.center[1],
                    op.center[2] - ip.center[2],
                };
                if (tid == 0) {
                    const double rsqrt_s = gpu_rsqrt(op.zeta + ip.zeta);
                    const double ex41 = rsqrt_s * rsqrt_s;
                    const double rho = (op.zeta * ip.zeta) * ex41;
                    const double base_pref = kGpuTwoPi52 * rsqrt_s;
                    eval_rsh_r000_up_to_24_serial_device(
                        L_r, rho, pq, base_pref, rsh, tables.boys_grid_cheb, s_G, s_scratch);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L_r, H24, s_G, pq, s_scratch);

                double* s_ket_e_ax = s_scratch + nh_r;
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        sk1.l + kd1, sk2.l + kd2,
                        ip.half_inv,
                        ip.minus_first[tid], ip.minus_second[tid],
                        s_ket_e_ax + tid * kDeriv2KetD1AxisStride);
                }
                __syncthreads();

                const double* Kx = s_ket_e_ax;
                const double* Ky = s_ket_e_ax + kDeriv2KetD1AxisStride;
                const double* Kz = s_ket_e_ax + 2 * kDeriv2KetD1AxisStride;
                const double k_pref = ip.pref;
                const double kta1 = ip.two_alpha_a;
                const double kta2 = ip.two_alpha_b;

                for (int q0 = 0; q0 < nherm_ket1; q0 += q_tile) {
                    const int q_cnt =
                        ((q0 + q_tile) <= nherm_ket1) ? q_tile : (nherm_ket1 - q0);
                    const int d1_tot = q_cnt * dim_in;
                    for (int idx = tid; idx < d1_tot; idx += 128) {
                        const int rq = idx / dim_in;
                        const int ai = idx % dim_in;
                        const int q = q0 + rq;
                        const int tq = static_cast<int>(s_tuv[q][0]);
                        const int uq = static_cast<int>(s_tuv[q][1]);
                        const int vq = static_cast<int>(s_tuv[q][2]);
                        double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0;
                        eval_pair_csr_d1_3_device(
                            ai / di2, ai % di2, tq, uq, vq,
                            kd1, kd2, kta1, kta2, Kx, Ky, Kz, s_csr_k1, s_csr_k2,
                            sum0, sum1, sum2);
                        const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -k_pref : k_pref;
                        s_D1_in[idx] = k_sgn * sum0;
                        s_D1_in[d1_tot + idx] = k_sgn * sum1;
                        s_D1_in[2 * d1_tot + idx] = k_sgn * sum2;
                    }
                    __syncthreads();

                    accumulate_hermite_cross_stage1_4wide_device<128>(
                        tid, p0, p_cnt, q0, q_cnt, dim_in, s_tuv, s_scratch, s_D1_in, s_S);
                    __syncthreads();
                }
            }

            double* s_e_ax = s_scratch;
            if (tid < 3) {
                build_gen_hermite_e_axis_device(
                    sb1.l + bd1, sb2.l + bd2,
                    op.half_inv,
                    op.minus_first[tid], op.minus_second[tid],
                    s_e_ax + tid * kGenHermiteEAxisSize);
            }
            __syncthreads();

            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = s_scratch + 3 * kGenHermiteEAxisSize;
            double* s_T = s_u_row + 225;
            double* vj_shared = &s_red[0][0];

            for (int r_p = 0; r_p < p_cnt; ++r_p) {
                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);
                const double pref = op.pref;
                const double ta1 = op.two_alpha_a;
                const double ta2 = op.two_alpha_b;

                double dx0 = 0.0, dy0 = 0.0, dz0 = 0.0;
                double dx1 = 0.0, dy1 = 0.0, dz1 = 0.0;
                for (int slot = 0; slot < 2; ++slot) {
                    const int ao = tid + slot * 128;
                    if (ao >= dim_out) break;
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    eval_pair_csr_d1_3_device(
                        ao / do2, ao % do2, tp, up, vp,
                        bd1, bd2, ta1, ta2, Ex, Ey, Ez, s_csr_b1, s_csr_b2,
                        dx_s, dy_s, dz_s);
                    if (slot == 0) {
                        dx0 = dx_s; dy0 = dy_s; dz0 = dz_s;
                    } else {
                        dx1 = dx_s; dy1 = dy_s; dz1 = dz_s;
                    }
                }

                for (int beta = 0; beta < 3; ++beta) {
                    compute_factorized_energy_u_row_coop_device<128>(
                        tid, s_S + (beta * p_cnt + r_p) * dim_in,
                        do1, do2, di1, di2,
                        off_o1, off_o2, off_i1, off_i2,
                        nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                        c_j, c_k_sym, c_k_gen, has_j, has_k,
                        s_T, s_u_row, vj_shared);
                    if (tid < dim_out) {
                        const double uv0 = pref * s_u_row[tid];
                        my_cross[0 + beta] = std::fma(uv0, dx0, my_cross[0 + beta]);
                        my_cross[3 + beta] = std::fma(uv0, dy0, my_cross[3 + beta]);
                        my_cross[6 + beta] = std::fma(uv0, dz0, my_cross[6 + beta]);
                    }
                    if (tid + 128 < dim_out) {
                        const double uv1 = pref * s_u_row[tid + 128];
                        my_cross[0 + beta] = std::fma(uv1, dx1, my_cross[0 + beta]);
                        my_cross[3 + beta] = std::fma(uv1, dy1, my_cross[3 + beta]);
                        my_cross[6 + beta] = std::fma(uv1, dz1, my_cross[6 + beta]);
                    }
                    __syncthreads();
                }
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int k = 0; k < 9; ++k) {
        const double v = warp_reduce_sum_f64(my_cross[k]);
        if (lane == 0) s_red[wid][k] = v;
    }
    __syncthreads();
    if (tid == 0) {
        double* dst_x = s_H + kDeriv2HOffCross;
        for (int k = 0; k < 9; ++k) {
            dst_x[k] = s_red[0][k] + s_red[1][k] + s_red[2][k] + s_red[3][k];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(128, 2) void deriv2_hermite_block_kernel(
    int max_pair_ord2,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const std::int64_t* __restrict__ pair_e_offsets,
    const double* __restrict__ d_e_tilde,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags_opt,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* __restrict__ d_hess)
{
    __shared__ double s_S[kDeriv2BlockBufCap];
    __shared__ double s_scratch[kDeriv2BlockScratchCap];
    __shared__ double s_D1_in[kDeriv2BlockD1InCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ GpuSmallAxisCsr s_csr_in1;
    __shared__ GpuSmallAxisCsr s_csr_in2;
    __shared__ std::uint8_t s_tuv[286][3];
    __shared__ double s_red[4][16];
    __shared__ double s_G[22];
    __shared__ double s_H[kDeriv2SharedHElems];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord2, *tables.hermite24, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);
    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask qt = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
        if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const double mult =
            gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
        const double c_j = 0.5 * mult * prescale * j_scale;
        const double c_k_sym = -0.25 * mult * prescale * k_scale;
        const double c_k_gen = -0.125 * mult * prescale * k_scale;
        const bool has_j = has_j_base && (c_j != 0.0);
        if (!has_j && !has_k) continue;

        if (tid < kDeriv2SharedHElems) s_H[tid] = 0.0;
        __syncthreads();

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_outer_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;

        for (int pass = 0; pass < n_outer_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d_out = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_ket;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d_out = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d_out = true;
                diff2 = diff2_ket;
            }

            eval_deriv2_outer_pass_block_device(
                tid, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                ket_outer ? sk : si,
                ket_outer ? sl : sj,
                ket_outer ? si : sk,
                ket_outer ? sj : sl,
                prim_pairs, d_e_tilde, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                want_cm, want_d_out, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, s_H);
        }

        if (self_pair && !bra_same && tid == 0) {
            for (int k = 0; k < 6; ++k) s_H[kDeriv2HOffKaa + k] = s_H[kDeriv2HOffBaa + k];
            for (int k = 0; k < 9; ++k) s_H[kDeriv2HOffKacm + k] = s_H[kDeriv2HOffBacm + k];
        }

        if (!bra_same && !ket_same) {
            eval_deriv2_cross_pass_block_device(
                tid, bp_entry, kp_entry, si, sj, sk, sl, prim_pairs, rsh, tables,
                nbf, D_alpha, da_is_sym, D_beta, db_is_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k,
                diff2_bra, diff2_ket,
                s_tuv, s_csr1, s_csr2, s_csr_in1, s_csr_in2,
                s_S, s_D1_in, s_scratch, s_G, s_red, s_H);
        }

        for (int idx = tid; idx < 144; idx += 128) s_S[idx] = 0.0;
        __syncthreads();

        if (tid == 0) {
            assemble_and_scatter_deriv2_quartet_hess_device(
                atoms, bra_same, ket_same, diff2_bra, diff2_ket,
                s_H, s_S, s_S + 144, natoms, d_hess);
        }
        __syncthreads();
    }
}


}  // namespace

void launch_deriv2_hermite_md(
    Deriv2HermiteVariant variant,
    unsigned int blocks,
    int max_pair_ord2,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
    const std::int64_t* d_pair_e_offsets,
    const double* d_e_tilde,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables,
    std::size_t nbf,
    int natoms,
    const double* d_Da,
    const double* d_Db,
    const std::uint8_t* d_sym_flags,
    bool host_da_sym,
    bool host_db_sym,
    double j_scale,
    double k_scale,
    double* d_hess_dst,
    cudaStream_t stream)
{
    if (blocks == 0) return;
    switch (variant) {
    case Deriv2HermiteVariant::Warp2:
        deriv2_hermite_2warp_w_kernel<<<blocks, 64u, 0, stream>>>(
            max_pair_ord2,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            d_pair_e_offsets, d_e_tilde,
            rsh, prescale, tables, nbf, natoms,
            d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
            j_scale, k_scale, d_hess_dst);
        break;
    case Deriv2HermiteVariant::Block:
        deriv2_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
            max_pair_ord2,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            d_pair_e_offsets, d_e_tilde,
            rsh, prescale, tables, nbf, natoms,
            d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
            j_scale, k_scale, d_hess_dst);
        break;
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
