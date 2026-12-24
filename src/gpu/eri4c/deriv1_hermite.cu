// SPDX-License-Identifier: Apache-2.0
//
// AO-Hermite McMurchie-Davidson 4-centre 1st nuclear derivative contraction
// kernels (`(ss|ss)` register kernel, multi-warp & block Hermite kernels) and
// host launchers.

#include "eri4c/deriv1_hermite.hpp"

#include "eri4c/deriv1_kernels.cuh"
#include "core/deriv_hermite_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

namespace {

// ---------------------------------------------------------------------------
// 3. Stack-free pure-register `(ss|ss)` 1st-derivative kernel (`L_total == 0`)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8) void deriv1_ssss_hermite_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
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
    double* __restrict__ d_grad)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= *d_num_tasks) return;

    const QuartetTask qt = tasks[tid];
    const GpuShellPairEntry bp_entry = shell_pairs[qt.bra_pair_idx];
    const GpuShellPairEntry kp_entry = shell_pairs[qt.ket_pair_idx];
    if (bp_entry.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) return;

    const GpuShellData si = shells[bp_entry.i];
    const GpuShellData sj = shells[bp_entry.j];
    const GpuShellData sk = shells[kp_entry.i];
    const GpuShellData sl = shells[kp_entry.j];

    const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
    if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) return;
    if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) return;

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const double mult =
        gpu_canonical_multiplicity(bp_entry.i, bp_entry.j, kp_entry.i, kp_entry.j);
    const double c_j = 0.5 * mult * prescale * j_scale;
    const double c_k_sym = -0.25 * mult * prescale * k_scale;
    const double c_k_gen = -0.125 * mult * prescale * k_scale;
    const double w0 = compute_uhf_quartet_energy_weight_elem_device(
        nbf,
        static_cast<std::size_t>(si.bf_offset),
        static_cast<std::size_t>(sj.bf_offset),
        static_cast<std::size_t>(sk.bf_offset),
        static_cast<std::size_t>(sl.bf_offset),
        D_alpha, da_is_sym, D_beta, db_is_sym,
        c_j, c_k_sym, c_k_gen, (c_j != 0.0), (k_scale != 0.0));
    if (w0 == 0.0) return;

    const bool bra_same = (atoms[0] == atoms[1]);
    const bool ket_same = (atoms[2] == atoms[3]);
    const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);

    double f_cm[3]{0.0, 0.0, 0.0};
    double f_a[3]{0.0, 0.0, 0.0};
    double f_c[3]{0.0, 0.0, 0.0};

    const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
    const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

    for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
        const GpuRysPreparedPair bp = bra_pp[ib];
        const double ta_b = bp.two_alpha_a;
        const double wb = ta_b * bp.half_inv;
        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = ket_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
            const double ex41 = rsqrt_s * rsqrt_s;
            const double rho = (bp.zeta * kp.zeta) * ex41;
            const double base_pref = (kGpuTwoPi52 * bp.pref * kp.pref) * rsqrt_s;
            double G[2];
            eval_r000_static_device<1, false>(
                rho, pq, base_pref, rsh, tables.boys_grid_cheb, G);

            const double g1x = pq[0] * G[1];
            const double g1y = pq[1] * G[1];
            const double g1z = pq[2] * G[1];
            if (!self_pair) {
                f_cm[0] += g1x;
                f_cm[1] += g1y;
                f_cm[2] += g1z;
            }
            if (!bra_same) {
                f_a[0] = std::fma(ta_b * bp.minus_first[0], G[0], std::fma(wb, g1x, f_a[0]));
                f_a[1] = std::fma(ta_b * bp.minus_first[1], G[0], std::fma(wb, g1y, f_a[1]));
                f_a[2] = std::fma(ta_b * bp.minus_first[2], G[0], std::fma(wb, g1z, f_a[2]));
            }
            if (!ket_same && !self_pair) {
                const double ta_k = kp.two_alpha_a;
                const double wk = ta_k * kp.half_inv;
                f_c[0] = std::fma(ta_k * kp.minus_first[0], G[0], std::fma(-wk, g1x, f_c[0]));
                f_c[1] = std::fma(ta_k * kp.minus_first[1], G[0], std::fma(-wk, g1y, f_c[1]));
                f_c[2] = std::fma(ta_k * kp.minus_first[2], G[0], std::fma(-wk, g1z, f_c[2]));
            }
        }
    }

    double f_cm_s[3]{w0 * f_cm[0], w0 * f_cm[1], w0 * f_cm[2]};
    double f_a_s[3]{w0 * f_a[0], w0 * f_a[1], w0 * f_a[2]};
    double f_c_s[3]{w0 * f_c[0], w0 * f_c[1], w0 * f_c[2]};
    double forces[4][3]{};
    assemble_deriv1_quartet_forces_device(
        bra_same, ket_same, self_pair, false, false, f_cm_s, f_a_s, f_c_s, forces);
    scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
}

// ---------------------------------------------------------------------------
// 4. Multi-Warp (`NWarps` = 4 or 2) AO-Hermite `d1` kernel (`la..ld <= 3`)
// ---------------------------------------------------------------------------
template <int MaxS, int EAxisStride>
__device__ inline void eval_deriv1_outer_pass_warp_w_device(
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
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    const GpuAxisCsrL3& s_csr1,
    const GpuAxisCsrL3& s_csr2,
    const double* __restrict__ s_W,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    constexpr unsigned int kFullMask = 0xffffffffu;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
    const int nherm_in = gpu_num_hermite(l_in);

    const int do2 = so2.dim_out;
    const int dim_out = so1.dim_out * do2;
    const int dim_in = si1.dim_out * si2.dim_out;
    const int e_out_sz = nherm_out * dim_out;
    const int e_in_sz = nherm_in * dim_in;

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = MaxS / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};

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

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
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
            if (want_d1) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op_hinv,
                        o_pp[io].minus_first[lane], o_pp[io].minus_second[lane],
                        s_e_ax + lane * EAxisStride);
                }
                __syncwarp(kFullMask);
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + EAxisStride;
            const double* Ez = s_e_ax + 2 * EAxisStride;

            const int stage2_jobs = p_cnt * dim_out;
            for (int job = lane; job < stage2_jobs; job += 32) {
                const int r_p = job / dim_out;
                const int ao = job % dim_out;
                const double* s_row = s_S + r_p * dim_in;
                double u_val = 0.0;
                if (!ket_outer) {
                    const double* w_ao = s_W + ao * dim_in;
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(w_ao[ai], s_row[ai], u_val);
                    }
                } else {
                    for (int ai = 0; ai < dim_in; ++ai) {
                        u_val = std::fma(s_W[ai * dim_out + ao], s_row[ai], u_val);
                    }
                }
                if (u_val == 0.0) continue;

                const int p = p0 + r_p;
                const int tp = static_cast<int>(s_tuv[p][0]);
                const int up = static_cast<int>(s_tuv[p][1]);
                const int vp = static_cast<int>(s_tuv[p][2]);

                if (want_cm && (tp + up + vp > 0)) {
                    if (tp > 0) {
                        const int px = gpu_hermite_index(tp - 1, up, vp);
                        my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), u_val, my_cm[0]);
                    }
                    if (up > 0) {
                        const int py = gpu_hermite_index(tp, up - 1, vp);
                        my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), u_val, my_cm[1]);
                    }
                    if (vp > 0) {
                        const int pz = gpu_hermite_index(tp, up, vp - 1);
                        my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), u_val, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double uv = op_pref * u_val;
                    double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                    eval_pair_csr_d1_3_device(
                        ao / do2, ao % do2, tp, up, vp,
                        d1_flag, d2_flag, op_ta1, op_ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                        dx_s, dy_s, dz_s);
                    my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                    my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                    my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                }
            }
            __syncwarp(kFullMask);
        }
    }

    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        out_f_cm[ax] = __shfl_sync(kFullMask, v_cm, 0);
        out_f_d1[ax] = __shfl_sync(kFullMask, v_d1, 0);
    }
}

template <int NWarps, int MaxS, int MaxW, int MaxScratch, int EAxisStride, int MaxTuv, int MinBlocksPerSm>
__global__ __launch_bounds__(32 * NWarps, MinBlocksPerSm) void deriv1_hermite_mwarp_w_kernel(
    int max_pair_ord1,
    bool prefer_bra_outer,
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
    double* __restrict__ d_grad)
{
    __shared__ double s_S_warp[NWarps][MaxS];
    __shared__ double s_W_warp[NWarps][MaxW];
    __shared__ double s_scratch_warp[NWarps][MaxScratch];
    __shared__ double s_G_warp[NWarps][16];
    __shared__ GpuAxisCsrL3 s_csr_tab[4][4];
    __shared__ std::uint8_t s_tuv[MaxTuv][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        init_axis_csr_l3_one_device(
            tid >> 2, static_cast<GpuAxisMode>(tid & 3), *tables.fused_xform,
            s_csr_tab[tid >> 2][tid & 3]);
    }
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite12, s_tuv);
    }
    __syncthreads();

    const bool da_is_sym =
        (d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[0] != 0u) : host_da_sym;
    const bool db_is_sym =
        (D_beta == nullptr)
            ? true
            : ((d_sym_flags_opt != nullptr) ? (d_sym_flags_opt[1] != 0u) : host_db_sym);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned int global_warp =
        blockIdx.x * static_cast<unsigned int>(NWarps) + static_cast<unsigned int>(warp_id);
    const unsigned int warp_step = gridDim.x * static_cast<unsigned int>(NWarps);
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_S = s_S_warp[warp_id];
    double* s_W = s_W_warp[warp_id];
    double* s_scratch = s_scratch_warp[warp_id];
    double* s_G = s_G_warp[warp_id];

    const bool has_j_base = (j_scale != 0.0);
    const bool has_k = (k_scale != 0.0);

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

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = !prefer_bra_outer;
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            const GpuShellData& so1 = ket_outer ? sk : si;
            const GpuShellData& so2 = ket_outer ? sl : sj;
            const GpuShellData& si1 = ket_outer ? si : sk;
            const GpuShellData& si2 = ket_outer ? sj : sl;

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_warp_w_device<MaxS, EAxisStride>(
                lane, ket_outer,
                ket_outer ? kp_entry : bp_entry,
                ket_outer ? bp_entry : kp_entry,
                ket_outer ? ket_e_base : bra_e_base,
                ket_outer ? bra_e_base : ket_e_base,
                so1, so2, si1, si2,
                prim_pairs, d_e_tilde, rsh, tables,
                want_cm, want_d1, diff2,
                s_tuv,
                s_csr_tab[so1.l][so1.axis_mode & 3],
                s_csr_tab[so2.l][so2.axis_mode & 3],
                s_W, s_S, s_scratch, s_G, p_cm, p_d1);

            if (want_cm) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                }
            }
            if (want_d1) {
                LIBAOINT_GPU_UNROLL
                for (int ax = 0; ax < 3; ++ax) {
                    if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                    else f_bra_d1[ax] = p_d1[ax];
                }
            }
        }

        if (lane == 0) {
            double forces[4][3]{};
            assemble_deriv1_quartet_forces_device(
                bra_same, ket_same, self_pair, diff2_bra, diff2_ket,
                f_cm_bra, f_bra_d1, f_ket_d1, forces);
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncwarp(kFullMask);
    }
}

// ---------------------------------------------------------------------------
// 5. 128-thread block-cooperative AO-Hermite `d1` kernel (`la..ld <= 4`,
//    up to Cartesian `(gg|gg)`, `L_r <= 17`, `0 B` DRAM scratch, `39.1 KB` SMEM).
// ---------------------------------------------------------------------------
inline constexpr int kDeriv1BlockBufCap = 3000;
inline constexpr int kDeriv1BlockScratchCap = 1728;

__device__ inline void eval_deriv1_outer_pass_block_device(
    int tid,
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
    bool want_d1,
    bool diff_second_shell,
    const std::uint8_t s_tuv[][3],
    GpuSmallAxisCsr& s_csr1,
    GpuSmallAxisCsr& s_csr2,
    double* __restrict__ s_S,
    double* __restrict__ s_scratch,
    double* __restrict__ s_G,
    double s_red[4][8],
    double (&out_f_cm)[3],
    double (&out_f_d1)[3]) noexcept
{
    const auto& H24 = *tables.hermite24;
    const int l_out = so1.l + so2.l;
    const int l_in = si1.l + si2.l;
    const int L_r = l_out + l_in + 1;
    const int nherm_out = gpu_num_hermite(l_out);
    const int nherm_out1 = gpu_num_hermite(l_out + 1);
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

    if (want_d1 && tid == 0) {
        const auto& ftab = *tables.fused_xform;
        init_small_axis_csr_serial_device(
            so1.l, static_cast<GpuAxisMode>(so1.axis_mode), ftab, s_csr1);
        init_small_axis_csr_serial_device(
            so2.l, static_cast<GpuAxisMode>(so2.axis_mode), ftab, s_csr2);
    }
    __syncthreads();

    const GpuRysPreparedPair* o_pp = prim_pairs + op_entry.prim_pair_offset;
    const GpuRysPreparedPair* i_pp = prim_pairs + ip_entry.prim_pair_offset;

    const int p_tile = kDeriv1BlockBufCap / dim_in;
    const int d1_flag = diff_second_shell ? 0 : 1;
    const int d2_flag = diff_second_shell ? 1 : 0;

    double my_cm[3]{0.0, 0.0, 0.0};
    double my_d1[3]{0.0, 0.0, 0.0};

    for (int io = 0; io < op_entry.nprim_pairs; ++io) {
        const GpuRysPreparedPair op = o_pp[io];
        const double* g_e_out =
            d_e_tilde + o_e_base + static_cast<std::int64_t>(io) * e_out_sz;

        for (int p0 = 0; p0 < nherm_out1; p0 += p_tile) {
            const int p_cnt = ((p0 + p_tile) <= nherm_out1) ? p_tile : (nherm_out1 - p0);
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
            if (want_d1) {
                if (tid < 3) {
                    build_gen_hermite_e_axis_device(
                        so1.l + d1_flag, so2.l + d2_flag,
                        op.half_inv,
                        op.minus_first[tid], op.minus_second[tid],
                        s_e_ax + tid * kGenHermiteEAxisSize);
                }
                __syncthreads();
            }
            const double* Ex = s_e_ax;
            const double* Ey = s_e_ax + kGenHermiteEAxisSize;
            const double* Ez = s_e_ax + 2 * kGenHermiteEAxisSize;
            double* s_u_row = want_d1 ? (s_scratch + 3 * kGenHermiteEAxisSize) : s_scratch;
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

                if (want_cm && (tp + up + vp > 0)) {
                    const int px = (tp > 0) ? gpu_hermite_index(tp - 1, up, vp) : -1;
                    const int py = (up > 0) ? gpu_hermite_index(tp, up - 1, vp) : -1;
                    const int pz = (vp > 0) ? gpu_hermite_index(tp, up, vp - 1) : -1;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = s_u_row[ao];
                        if (px >= 0) my_cm[0] = std::fma(gpu_ldg(g_e_out + px * dim_out + ao), uv, my_cm[0]);
                        if (py >= 0) my_cm[1] = std::fma(gpu_ldg(g_e_out + py * dim_out + ao), uv, my_cm[1]);
                        if (pz >= 0) my_cm[2] = std::fma(gpu_ldg(g_e_out + pz * dim_out + ao), uv, my_cm[2]);
                    }
                }

                if (want_d1) {
                    const double pref = op.pref;
                    const double ta1 = op.two_alpha_a;
                    const double ta2 = op.two_alpha_b;
                    for (int ao = tid; ao < dim_out; ao += 128) {
                        const double uv = pref * s_u_row[ao];
                        if (uv == 0.0) continue;
                        double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                        eval_pair_csr_d1_3_device(
                            ao / do2, ao % do2, tp, up, vp,
                            d1_flag, d2_flag, ta1, ta2, Ex, Ey, Ez, s_csr1, s_csr2,
                            dx_s, dy_s, dz_s);
                        my_d1[0] = std::fma(uv, dx_s, my_d1[0]);
                        my_d1[1] = std::fma(uv, dy_s, my_d1[1]);
                        my_d1[2] = std::fma(uv, dz_s, my_d1[2]);
                    }
                }
                __syncthreads();
            }
        }
    }

    const int lane = tid & 31;
    const int wid = tid >> 5;
    for (int ax = 0; ax < 3; ++ax) {
        const double v_cm = warp_reduce_sum_f64(my_cm[ax]);
        const double v_d1 = warp_reduce_sum_f64(my_d1[ax]);
        if (lane == 0) {
            s_red[wid][ax] = v_cm;
            s_red[wid][3 + ax] = v_d1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int ax = 0; ax < 3; ++ax) {
            out_f_cm[ax] = s_red[0][ax] + s_red[1][ax] + s_red[2][ax] + s_red[3][ax];
            out_f_d1[ax] = s_red[0][3 + ax] + s_red[1][3 + ax] + s_red[2][3 + ax] + s_red[3][3 + ax];
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(128, 2) void deriv1_hermite_block_kernel(
    int max_pair_ord1,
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
    double* __restrict__ d_grad)
{
    __shared__ double s_S[kDeriv1BlockBufCap];
    __shared__ double s_scratch[kDeriv1BlockScratchCap];
    __shared__ GpuSmallAxisCsr s_csr1;
    __shared__ GpuSmallAxisCsr s_csr2;
    __shared__ std::uint8_t s_tuv[220][3];
    __shared__ double s_red[4][8];
    __shared__ double s_G[20];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(max_pair_ord1, *tables.hermite24, s_tuv);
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

        const std::int64_t bra_e_base = pair_e_offsets[qt.bra_pair_idx];
        const std::int64_t ket_e_base = pair_e_offsets[qt.ket_pair_idx];

        const bool bra_same = (atoms[0] == atoms[1]);
        const bool ket_same = (atoms[2] == atoms[3]);
        const bool self_pair = (qt.bra_pair_idx == qt.ket_pair_idx);
        const bool diff2_bra = (sj.l < si.l);
        const bool diff2_ket = (sl.l < sk.l);

        const int n_passes = (!bra_same && !ket_same && !self_pair) ? 2 : 1;
        double f_cm_bra[3]{}, f_bra_d1[3]{}, f_ket_d1[3]{};

        for (int pass = 0; pass < n_passes; ++pass) {
            bool ket_outer = false;
            bool want_cm = false;
            bool want_d1 = false;
            bool diff2 = false;
            if (bra_same && ket_same) {
                ket_outer = (bp_entry.nprim_pairs > kp_entry.nprim_pairs);
                want_cm = true;
            } else if (!bra_same && ket_same) {
                ket_outer = false;
                want_cm = ((diff2_bra ? atoms[0] : atoms[1]) >= 0) || (atoms[2] >= 0);
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (bra_same && !ket_same) {
                ket_outer = true;
                want_cm = ((diff2_ket ? atoms[2] : atoms[3]) >= 0) || (atoms[0] >= 0);
                want_d1 = true;
                diff2 = diff2_ket;
            } else if (self_pair) {
                ket_outer = false;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_bra;
            } else if (pass == 0) {
                ket_outer = false;
                want_cm = true;
                want_d1 = true;
                diff2 = diff2_bra;
            } else {
                ket_outer = true;
                want_cm = false;
                want_d1 = true;
                diff2 = diff2_ket;
            }

            double p_cm[3]{}, p_d1[3]{};
            eval_deriv1_outer_pass_block_device(
                tid,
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
                want_cm, want_d1, diff2,
                s_tuv, s_csr1, s_csr2, s_S, s_scratch, s_G, s_red, p_cm, p_d1);

            if (tid == 0) {
                if (want_cm) {
                    LIBAOINT_GPU_UNROLL
                    for (int ax = 0; ax < 3; ++ax) {
                        f_cm_bra[ax] = ket_outer ? -p_cm[ax] : p_cm[ax];
                    }
                }
                if (want_d1) {
                    LIBAOINT_GPU_UNROLL
                    for (int ax = 0; ax < 3; ++ax) {
                        if (ket_outer) f_ket_d1[ax] = p_d1[ax];
                        else f_bra_d1[ax] = p_d1[ax];
                    }
                }
            }
        }

        if (tid == 0) {
            double forces[4][3]{};
            assemble_deriv1_quartet_forces_device(
                bra_same, ket_same, self_pair, diff2_bra, diff2_ket,
                f_cm_bra, f_bra_d1, f_ket_d1, forces);
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncthreads();
    }
}


}  // namespace

void launch_deriv1_ssss_hermite(
    unsigned int blocks,
    const QuartetTask* d_tasks,
    const unsigned int* d_num_tasks,
    const GpuShellPairEntry* d_shell_pairs,
    const GpuShellData* d_shells,
    const GpuRysPreparedPair* d_prim_pairs,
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
    double* d_grad_dst,
    cudaStream_t stream)
{
    if (blocks == 0) return;
    deriv1_ssss_hermite_kernel<<<blocks, 128u, 0, stream>>>(
        d_tasks, d_num_tasks, d_shell_pairs, d_shells, d_prim_pairs,
        rsh, prescale, tables, nbf, natoms,
        d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
        j_scale, k_scale, d_grad_dst);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_deriv1_hermite_md(
    Deriv1HermiteVariant variant,
    unsigned int blocks,
    int max_pair_ord1,
    bool prefer_bra_outer,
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
    double* d_grad_dst,
    cudaStream_t stream)
{
    if (blocks == 0) return;
    switch (variant) {
    case Deriv1HermiteVariant::Warp4:
        deriv1_hermite_mwarp_w_kernel<
            4, 540, 225, 552, kDeriv1HermiteEAxisStride3, 120, 2>
            <<<blocks, 128u, 0, stream>>>(
                max_pair_ord1, prefer_bra_outer,
                d_tasks, d_num_tasks,
                d_shell_pairs, d_shells, d_prim_pairs,
                d_pair_e_offsets, d_e_tilde,
                rsh, prescale, tables, nbf, natoms,
                d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
                j_scale, k_scale, d_grad_dst);
        break;
    case Deriv1HermiteVariant::Warp2:
        deriv1_hermite_mwarp_w_kernel<
            2, 1024, 625, 552, kDeriv1HermiteEAxisStride3, 120, 2>
            <<<blocks, 64u, 0, stream>>>(
                max_pair_ord1, prefer_bra_outer,
                d_tasks, d_num_tasks,
                d_shell_pairs, d_shells, d_prim_pairs,
                d_pair_e_offsets, d_e_tilde,
                rsh, prescale, tables, nbf, natoms,
                d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
                j_scale, k_scale, d_grad_dst);
        break;
    case Deriv1HermiteVariant::Block:
        deriv1_hermite_block_kernel<<<blocks, 128u, 0, stream>>>(
            max_pair_ord1,
            d_tasks, d_num_tasks,
            d_shell_pairs, d_shells, d_prim_pairs,
            d_pair_e_offsets, d_e_tilde,
            rsh, prescale, tables, nbf, natoms,
            d_Da, d_Db, d_sym_flags, host_da_sym, host_db_sym,
            j_scale, k_scale, d_grad_dst);
        break;
    }
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace libaoint::gpu::detail
