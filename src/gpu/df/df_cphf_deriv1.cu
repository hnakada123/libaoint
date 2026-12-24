// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for RI-CPHF / RI-CPKS and analytical RI-Hessian 2-centre
// and 3-centre Density-Fitting 1st nuclear derivative skeleton contractions:
//   - `gpu::contract_2c_deriv1_to_aux*`   (`BraKet::xs_xs`, `d1`, `l_aux <= 6`)
//   - `gpu::contract_3c_deriv1_to_aux*`   (`BraKet::xs_xx` / `xx_xs`, `d1`,
//                                          `l_aux <= 6, l_obs <= 5`)
//   - `gpu::contract_3c_deriv1_from_aux*` (`BraKet::xs_xx` / `xx_xs`, `d1`,
//                                          `l_aux <= 6, l_obs <= 5`).

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "df/df_cphf_deriv1_kernels.cuh"
#include "df/df_driver_common.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDfCphfThreads = 128;
inline constexpr std::size_t kMaxDfCphfTasksPerBatch = 1u << 20;  // 1M tasks
inline constexpr std::size_t kMaxDfCphfOutDoubles = 32u << 20;    // 32M doubles (256 MB)

// ---------------------------------------------------------------------------
// 1. `contract_2c_deriv1_to_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 (`l_P, l_Q <= 6`): 8,068 B (7.88 KB < 48 KB) static shared memory,
//    6 scalar FP64 registers per thread, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfCphfThreads) void df_2c_deriv1_to_aux_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_w_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const Df2cTask t = tasks[tid];
    contract_2c_deriv1_to_aux_pair_serial_device(
        t.p, t.q, sub_c0, sub_c1,
        aux_shells, aux_prim_pairs, d_c_aux, naux,
        rsh, prescale, tables, d_w_out);
}

struct Df2cDeriv1ToAuxBlockPolicy {
    Df2cRysMeta meta;
    int np;
    int nq;
    int warp_id;
    int lane_id;
    const double* s_cp_cart;
    const double* s_cq_cart;
    double up0, up1, up2;
    double uq0, uq1, uq2;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        double two_aX) noexcept
    {
        if (lane_id < np) {
            const GpuCcaComp cp = gpu_cca_component(meta.lp, lane_id);
            for (int ib_c = warp_id; ib_c < nq; ib_c += 4) {
                const double cq_b = s_cq_cart[ib_c];
                if (cq_b == 0.0) continue;
                const GpuCcaComp cq = gpu_cca_component(meta.lq, ib_c);
                double d1[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
                up0 = std::fma(meta.sign_p * d1[0], cq_b, up0);
                up1 = std::fma(meta.sign_p * d1[1], cq_b, up1);
                up2 = std::fma(meta.sign_p * d1[2], cq_b, up2);
            }
        }
        if (lane_id < nq) {
            const GpuCcaComp cq = gpu_cca_component(meta.lq, lane_id);
            for (int ia = warp_id; ia < np; ia += 4) {
                const double cp_a = s_cp_cart[ia];
                if (cp_a == 0.0) continue;
                const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
                double d1[3];
                eval_2c_d1_elem_from_vrr_device(
                    cp, cq, meta.s_k, meta.X, meta.step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
                uq0 = std::fma(meta.sign_p * d1[0], cp_a, uq0);
                uq1 = std::fma(meta.sign_p * d1[1], cp_a, uq1);
                uq2 = std::fma(meta.sign_p * d1[2], cp_a, uq2);
            }
        }
    }
};

__global__ __launch_bounds__(kDfCphfThreads) void df_2c_deriv1_to_aux_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_w_out)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_cp_cart[28];
    __shared__ double s_cq_cart[28];
    __shared__ double s_tmp[2][28];
    __shared__ double s_up_warp[4][3 * 28];
    __shared__ double s_uq_warp[4][3 * 28];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.p];
        const GpuAuxShellEntry sq = aux_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;

        bool need_p[3]{false, false, false};
        bool need_q[3]{false, false, false};
        bool any_need = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (sp.atom >= 0) {
                const auto xp = static_cast<std::size_t>(3 * sp.atom + ax);
                need_p[ax] = (xp >= sub_c0 && xp < sub_c1);
            }
            if (sq.atom >= 0) {
                const auto xq = static_cast<std::size_t>(3 * sq.atom + ax);
                need_q[ax] = (xq >= sub_c0 && xq < sub_c1);
            }
            if (need_p[ax] || need_q[ax]) any_need = true;
        }
        if (!any_need) continue;

        if (tid == 0) {
            (void)load_aux_shell_weight_cart_serial_device(
                sp, d_c_aux, 1.0, *tables.fused_xform, s_tmp[0], s_cp_cart);
            (void)load_aux_shell_weight_cart_serial_device(
                sq, d_c_aux, 1.0, *tables.fused_xform, s_tmp[1], s_cq_cart);
        }
        __syncthreads();

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);  // <= 28 < 32
        const int nq = gpu_ncart(lq);  // <= 28 < 32

        const Df2cRysMeta meta = make_df2c_rys_meta<1>(lp, lq);
        DfRysBlockCtx<64> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df2cDeriv1ToAuxBlockPolicy policy{
            meta, np, nq, warp_id, lane_id, s_cp_cart, s_cq_cart,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for_each_df2c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, sq, aux_prim_pairs, meta, rsh, tables, ctx, policy);

        if (lane_id < np) {
            s_up_warp[warp_id][0 * np + lane_id] = policy.up0;
            s_up_warp[warp_id][1 * np + lane_id] = policy.up1;
            s_up_warp[warp_id][2 * np + lane_id] = policy.up2;
        }
        if (lane_id < nq) {
            s_uq_warp[warp_id][0 * nq + lane_id] = policy.uq0;
            s_uq_warp[warp_id][1 * nq + lane_id] = policy.uq1;
            s_uq_warp[warp_id][2 * nq + lane_id] = policy.uq2;
        }
        __syncthreads();

        double* s_up_cart = s_vrr;
        double* s_up_ao = s_vrr + 84;
        for (int idx = tid; idx < 3 * np; idx += kDfCphfThreads) {
            s_up_cart[idx] =
                s_up_warp[0][idx] + s_up_warp[1][idx] +
                s_up_warp[2][idx] + s_up_warp[3][idx];
        }
        __syncthreads();

        if (tid == 0) {
            transform_xl_axis_serial_device(
                lp, static_cast<GpuAxisMode>(sp.axis_mode),
                3, 1, prescale, *tables.fused_xform, s_up_cart, s_up_ao);
        }
        __syncthreads();

        const int dim_p = sp.dim_out;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        for (int ax = 0; ax < 3; ++ax) {
            if (need_p[ax]) {
                const std::size_t rel =
                    static_cast<std::size_t>(3 * sp.atom + ax) - sub_c0;
                double* dst = d_w_out + rel * naux + bf_p;
                for (int a = tid; a < dim_p; a += kDfCphfThreads) {
                    const double v = s_up_ao[ax * dim_p + a];
                    if (v != 0.0) gpu_atomic_add_f64(dst + static_cast<std::size_t>(a), v);
                }
            }
            if (need_q[ax]) {
                const std::size_t rel =
                    static_cast<std::size_t>(3 * sq.atom + ax) - sub_c0;
                double* dst = d_w_out + rel * naux + bf_p;
                for (int a = tid; a < dim_p; a += kDfCphfThreads) {
                    const double v = -s_up_ao[ax * dim_p + a];
                    if (v != 0.0) gpu_atomic_add_f64(dst + static_cast<std::size_t>(a), v);
                }
            }
        }
        __syncthreads();

        double* s_uq_cart = s_vrr;
        double* s_uq_ao = s_vrr + 84;
        for (int idx = tid; idx < 3 * nq; idx += kDfCphfThreads) {
            s_uq_cart[idx] =
                s_uq_warp[0][idx] + s_uq_warp[1][idx] +
                s_uq_warp[2][idx] + s_uq_warp[3][idx];
        }
        __syncthreads();

        if (tid == 0) {
            transform_xl_axis_serial_device(
                lq, static_cast<GpuAxisMode>(sq.axis_mode),
                3, 1, prescale, *tables.fused_xform, s_uq_cart, s_uq_ao);
        }
        __syncthreads();

        const int dim_q = sq.dim_out;
        const auto bf_q = static_cast<std::size_t>(sq.bf_offset);
        for (int ax = 0; ax < 3; ++ax) {
            if (need_p[ax]) {
                const std::size_t rel =
                    static_cast<std::size_t>(3 * sp.atom + ax) - sub_c0;
                double* dst = d_w_out + rel * naux + bf_q;
                for (int b = tid; b < dim_q; b += kDfCphfThreads) {
                    const double v = s_uq_ao[ax * dim_q + b];
                    if (v != 0.0) gpu_atomic_add_f64(dst + static_cast<std::size_t>(b), v);
                }
            }
            if (need_q[ax]) {
                const std::size_t rel =
                    static_cast<std::size_t>(3 * sq.atom + ax) - sub_c0;
                double* dst = d_w_out + rel * naux + bf_q;
                for (int b = tid; b < dim_q; b += kDfCphfThreads) {
                    const double v = -s_uq_ao[ax * dim_q + b];
                    if (v != 0.0) gpu_atomic_add_f64(dst + static_cast<std::size_t>(b), v);
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_deriv1_to_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 (`l_aux <= 6, l_obs <= 5`): 24,832 B (24.25 KB < 48 KB) static
//    shared memory, 6 scalar FP64 registers per thread, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfCphfThreads) void df_3c_deriv1_to_aux_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_3c_deriv1_to_aux_serial_device<64>(
        tasks[tid], sub_c0, sub_c1,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_D, nbf, naux, rsh, prescale, tables,
        w0, w1, d_v_out);
}

struct Df3cDeriv1ToAuxBlockPolicy {
    Df3cRysMeta meta;
    int np;
    int n_lo;
    int ncart_obs;
    int warp_id;
    int lane_id;
    const double* w_cart;
    double acc0, acc1, acc2;
    double acc3, acc4, acc5;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) noexcept
    {
        if (lane_id >= np) return;
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        const GpuCcaComp cp = gpu_cca_component(meta.lp, lane_id);
        for (int obs_idx = warp_id; obs_idx < ncart_obs; obs_idx += 4) {
            const double w = w_cart[obs_idx];
            if (w == 0.0) continue;
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, obs_idx / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, obs_idx % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d6);
            acc0 = std::fma(w, d6[0], acc0);
            acc1 = std::fma(w, d6[1], acc1);
            acc2 = std::fma(w, d6[2], acc2);
            acc3 = std::fma(w, d6[3], acc3);
            acc4 = std::fma(w, d6[4], acc4);
            acc5 = std::fma(w, d6[5], acc5);
        }
    }
};

__global__ __launch_bounds__(kDfCphfThreads) void df_3c_deriv1_to_aux_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ double s_u6_warp[4][6 * 28];
    __shared__ double s_u6_cart[6 * 28];
    __shared__ double s_u6_ao[6 * 28];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;
    __shared__ const double* s_w_cart;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

        int uniq_atoms[3]{-1, -1, -1};
        const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
        if (n_uniq <= 0) continue;

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int idx = tid; idx < total_obs_dim; idx += kDfCphfThreads) {
            const int a = idx / dim_lo;
            const int b = idx % dim_lo;
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
            s_w0[idx] = same_obs ? d_D[mu * nbf + nu]
                                 : (d_D[mu * nbf + nu] + d_D[nu * nbf + mu]);
        }
        __syncthreads();

        if (tid == 0) {
            s_w_cart = transform_2axis_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const int lp = sp.l;
        const int np = gpu_ncart(lp);  // <= 28 < 32
        const int n_lo = gpu_ncart(s_lo.l);
        const int ncart_obs = gpu_ncart(s_hi.l) * n_lo;

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, s_hi.l, s_lo.l);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cDeriv1ToAuxBlockPolicy policy{
            meta, np, n_lo, ncart_obs, warp_id, lane_id, s_w_cart,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        if (lane_id < np) {
            s_u6_warp[warp_id][0 * np + lane_id] = policy.acc0;
            s_u6_warp[warp_id][1 * np + lane_id] = policy.acc1;
            s_u6_warp[warp_id][2 * np + lane_id] = policy.acc2;
            s_u6_warp[warp_id][3 * np + lane_id] = policy.acc3;
            s_u6_warp[warp_id][4 * np + lane_id] = policy.acc4;
            s_u6_warp[warp_id][5 * np + lane_id] = policy.acc5;
        }
        __syncthreads();

        for (int idx = tid; idx < 6 * np; idx += kDfCphfThreads) {
            s_u6_cart[idx] =
                s_u6_warp[0][idx] + s_u6_warp[1][idx] +
                s_u6_warp[2][idx] + s_u6_warp[3][idx];
        }
        __syncthreads();

        if (tid == 0) {
            transform_xl_axis_serial_device(
                lp, static_cast<GpuAxisMode>(sp.axis_mode),
                6, 1, 1.0, *tables.fused_xform, s_u6_cart, s_u6_ao);
        }
        __syncthreads();

        const int dim_p = sp.dim_out;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        for (int ua = 0; ua < n_uniq; ++ua) {
            const int A = uniq_atoms[ua];
            const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            if (sig0 == 0 && sig1 == 0) continue;

            for (int ax = 0; ax < 3; ++ax) {
                const auto x = static_cast<std::size_t>(3 * A + ax);
                if (x < sub_c0 || x >= sub_c1) continue;
                double* dst = d_v_out + (x - sub_c0) * naux + bf_p;
                const double* u0 = s_u6_ao + (0 + ax) * dim_p;
                const double* u1 = s_u6_ao + (3 + ax) * dim_p;
                for (int a = tid; a < dim_p; a += kDfCphfThreads) {
                    const double val =
                        static_cast<double>(sig0) * u0[a] +
                        static_cast<double>(sig1) * u1[a];
                    if (val != 0.0) {
                        gpu_atomic_add_f64(dst + static_cast<std::size_t>(a), val);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_3c_deriv1_from_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 (`l_aux <= 6, l_obs <= 5`): 31,328 B (30.59 KB < 48 KB) static
//    shared memory, 0 B global scratch, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDfCphfThreads) void df_3c_deriv1_from_aux_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double j6_loc[6 * 36];
    double j0_loc[36];
    double j1_loc[36];
    contract_3c_deriv1_from_aux_serial_device<64>(
        tasks[tid], sub_c0, sub_c1,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux, nbf, rsh, prescale, tables,
        j6_loc, j0_loc, j1_loc, d_J_out);
}

struct Df3cDeriv1FromAuxBlockPolicy {
    Df3cRysMeta meta;
    int np;
    int n_lo;
    int ncart_obs;
    const double* s_c_buf1;
    double* s_j6_cart;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) const noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int obs_elem = static_cast<int>(threadIdx.x);
             obs_elem < ncart_obs;
             obs_elem += kDfCphfThreads) {
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, obs_elem / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, obs_elem % n_lo);
            double a0 = 0.0, a1 = 0.0, a2 = 0.0;
            double a3 = 0.0, a4 = 0.0, a5 = 0.0;

            for (int ia = 0; ia < np; ++ia) {
                const double ca = s_c_buf1[ia];
                if (ca == 0.0) continue;
                const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
                double d6[6];
                eval_df3c_d1_6_from_vrr_device(
                    cp, ch, cl, meta.s_k, meta.s_l,
                    c0, meta.step_c[c0], two_a[c0],
                    c1, meta.step_c[c1], two_a[c1],
                    vrr_x, vrr_y, vrr_z, d6);
                a0 = std::fma(ca, d6[0], a0);
                a1 = std::fma(ca, d6[1], a1);
                a2 = std::fma(ca, d6[2], a2);
                a3 = std::fma(ca, d6[3], a3);
                a4 = std::fma(ca, d6[4], a4);
                a5 = std::fma(ca, d6[5], a5);
            }

            s_j6_cart[0 * ncart_obs + obs_elem] += a0;
            s_j6_cart[1 * ncart_obs + obs_elem] += a1;
            s_j6_cart[2 * ncart_obs + obs_elem] += a2;
            s_j6_cart[3 * ncart_obs + obs_elem] += a3;
            s_j6_cart[4 * ncart_obs + obs_elem] += a4;
            s_j6_cart[5 * ncart_obs + obs_elem] += a5;
        }
    }
};

__global__ __launch_bounds__(kDfCphfThreads) void df_3c_deriv1_from_aux_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_out)
{
    __shared__ double s_j6_cart[6 * 441];
    __shared__ double s_vrr[3 * 392];  // 1,176 doubles >= 2 * 441 (reused as xform0 + xform1!)
    __shared__ double s_c_buf0[28];
    __shared__ double s_c_buf1[28];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;
    __shared__ const double* s_j_blk;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t mat_elems = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];
        const int atoms_c[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

        int uniq_atoms[3]{-1, -1, -1};
        const int n_uniq = collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq_atoms);
        if (n_uniq <= 0) continue;

        if (tid == 0) {
            (void)load_aux_shell_weight_cart_serial_device(
                sp, d_c_aux, 1.0, *tables.fused_xform, s_c_buf0, s_c_buf1);
        }

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        for (int idx = tid; idx < 6 * ncart_obs; idx += kDfCphfThreads) {
            s_j6_cart[idx] = 0.0;
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cDeriv1FromAuxBlockPolicy policy{meta, np, n_lo, ncart_obs, s_c_buf1, s_j6_cart};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        double* s_xform0 = s_vrr;
        double* s_xform1 = s_vrr + 441;

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_ao = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int ua = 0; ua < n_uniq; ++ua) {
            const int A = uniq_atoms[ua];
            const int sig0 = (atoms_c[meta.c0] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[meta.c1] == A ? 1 : 0) - (atoms_c[meta.drop_c] == A ? 1 : 0);
            if (sig0 == 0 && sig1 == 0) continue;

            for (int ax = 0; ax < 3; ++ax) {
                const auto x = static_cast<std::size_t>(3 * A + ax);
                if (x < sub_c0 || x >= sub_c1) continue;

                const double* j0 = s_j6_cart + (0 + ax) * ncart_obs;
                const double* j1 = s_j6_cart + (3 + ax) * ncart_obs;
                for (int idx = tid; idx < ncart_obs; idx += kDfCphfThreads) {
                    s_xform0[idx] =
                        static_cast<double>(sig0) * j0[idx] +
                        static_cast<double>(sig1) * j1[idx];
                }
                __syncthreads();

                if (tid == 0) {
                    s_j_blk = transform_2c_axes_serial_device(
                        l_hi, l_lo,
                        static_cast<GpuAxisMode>(s_hi.axis_mode),
                        static_cast<GpuAxisMode>(s_lo.axis_mode),
                        prescale, *tables.fused_xform, s_xform0, s_xform1);
                }
                __syncthreads();

                const double* j_blk = s_j_blk;
                double* J_plane = d_J_out + (x - sub_c0) * mat_elems;
                for (int idx = tid; idx < total_obs_ao; idx += kDfCphfThreads) {
                    const double val = j_blk[idx];
                    if (val == 0.0) continue;
                    const int a = idx / dim_lo;
                    const int b = idx % dim_lo;
                    const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                    const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                    gpu_atomic_add_f64(J_plane + mu * nbf + nu, val);
                    if (!same_obs) {
                        gpu_atomic_add_f64(J_plane + nu * nbf + mu, val);
                    }
                }
                __syncthreads();
            }
        }
    }
}

}  // namespace

}  // namespace detail

// ---------------------------------------------------------------------------
// Public C++17 GPU Host Drivers
// ---------------------------------------------------------------------------
void contract_2c_deriv1_to_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const std::size_t ncoords =
        static_cast<std::size_t>(3 * std::max(0, ev.bra_basis().natoms()));
    contract_2c_deriv1_to_aux_coord_range(
        ev, 0u, ncoords, c_aux, w_aux_deriv_out, ws, cutoff);
}

void contract_2c_deriv1_to_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* w_aux_deriv_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller =
        "libaoint::gpu::contract_2c_deriv1_to_aux_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if (ev.braket() != BraKet::xs_xs || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xs_xs and deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    const BasisContext& aux_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (!aux_basis.same_shells(ket_basis) ||
        aux_basis.shell2atom() != ket_basis.shell2atom()) {
        throw std::invalid_argument(
            std::string(kCaller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }

    const int natoms = std::max(0, aux_basis.natoms());
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t out_elems =
        detail::checked_mul_size(ncoords_sub, naux, kCaller);

    if (out_elems > 0) {
        if (w_aux_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null w_aux_deriv_out buffer");
        }
        if (c_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
        }
        if (detail::buffers_overlap(c_aux, naux, w_aux_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and w_aux_deriv_out buffers must not overlap");
        }
    } else if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1 + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    detail::validate_host_finite(c_aux, naux, "c_aux", kCaller);

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_2c_deriv1_to_aux_coord_range_gpu(
            ev, coord_begin, coord_end, c_aux, w_aux_deriv_out, ws, cutoff);
        return;
    }

    if (out_elems > 0) {
        std::fill_n(w_aux_deriv_out, out_elems, 0.0);
    }
    if (out_elems == 0 || zero_op) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_shell_l1_norms(aux_basis, c_aux, kCaller);

    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df2cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, /*deriv_order=*/1, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    detail::GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    double* d_c_aux = scratch.upload(c_aux, naux);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const int nsh = aux_cache.nshells;

    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, detail::kMaxDfCphfOutDoubles / naux);
    detail::DfTaskWaveLauncher<detail::Df2cTask> waves;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * naux;
        double* d_w_out = win_scope.zero<double>(win_elems);

        auto flush_2c_batch = [&]() {
            waves.flush(
                ws_impl.scratch_arena, stream,
                [&](const detail::Df2cTask* d_t1, std::size_t n_t1, detail::GpuScratchScope&) {
                    const unsigned int grid = static_cast<unsigned int>(
                        (n_t1 + detail::kDfCphfThreads - 1u) / detail::kDfCphfThreads);
                    detail::df_2c_deriv1_to_aux_tier1_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t1, static_cast<int>(n_t1), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        d_c_aux, naux, ctx.rsh, ctx.prescale, tables_view, d_w_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                },
                [&](const detail::Df2cTask* d_t2, std::size_t n_t2, int, detail::GpuScratchScope&) {
                    const unsigned int grid = static_cast<unsigned int>(
                        std::min<std::size_t>(n_t2, static_cast<std::size_t>(max_blocks)));
                    detail::df_2c_deriv1_to_aux_tier2_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t2, static_cast<int>(n_t2), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        d_c_aux, naux, ctx.rsh, ctx.prescale, tables_view, d_w_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                });
        };

        for (int p = 0; p < nsh; ++p) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.nprim_pairs <= 0) continue;
            const double cp_l1 = c_l1[static_cast<std::size_t>(p)];
            const bool p_in_win =
                (sp.atom >= 0) &&
                (static_cast<std::size_t>(3 * sp.atom) + 3u > sub_c0) &&
                (static_cast<std::size_t>(3 * sp.atom) < sub_c1);

            for (int q = 0; q < p; ++q) {
                const auto& sq = aux_cache.host_shells[static_cast<std::size_t>(q)];
                if (sq.nprim_pairs <= 0 || sp.atom == sq.atom) continue;
                const bool q_in_win =
                    (sq.atom >= 0) &&
                    (static_cast<std::size_t>(3 * sq.atom) + 3u > sub_c0) &&
                    (static_cast<std::size_t>(3 * sq.atom) < sub_c1);
                if (!p_in_win && !q_in_win) continue;

                const double cq_l1 = c_l1[static_cast<std::size_t>(q)];
                const double max_c = std::max(cp_l1, cq_l1);
                if (!(max_c > 0.0)) continue;

                if (ctx.use_sb) {
                    if (ctx.sb->max_aux_pair_bound_d1(p, q) * ctx.sb_scale * ctx.abs_ps * max_c <
                        ctx.eff_cutoff) {
                        continue;
                    }
                }

                detail::Df2cTask t{};
                t.p = p;
                t.q = q;
                if (sp.l + sq.l <= 3) {
                    waves.push_tier1(t);
                } else {
                    waves.push_tier2(t);
                }
                if (waves.size() >= detail::kMaxDfCphfTasksPerBatch) {
                    flush_2c_batch();
                }
            }
        }

        flush_2c_batch();

        win_scope.copy_d2h(w_aux_deriv_out + (sub_c0 - coord_begin) * naux, d_w_out, win_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void contract_3c_deriv1_to_aux(
    const Evaluator& ev,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    contract_3c_deriv1_to_aux_coord_range(
        ev, 0u, static_cast<std::size_t>(3 * natoms),
        D, v_aux_deriv_out, ws, cutoff, dnorms);
}

void contract_3c_deriv1_to_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    constexpr const char* kCaller =
        "libaoint::gpu::contract_3c_deriv1_to_aux_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if ((ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) ||
        ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) +
            ": requires BraKet::xs_xx or BraKet::xx_xs and deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_size(ncoords_sub, naux, kCaller);

    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, obs_basis, kCaller);
    }
    if (out_elems > 0) {
        if (v_aux_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null v_aux_deriv_out buffer");
        }
        if (nbf2 > 0 && D == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
        }
        if (nbf2 > 0 && detail::buffers_overlap(D, nbf2, v_aux_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D and v_aux_deriv_out buffers must not overlap");
        }
    } else if (nbf2 > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1 + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }
    detail::validate_host_finite(D, nbf2, "D", kCaller);

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_3c_deriv1_to_aux_coord_range_gpu(
            ev, coord_begin, coord_end, D, v_aux_deriv_out, ws, cutoff, dnorms);
        return;
    }

    if (out_elems > 0) {
        std::fill_n(v_aux_deriv_out, out_elems, 0.0);
    }
    if (out_elems == 0 || nbf == 0 || zero_op) return;

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr == nullptr) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/1, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    detail::GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    double* d_D = scratch.upload(D, nbf2);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const double half_eff_cutoff = 0.5 * ctx.eff_cutoff;

    const int nsh_aux = aux_cache.nshells;
    const int nsh_obs = obs_basis.nshells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, detail::kMaxDfCphfOutDoubles / naux);

    detail::DfTaskWaveLauncher<detail::Df3cContractTask> waves;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * naux;
        double* d_v_out = win_scope.zero<double>(win_elems);

        auto flush_batch = [&]() {
            waves.flush(
                ws_impl.scratch_arena, stream,
                [&](const detail::Df3cContractTask* d_t1, std::size_t n_t1,
                    detail::GpuScratchScope&) {
                    const unsigned int grid = static_cast<unsigned int>(
                        (n_t1 + detail::kDfCphfThreads - 1u) / detail::kDfCphfThreads);
                    detail::df_3c_deriv1_to_aux_tier1_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t1, static_cast<int>(n_t1), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        d_D, nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_v_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                },
                [&](const detail::Df3cContractTask* d_t2, std::size_t n_t2, int,
                    detail::GpuScratchScope&) {
                    const unsigned int grid =
                        std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                    detail::df_3c_deriv1_to_aux_tier2_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t2, static_cast<int>(n_t2), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        d_D, nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_v_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                });
        };

        const auto& obs_host_shells = obs_basis.shells();
        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const double obs_w_l1 =
                ((kp.i == kp.j) ? 1.0 : 2.0) *
                dn.pair_l1[static_cast<std::size_t>(kp.i) * static_cast<std::size_t>(nsh_obs) +
                           static_cast<std::size_t>(kp.j)];
            if (!(obs_w_l1 > 0.0)) continue;

            const int atom_hi = obs_basis.shell_atom(kp.i);
            const int atom_lo = obs_basis.shell_atom(kp.j);
            const int l_obs_sum =
                obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

            for (int p = 0; p < nsh_aux; ++p) {
                const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                if (sp.nprim_pairs <= 0) continue;
                const int atoms_c[3] = {sp.atom, atom_hi, atom_lo};
                if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

                int uniq[3]{-1, -1, -1};
                if (detail::collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq) <= 0) {
                    continue;
                }
                if (ctx.use_sb) {
                    if (ctx.sb->max_triplet_bound_d1(p, kp.i, kp.j) *
                            ctx.sb_scale * ctx.abs_ps * obs_w_l1 <
                        half_eff_cutoff) {
                        continue;
                    }
                }

                const detail::Df3cContractTask t{p, pair_idx};
                if (sp.l + l_obs_sum <= 3) {
                    waves.push_tier1(t);
                } else {
                    waves.push_tier2(t);
                }
                if (waves.size() >= detail::kMaxDfCphfTasksPerBatch) {
                    flush_batch();
                }
            }
        }
        flush_batch();

        win_scope.copy_d2h(v_aux_deriv_out + (sub_c0 - coord_begin) * naux, d_v_out, win_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void contract_3c_deriv1_from_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    contract_3c_deriv1_from_aux_coord_range(
        ev, 0u, static_cast<std::size_t>(3 * natoms),
        c_aux, J_3c_deriv_out, ws, cutoff);
}

void contract_3c_deriv1_from_aux_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller =
        "libaoint::gpu::contract_3c_deriv1_from_aux_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if ((ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) ||
        ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) +
            ": requires BraKet::xs_xx or BraKet::xx_xs and deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_size(ncoords_sub, nbf2, kCaller);

    if (out_elems > 0) {
        if (J_3c_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null J_3c_deriv_out buffer");
        }
        if (naux > 0 && c_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
        }
        if (naux > 0 && detail::buffers_overlap(c_aux, naux, J_3c_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and J_3c_deriv_out buffers must not overlap");
        }
    } else if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1 + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1 + 1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }
    detail::validate_host_finite(c_aux, naux, "c_aux", kCaller);

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        detail::general_contract_3c_deriv1_from_aux_coord_range_gpu(
            ev, coord_begin, coord_end, c_aux, J_3c_deriv_out, ws, cutoff);
        return;
    }

    if (out_elems > 0) {
        std::fill_n(J_3c_deriv_out, out_elems, 0.0);
    }
    if (out_elems == 0 || naux == 0 || zero_op) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_shell_l1_norms(aux_basis, c_aux, kCaller);

    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/1, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    detail::GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    double* d_c_aux = scratch.upload(c_aux, naux);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const double half_eff_cutoff = 0.5 * ctx.eff_cutoff;

    const int nsh_aux = aux_cache.nshells;
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, detail::kMaxDfCphfOutDoubles / nbf2);

    detail::DfTaskWaveLauncher<detail::Df3cContractTask> waves;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        detail::GpuScratchScope win_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * nbf2;
        double* d_J_out = win_scope.zero<double>(win_elems);

        auto flush_batch = [&]() {
            waves.flush(
                ws_impl.scratch_arena, stream,
                [&](const detail::Df3cContractTask* d_t1, std::size_t n_t1,
                    detail::GpuScratchScope&) {
                    const unsigned int grid = static_cast<unsigned int>(
                        (n_t1 + detail::kDfCphfThreads - 1u) / detail::kDfCphfThreads);
                    detail::df_3c_deriv1_from_aux_tier1_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t1, static_cast<int>(n_t1), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        d_c_aux, nbf, ctx.rsh, ctx.prescale, tables_view, d_J_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                },
                [&](const detail::Df3cContractTask* d_t2, std::size_t n_t2, int,
                    detail::GpuScratchScope&) {
                    const unsigned int grid =
                        std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                    detail::df_3c_deriv1_from_aux_tier2_kernel<<<
                        grid, detail::kDfCphfThreads, 0, stream>>>(
                        d_t2, static_cast<int>(n_t2), sub_c0, sub_c1,
                        aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        d_c_aux, nbf, ctx.rsh, ctx.prescale, tables_view, d_J_out);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                });
        };

        const auto& obs_host_shells = obs_basis.shells();
        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const int atom_hi = obs_basis.shell_atom(kp.i);
            const int atom_lo = obs_basis.shell_atom(kp.j);
            const int l_obs_sum =
                obs_host_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
                obs_host_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

            for (int p = 0; p < nsh_aux; ++p) {
                const double cp_l1 = c_l1[static_cast<std::size_t>(p)];
                if (!(cp_l1 > 0.0)) continue;
                const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
                if (sp.nprim_pairs <= 0) continue;
                const int atoms_c[3] = {sp.atom, atom_hi, atom_lo};
                if (atoms_c[0] == atoms_c[1] && atoms_c[1] == atoms_c[2]) continue;

                int uniq[3]{-1, -1, -1};
                if (detail::collect_active_df3c_atoms_device(atoms_c, sub_c0, sub_c1, uniq) <= 0) {
                    continue;
                }
                if (ctx.use_sb) {
                    if (ctx.sb->max_triplet_bound_d1(p, kp.i, kp.j) *
                            ctx.sb_scale * ctx.abs_ps * cp_l1 <
                        half_eff_cutoff) {
                        continue;
                    }
                }

                const detail::Df3cContractTask t{p, pair_idx};
                if (sp.l + l_obs_sum <= 3) {
                    waves.push_tier1(t);
                } else {
                    waves.push_tier2(t);
                }
                if (waves.size() >= detail::kMaxDfCphfTasksPerBatch) {
                    flush_batch();
                }
            }
        }
        flush_batch();

        win_scope.copy_d2h(J_3c_deriv_out + (sub_c0 - coord_begin) * nbf2, d_J_out, win_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu
