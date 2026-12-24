// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for 3-centre Density-Fitting (`BraKet::xs_xx`
// and `BraKet::xx_xs`):
//   - `gpu::contract_3c_to_aux`   -> unified batch Rys/general driver (`ndens = 1`)
//   - `gpu::contract_3c_from_aux` -> unified batch Rys/general driver (`nvecs = 1`)
//   - `gpu::contract_3c_deriv1`   (`d1`: nuclear energy gradient contribution)
//   - `gpu::contract_3c_deriv2`   (`d2`: nuclear energy Hessian contribution)

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/deriv_hermite_common.cuh"
#include "df/df_contraction_kernels.cuh"
#include "df/df_driver_common.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "df/df_drivers.hpp"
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

inline constexpr int kDf3cContractThreads = 128;
inline constexpr std::size_t kMaxDf3cContractTasksPerBatch = 1u << 20;  // 1M tasks (8 MB)

// ---------------------------------------------------------------------------
// 1. `contract_3c_deriv1` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 17.1 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_contract_d1_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[18];
    double w1[18];
    contract_3c_d1_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux, d_D, nbf, rsh, prescale, tables, w0, w1, d_grad);
}

struct Df3cContractD1BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    const double* c_cart;
    const double* w_cart;
    double acc6[6];

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int elem = static_cast<int>(threadIdx.x); elem < ncart3; elem += kDf3cContractThreads) {
            const int ia = elem / nh_nl;
            const int bc = elem % nh_nl;
            const double w = c_cart[ia] * w_cart[bc];
            if (w == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, bc / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, bc % n_lo);
            double d6[6];
            eval_df3c_d1_6_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d6);
            for (int s = 0; s < 6; ++s) {
                acc6[s] = std::fma(w, d6[s], acc6[s]);
            }
        }
    }
};

__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_contract_d1_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ double s_c0[28];
    __shared__ double s_c1[28];
    __shared__ double s_warp_red[6][4];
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

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int idx = tid; idx < total_obs_dim; idx += kDf3cContractThreads) {
            const int a = idx / dim_lo;
            const int b = idx % dim_lo;
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
            s_w0[idx] = same_obs ? d_D[mu * nbf + nu]
                                 : (d_D[mu * nbf + nu] + d_D[nu * nbf + mu]);
        }
        __syncthreads();

        if (tid == 0) {
            (void)load_aux_shell_weight_cart_serial_device(
                sp, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
            s_w_cart = transform_2axis_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<1>(sp.l, s_hi.l, s_lo.l);
        const int n_lo = gpu_ncart(s_lo.l);
        const int nh_nl = gpu_ncart(s_hi.l) * n_lo;
        const int ncart3 = gpu_ncart(sp.l) * nh_nl;

        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cContractD1BlockPolicy policy{
            meta, n_lo, nh_nl, ncart3, s_c1, s_w_cart, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        for_each_df3c_rys_vrr_root_device<1>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        for (int s = 0; s < 6; ++s) {
            const double v = warp_reduce_sum_f64(policy.acc6[s]);
            if (lane_id == 0) s_warp_red[s][warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            double tot6[6];
            for (int s = 0; s < 6; ++s) {
                tot6[s] = s_warp_red[s][0] + s_warp_red[s][1] +
                          s_warp_red[s][2] + s_warp_red[s][3];
            }
            scatter_df3c_d1_contracted_grad_atomic_device(
                atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], tot6, d_grad);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_deriv2` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 14.1 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_contract_d2_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[9];
    double w1[9];
    contract_3c_d2_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux, d_D, nbf, ncoords, rsh, prescale, tables, w0, w1, d_hess);
}

struct Df3cContractD2BlockPolicy {
    Df3cRysMeta meta;
    int n_lo;
    int nh_nl;
    int ncart3;
    const double* c_cart;
    const double* w_cart;
    double acc21[21];

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&two_a)[3]) noexcept
    {
        const int c0 = meta.c0;
        const int c1 = meta.c1;
        for (int elem = static_cast<int>(threadIdx.x); elem < ncart3; elem += kDf3cContractThreads) {
            const int ia = elem / nh_nl;
            const int bc = elem % nh_nl;
            const double w = c_cart[ia] * w_cart[bc];
            if (w == 0.0) continue;
            const GpuCcaComp cp = gpu_cca_component(meta.lp, ia);
            const GpuCcaComp ch = gpu_cca_component(meta.l_hi, bc / n_lo);
            const GpuCcaComp cl = gpu_cca_component(meta.l_lo, bc % n_lo);
            double d21[21];
            eval_df3c_d2_21_from_vrr_device(
                cp, ch, cl, meta.s_k, meta.s_l,
                c0, meta.step_c[c0], two_a[c0],
                c1, meta.step_c[c1], two_a[c1],
                vrr_x, vrr_y, vrr_z, d21);
            for (int s = 0; s < 21; ++s) {
                acc21[s] = std::fma(w, d21[s], acc21[s]);
            }
        }
    }
};

__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_contract_d2_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w0[225];
    __shared__ double s_w1[225];
    __shared__ double s_c0[21];
    __shared__ double s_c1[21];
    __shared__ double s_warp_red[21][4];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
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

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int idx = tid; idx < total_obs_dim; idx += kDf3cContractThreads) {
            const int a = idx / dim_lo;
            const int b = idx % dim_lo;
            const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
            s_w0[idx] = same_obs ? d_D[mu * nbf + nu]
                                 : (d_D[mu * nbf + nu] + d_D[nu * nbf + mu]);
        }
        __syncthreads();

        if (tid == 0) {
            (void)load_aux_shell_weight_cart_serial_device(
                sp, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
            s_w_cart = transform_2axis_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<2>(sp.l, s_hi.l, s_lo.l);
        const int n_lo = gpu_ncart(s_lo.l);
        const int nh_nl = gpu_ncart(s_hi.l) * n_lo;
        const int ncart3 = gpu_ncart(sp.l) * nh_nl;

        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cContractD2BlockPolicy policy{
            meta, n_lo, nh_nl, ncart3, s_c1, s_w_cart, {}};
        for_each_df3c_rys_vrr_root_device<2>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        for (int s = 0; s < 21; ++s) {
            const double v = warp_reduce_sum_f64(policy.acc21[s]);
            if (lane_id == 0) s_warp_red[s][warp_id] = v;
        }
        __syncthreads();

        if (tid == 0) {
            double tot21[21];
            for (int s = 0; s < 21; ++s) {
                tot21[s] = s_warp_red[s][0] + s_warp_red[s][1] +
                           s_warp_red[s][2] + s_warp_red[s][3];
            }
            scatter_df3c_d2_contracted_hess_atomic_device(
                atoms_c[meta.c0], atoms_c[meta.c1], atoms_c[meta.drop_c], ncoords, tot21, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. 4-Warp AO-Hermite J-Engine 3c DF `d1` kernel (`contract_3c_deriv1`)
//    (`l_aux <= 4`, `l_obs_i, l_obs_j <= 3`, `l_aux + l_obs_i + l_obs_j <= 11`,
//     `0 B` local stack, `0 B` global scratch, `41.0 KB < 48 KB` shared memory,
//     reusing `obs_cache.d_e_tilde` + `tables.aux_sparse_ehat`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 2) void df_3c_contract_d1_hermite_4warp_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const std::int64_t* __restrict__ obs_pair_e_offsets,
    const double* __restrict__ d_obs_e_tilde,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D,
    std::size_t nbf,
    int natoms,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    __shared__ double s_R_warp[4][552];      // `>= max(nherm(12)=455, 3*184=552)`
    __shared__ double s_w_obs_warp[4][100];  // `<= 10 * 10`
    __shared__ double s_d0_warp[4][84];      // `nherm(6) = 84`
    __shared__ double s_d1_warp[4][360];     // `3 * nherm(7) = 360`
    __shared__ double s_c_warp[4][35];       // `nherm(4) = 35`
    __shared__ GpuSmallAxisCsr s_csr1_warp[4];
    __shared__ GpuSmallAxisCsr s_csr2_warp[4];
    __shared__ std::uint8_t s_tuv[120][3];

    if (num_tasks <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        fill_hermite_tuv_table_device(7, *tables.hermite12, s_tuv);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = static_cast<int>(blockIdx.x) * 4 + warp_id;
    const int warp_step = static_cast<int>(gridDim.x) * 4;
    constexpr unsigned int kFullMask = 0xffffffffu;

    double* s_R = s_R_warp[warp_id];
    double* s_w_obs = s_w_obs_warp[warp_id];
    double* s_d0 = s_d0_warp[warp_id];
    double* s_d1 = s_d1_warp[warp_id];
    double* s_c = s_c_warp[warp_id];
    GpuSmallAxisCsr& csr1 = s_csr1_warp[warp_id];
    GpuSmallAxisCsr& csr2 = s_csr2_warp[warp_id];

    for (int t_idx = global_warp; t_idx < num_tasks; t_idx += warp_step) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int atoms[4] = {sp.atom, -1, s_hi.atom, s_lo.atom};
        if (sp.atom == s_hi.atom && s_hi.atom == s_lo.atom) continue;
        if (sp.atom < 0 && s_hi.atom < 0 && s_lo.atom < 0) continue;

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int dim_obs = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_sh = (kp_entry.i == kp_entry.j);

        double my_w_l1 = 0.0;
        for (int ab = lane; ab < dim_obs; ab += 32) {
            const std::size_t mu = bf_hi + static_cast<std::size_t>(ab / dim_lo);
            const std::size_t nu = bf_lo + static_cast<std::size_t>(ab % dim_lo);
            const double dval = same_sh
                ? gpu_ldg(d_D + mu * nbf + nu)
                : (gpu_ldg(d_D + mu * nbf + nu) + gpu_ldg(d_D + nu * nbf + mu));
            const double wv = prescale * dval;
            s_w_obs[ab] = wv;
            my_w_l1 += std::abs(wv);
        }
        my_w_l1 = warp_reduce_sum_f64(my_w_l1);
        if (__shfl_sync(kFullMask, my_w_l1, 0) == 0.0) continue;

        double my_c_l1 = 0.0;
        const auto bf_p = static_cast<std::size_t>(sp.bf_offset);
        for (int a = lane; a < sp.dim_out; a += 32) {
            my_c_l1 += std::abs(gpu_ldg(d_c_aux + bf_p + static_cast<std::size_t>(a)));
        }
        my_c_l1 = warp_reduce_sum_f64(my_c_l1);
        if (__shfl_sync(kFullMask, my_c_l1, 0) == 0.0) continue;

        const bool obs_same_atom = (s_hi.atom == s_lo.atom);
        const bool diff2 = (s_lo.l < s_hi.l);
        const int kd1 = diff2 ? 0 : 1;
        const int kd2 = diff2 ? 1 : 0;

        if (!obs_same_atom && lane == 0) {
            const auto& ftab = *tables.fused_xform;
            init_small_axis_csr_serial_device(
                s_hi.l, static_cast<GpuAxisMode>(s_hi.axis_mode), ftab, csr1);
            init_small_axis_csr_serial_device(
                s_lo.l, static_cast<GpuAxisMode>(s_lo.axis_mode), ftab, csr2);
        }
        __syncwarp(kFullMask);

        const int l_aux = sp.l;
        const int l_obs = s_hi.l + s_lo.l;
        const int L_r = l_aux + l_obs + 1;
        const int nherm_aux = gpu_num_hermite(l_aux);
        const int nherm_obs = gpu_num_hermite(l_obs);
        const int nherm_obs1 = gpu_num_hermite(l_obs + 1);
        const int e_obs_sz = nherm_obs * dim_obs;
        const std::int64_t obs_e_base = obs_pair_e_offsets[task.obs_pair_idx];

        const GpuAuxSparseEHat& g_ehat =
            tables.aux_sparse_ehat[gpu_aux_sparse_ehat_table_index(
                l_aux, static_cast<GpuAxisMode>(sp.axis_mode))];
        const GpuRysPreparedPair* aux_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* obs_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        double my_cm[3]{0.0, 0.0, 0.0};
        double my_obs_d1[3]{0.0, 0.0, 0.0};

        for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = obs_pp[ik];
            const double* g_e_obs =
                d_obs_e_tilde + obs_e_base + static_cast<std::int64_t>(ik) * e_obs_sz;

            for (int q = lane; q < nherm_obs; q += 32) {
                double sum = 0.0;
                const double* eq = g_e_obs + q * dim_obs;
                for (int ab = 0; ab < dim_obs; ++ab) {
                    sum = std::fma(gpu_ldg(eq + ab), s_w_obs[ab], sum);
                }
                const int ord_q =
                    static_cast<int>(s_tuv[q][0]) +
                    static_cast<int>(s_tuv[q][1]) +
                    static_cast<int>(s_tuv[q][2]);
                s_d0[q] = ((ord_q & 1) != 0) ? -sum : sum;
            }
            __syncwarp(kFullMask);

            if (!obs_same_atom) {
                if (lane < 3) {
                    build_gen_hermite_e_axis_device(
                        s_hi.l + kd1, s_lo.l + kd2,
                        kp.half_inv,
                        kp.minus_first[lane], kp.minus_second[lane],
                        s_R + lane * kDeriv1HermiteEAxisStride3);
                }
                __syncwarp(kFullMask);

                const double* Ex = s_R;
                const double* Ey = s_R + kDeriv1HermiteEAxisStride3;
                const double* Ez = s_R + 2 * kDeriv1HermiteEAxisStride3;
                const double kpref = kp.pref;
                const double ta1 = kp.two_alpha_a;
                const double ta2 = kp.two_alpha_b;

                for (int q = lane; q < nherm_obs1; q += 32) {
                    const int tq = static_cast<int>(s_tuv[q][0]);
                    const int uq = static_cast<int>(s_tuv[q][1]);
                    const int vq = static_cast<int>(s_tuv[q][2]);
                    double sx_acc = 0.0, sy_acc = 0.0, sz_acc = 0.0;
                    for (int ab = 0; ab < dim_obs; ++ab) {
                        const double wv = s_w_obs[ab];
                        if (wv == 0.0) continue;
                        double dx_s = 0.0, dy_s = 0.0, dz_s = 0.0;
                        eval_pair_csr_d1_3_device(
                            ab / dim_lo, ab % dim_lo, tq, uq, vq,
                            kd1, kd2, ta1, ta2, Ex, Ey, Ez, csr1, csr2,
                            dx_s, dy_s, dz_s);
                        sx_acc = std::fma(wv, dx_s, sx_acc);
                        sy_acc = std::fma(wv, dy_s, sy_acc);
                        sz_acc = std::fma(wv, dz_s, sz_acc);
                    }
                    const double k_sgn = (((tq + uq + vq) & 1) != 0) ? -kpref : kpref;
                    s_d1[0 * nherm_obs1 + q] = k_sgn * sx_acc;
                    s_d1[1 * nherm_obs1 + q] = k_sgn * sy_acc;
                    s_d1[2 * nherm_obs1 + q] = k_sgn * sz_acc;
                }
                __syncwarp(kFullMask);
            }

            for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
                const GpuRysPreparedPair bp = aux_pp[ip];
                for (int p = lane; p < nherm_aux; p += 32) s_c[p] = 0.0;
                __syncwarp(kFullMask);

                if (lane == 0) {
                    const double bpref = bp.pref;
                    const double hinv = bp.half_inv;
                    for (int a = 0; a < sp.dim_out; ++a) {
                        const double ca =
                            bpref * gpu_ldg(d_c_aux + bf_p + static_cast<std::size_t>(a));
                        if (ca == 0.0) continue;
                        const int e0 = g_ehat.row_ptr[a];
                        const int e1 = g_ehat.row_ptr[a + 1];
                        for (int e = e0; e < e1; ++e) {
                            const int hp = gpu_hermite_index(
                                static_cast<int>(g_ehat.t1[e]),
                                static_cast<int>(g_ehat.u1[e]),
                                static_cast<int>(g_ehat.v1[e]));
                            s_c[hp] = std::fma(
                                ca * gpu_ldg(&g_ehat.val[e]),
                                gpu_int_pow_small(hinv, static_cast<int>(g_ehat.sigma_pow[e])),
                                s_c[hp]);
                        }
                    }
                }
                __syncwarp(kFullMask);

                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                const double rsqrt_s = gpu_rsqrt(bp.zeta + kp.zeta);
                const double ex41 = rsqrt_s * rsqrt_s;
                const double rho = (bp.zeta * kp.zeta) * ex41;
                const double base_pref = kGpuTwoPi52 * rsqrt_s;

                eval_rsh_hermite_r12_warp_device(
                    L_r, rho, pq, base_pref, rsh, tables, s_R);

                const int pq0_tot = nherm_aux * nherm_obs;
                for (int idx = lane; idx < pq0_tot; idx += 32) {
                    const int p = idx / nherm_obs;
                    const int q = idx % nherm_obs;
                    const double cpq = s_c[p] * s_d0[q];
                    if (cpq == 0.0) continue;
                    const int ts = static_cast<int>(s_tuv[p][0]) + static_cast<int>(s_tuv[q][0]);
                    const int us = static_cast<int>(s_tuv[p][1]) + static_cast<int>(s_tuv[q][1]);
                    const int vs = static_cast<int>(s_tuv[p][2]) + static_cast<int>(s_tuv[q][2]);
                    my_cm[0] = std::fma(cpq, s_R[gpu_hermite_index(ts + 1, us, vs)], my_cm[0]);
                    my_cm[1] = std::fma(cpq, s_R[gpu_hermite_index(ts, us + 1, vs)], my_cm[1]);
                    my_cm[2] = std::fma(cpq, s_R[gpu_hermite_index(ts, us, vs + 1)], my_cm[2]);
                }

                if (!obs_same_atom) {
                    const int pq1_tot = nherm_aux * nherm_obs1;
                    for (int idx = lane; idx < pq1_tot; idx += 32) {
                        const int p = idx / nherm_obs1;
                        const int q = idx % nherm_obs1;
                        const double cp = s_c[p];
                        if (cp == 0.0) continue;
                        const int ts = static_cast<int>(s_tuv[p][0]) + static_cast<int>(s_tuv[q][0]);
                        const int us = static_cast<int>(s_tuv[p][1]) + static_cast<int>(s_tuv[q][1]);
                        const int vs = static_cast<int>(s_tuv[p][2]) + static_cast<int>(s_tuv[q][2]);
                        const double rv = cp * s_R[gpu_hermite_index(ts, us, vs)];
                        my_obs_d1[0] = std::fma(rv, s_d1[0 * nherm_obs1 + q], my_obs_d1[0]);
                        my_obs_d1[1] = std::fma(rv, s_d1[1 * nherm_obs1 + q], my_obs_d1[1]);
                        my_obs_d1[2] = std::fma(rv, s_d1[2 * nherm_obs1 + q], my_obs_d1[2]);
                    }
                }
                __syncwarp(kFullMask);
            }
        }

        double f_cm[3]{}, f_od1[3]{};
        for (int ax = 0; ax < 3; ++ax) {
            f_cm[ax] = warp_reduce_sum_f64(my_cm[ax]);
            f_od1[ax] = warp_reduce_sum_f64(my_obs_d1[ax]);
        }
        if (lane == 0) {
            double forces[4][3]{};
            for (int ax = 0; ax < 3; ++ax) {
                forces[0][ax] = f_cm[ax];
                if (obs_same_atom) {
                    forces[2][ax] = -f_cm[ax];
                } else if (!diff2) {
                    forces[2][ax] = f_od1[ax];
                    forces[3][ax] = -f_cm[ax] - f_od1[ax];
                } else {
                    forces[3][ax] = f_od1[ax];
                    forces[2][ax] = -f_cm[ax] - f_od1[ax];
                }
            }
            scatter_coalesced_quartet_forces_device(atoms, forces, natoms, d_grad);
        }
        __syncwarp(kFullMask);
    }
}

}  // namespace

}  // namespace detail

void contract_3c_to_aux(
    const Evaluator& ev,
    const double* D,
    double* v_aux_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev, /*ndens=*/1u, D, v_aux_out, /*io_is_device=*/false,
        ws, cutoff, dnorms, "libaoint::gpu::contract_3c_to_aux");
}

void contract_3c_from_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev, /*nvecs=*/1u, c_aux, J_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_from_aux");
}

namespace {

void contract_3c_deriv_common(
    int required_deriv,
    const char* caller,
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* out_buf,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    detail::decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
    const std::size_t out_len =
        (required_deriv == 1)
            ? ncoords
            : detail::checked_mul_size(ncoords, ncoords, caller);
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_size(nbf, nbf, caller);

    if (out_len > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        if ((naux > 0 && detail::buffers_overlap(c_aux, naux, out_buf, out_len)) ||
            (nbf2 > 0 && detail::buffers_overlap(D, nbf2, out_buf, out_len))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    }
    if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null c_aux buffer");
    }
    if (nbf2 > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (dnorms != nullptr) {
        detail::validate_shell_block_norms(*dnorms, obs_basis, caller);
    }
    detail::validate_host_finite(c_aux, naux, "c_aux", caller);
    detail::validate_host_finite(D, nbf2, "D", caller);
    if (out_len > 0) {
        std::fill_n(out_buf, out_len, 0.0);
    }
    if (out_len == 0 || naux == 0 || nbf == 0) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_shell_l1_norms(aux_basis, c_aux, caller);

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        if (required_deriv == 1) {
            detail::general_contract_3c_deriv1_gpu(ev, c_aux, D, out_buf, ws, cutoff, dnorms);
        } else {
            detail::general_contract_3c_deriv2_gpu(ev, c_aux, D, out_buf, ws, cutoff, dnorms);
        }
        return;
    }

    const detail::GpuRshParams rsh_chk =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (zero_op || rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr == nullptr) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }
    if (!(dn_ptr->global_l1_max > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    detail::Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, required_deriv, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    auto& obs_cache = ws_impl.basis_cache;
    const int nsh_aux = aux_cache.nshells;
    const int nsh_obs = obs_cache.nshells;

    std::vector<int> active_aux;
    active_aux.reserve(static_cast<std::size_t>(nsh_aux));
    for (int p = 0; p < nsh_aux; ++p) {
        const auto sp_u = static_cast<std::size_t>(p);
        if (aux_cache.host_shells[sp_u].nprim_pairs <= 0 || !(c_l1[sp_u] > 0.0)) continue;
        active_aux.push_back(p);
    }
    if (active_aux.empty() || obs_cache.host_shell_pairs.empty()) return;

    detail::GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    double* d_c_aux = scratch.upload(c_aux, naux);
    double* d_D = scratch.upload(D, nbf2);
    double* d_out = scratch.zero<double>(out_len);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool have_obs_e_tilde =
        (required_deriv == 1) ? obs_cache.ensure_e_tilde_cache(tables_view, stream) : false;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const unsigned int max_hermite_4warp_blocks =
        static_cast<unsigned int>(std::max(1, 32 * ws_impl.multi_processor_count));
    const int tier1_lsum_cap = (required_deriv == 1) ? 3 : 2;

    std::vector<detail::Df3cContractTask> hermite_tasks;
    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    auto flush_batch = [&]() {
        const std::size_t n_hm = hermite_tasks.size();
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_hm + n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_hm + n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), hermite_tasks.begin(), hermite_tasks.end());
        upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
        upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
        detail::GpuScratchScope wave_scope(ws_impl.scratch_arena, stream);
        detail::Df3cContractTask* d_tasks =
            wave_scope.upload(upload_buf.data(), upload_buf.size());

        if (required_deriv == 1) {
            if (n_hm > 0) {
                const unsigned int grid = std::min(
                    static_cast<unsigned int>((n_hm + 3u) / 4u), max_hermite_4warp_blocks);
                detail::df_3c_contract_d1_hermite_4warp_kernel<<<grid, 128u, 0, stream>>>(
                    d_tasks, static_cast<int>(n_hm),
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    obs_cache.d_pair_e_offsets.data(), obs_cache.d_e_tilde.data(),
                    d_c_aux, d_D, nbf, natoms, ctx.rsh, ctx.prescale, tables_view, d_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + detail::kDf3cContractThreads - 1u) / detail::kDf3cContractThreads);
                detail::df_3c_contract_d1_tier1_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    d_tasks + n_hm, static_cast<int>(n_t1),
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_aux, d_D, nbf, ctx.rsh, ctx.prescale, tables_view, d_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_contract_d1_tier2_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    d_tasks + n_hm + n_t1, static_cast<int>(n_t2),
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_aux, d_D, nbf, ctx.rsh, ctx.prescale, tables_view, d_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        } else {
            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + detail::kDf3cContractThreads - 1u) / detail::kDf3cContractThreads);
                detail::df_3c_contract_d2_tier1_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(n_t1),
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_aux, d_D, nbf, ncoords, ctx.rsh, ctx.prescale, tables_view, d_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_contract_d2_tier2_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    d_tasks + n_t1, static_cast<int>(n_t2),
                    aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    d_c_aux, d_D, nbf, ncoords, ctx.rsh, ctx.prescale, tables_view, d_out);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
        hermite_tasks.clear();
        tier1_tasks.clear();
        tier2_tasks.clear();
    };

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        const double w_l1 =
            ((kp.i == kp.j) ? 1.0 : 2.0) *
            dn_ptr->pair_l1[static_cast<std::size_t>(kp.i) * static_cast<std::size_t>(nsh_obs) +
                            static_cast<std::size_t>(kp.j)];
        if (!(w_l1 > 0.0)) continue;

        const int ai = obs_basis.shell_atom(kp.i);
        const int aj = obs_basis.shell_atom(kp.j);
        const int li_obs = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
        const int lj_obs = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
        const int l_obs_sum = li_obs + lj_obs;
        const bool obs_pair_hm_ok =
            have_obs_e_tilde && (li_obs <= 3) && (lj_obs <= 3) &&
            (obs_cache.host_pair_e_offsets[static_cast<std::size_t>(pair_idx)] >= 0);
        const double pair_fac = ctx.sb_scale * ctx.abs_ps * w_l1;

        for (const int p : active_aux) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.atom == ai && ai == aj) continue;
            if (ctx.use_sb) {
                const double bnd =
                    (required_deriv == 1)
                        ? ctx.sb->max_triplet_bound_d1(p, kp.i, kp.j)
                        : ctx.sb->max_triplet_bound_d2(p, kp.i, kp.j);
                if (bnd * pair_fac * c_l1[static_cast<std::size_t>(p)] < ctx.eff_cutoff) {
                    continue;
                }
            }
            const detail::Df3cContractTask t{p, pair_idx};
            if (obs_pair_hm_ok && (sp.l <= 4) && (sp.l + l_obs_sum <= 11)) {
                hermite_tasks.push_back(t);
            } else if (sp.l + l_obs_sum <= tier1_lsum_cap) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
            }
            if (hermite_tasks.size() + tier1_tasks.size() + tier2_tasks.size() >=
                detail::kMaxDf3cContractTasksPerBatch) {
                flush_batch();
            }
        }
    }
    flush_batch();

    scratch.copy_d2h(out_buf, d_out, out_len);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

void contract_3c_deriv1(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_3c_deriv_common(
        1, "libaoint::gpu::contract_3c_deriv1",
        ev, c_aux, D, grad_out, ws, cutoff, dnorms);
}

void contract_3c_deriv2(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    contract_3c_deriv_common(
        2, "libaoint::gpu::contract_3c_deriv2",
        ev, c_aux, D, hess_out, ws, cutoff, dnorms);
}

}  // namespace libaoint::gpu
