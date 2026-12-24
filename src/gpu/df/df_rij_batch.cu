// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for 3-centre Density-Fitting
// (`BraKet::xs_xx` and `BraKet::xx_xs`, `deriv_order == 0`) multi-density batch
// RI-J contractions:
//   - `gpu::contract_3c_to_aux_batch`
//   - `gpu::contract_3c_from_aux_batch`

#include "libaoint/gpu/df.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "df/df_batch_half_kernels.cuh"
#include "df/df_driver_common.hpp"
#include "df/df_drivers.hpp"
#include "df/df_hermite_j.hpp"
#include "general_2body/general_2body_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// ---------------------------------------------------------------------------
// 1. `contract_3c_to_aux_batch` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 ("1 Warp = 1 Density", `sub_nd <= 4`):
//    Static shared memory = 41,096 B (`40.13 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_to_aux_batch_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux_batch)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w_cart_all[kMaxDf3cBatchSubSize * 36];
    double w_tmp[36];
    contract_3c_to_aux_batch_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_D_batch, sub_nd, nbf, naux, rsh, prescale, tables,
        w_cart_all, w_tmp, d_v_aux_batch);
}

struct Df3cToAuxBatchBlockPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int np;
    int n_lo;
    int ncart_obs;
    int s_k;
    int s_l;
    int lane_id;
    bool warp_active;
    const double* w_d;
    double* u_loc;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&)[3]) const noexcept
    {
        if (!warp_active) return;
        for (int bc = lane_id; bc < ncart_obs; bc += 32) {
            const double w = w_d[bc];
            if (w == 0.0) continue;
            const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
            const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
            const int off_x = cl.lx * s_l + ch.lx * s_k;
            const int off_y = cl.ly * s_l + ch.ly * s_k;
            const int off_z = cl.lz * s_l + ch.lz * s_k;
            for (int ia = 0; ia < np; ++ia) {
                const GpuCcaComp cp = gpu_cca_component(lp, ia);
                const double v =
                    vrr_x[off_x + cp.lx] *
                    vrr_y[off_y + cp.ly] *
                    vrr_z[off_z + cp.lz];
                u_loc[ia] = std::fma(w, v, u_loc[ia]);
            }
        }
    }
};

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_to_aux_batch_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D_batch,
    int sub_nd,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux_batch)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w_cart[kMaxDf3cBatchSubSize][784];
    __shared__ double s_xform_tmp[784];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ const double* s_w_ptr;
    __shared__ int s_total_roots;
    __shared__ unsigned int s_active_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const std::size_t nbf2 = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        if (tid == 0) s_active_mask = 0u;
        __syncthreads();

        for (int d = 0; d < sub_nd; ++d) {
            const double* d_D = d_D_batch + static_cast<std::size_t>(d) * nbf2;
            for (int idx = tid; idx < total_obs_dim; idx += kDf3cBatchThreads) {
                const int a = idx / dim_lo;
                const int b = idx % dim_lo;
                const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                s_w_cart[d][idx] = same_obs
                    ? d_D[mu * nbf + nu]
                    : (d_D[mu * nbf + nu] + d_D[nu * nbf + mu]);
            }
            __syncthreads();

            if (tid == 0) {
                s_w_ptr = transform_2axis_weight_transpose_serial_device(
                    l_hi, l_lo,
                    static_cast<GpuAxisMode>(s_hi.axis_mode),
                    static_cast<GpuAxisMode>(s_lo.axis_mode),
                    prescale, *tables.fused_xform,
                    s_w_cart[d], s_xform_tmp);
            }
            __syncthreads();

            if (s_w_ptr != s_w_cart[d]) {
                for (int k = tid; k < ncart_obs; k += kDf3cBatchThreads) {
                    s_w_cart[d][k] = s_xform_tmp[k];
                }
                __syncthreads();
            }

            if (tid == 0) {
                for (int k = 0; k < ncart_obs; ++k) {
                    if (s_w_cart[d][k] != 0.0) {
                        s_active_mask |= (1u << d);
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const unsigned int active_mask = s_active_mask;
        if (active_mask == 0u) continue;

        const bool warp_active =
            (warp_id < sub_nd) && ((active_mask & (1u << warp_id)) != 0u);
        double u_loc[36];
        if (warp_active) {
            for (int ia = 0; ia < np; ++ia) u_loc[ia] = 0.0;
        }

        const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cToAuxBatchBlockPolicy policy{
            lp, l_hi, l_lo, np, n_lo, ncart_obs, meta.s_k, meta.s_l,
            lane_id, warp_active, warp_active ? s_w_cart[warp_id] : nullptr, u_loc};
        for_each_df3c_rys_vrr_root_device<0>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        if (warp_active) {
            double* u_cart_d = s_xform_tmp + warp_id * 72;
            double* u_out_d = u_cart_d + 36;
            for (int ia = 0; ia < np; ++ia) {
                const double wsum = warp_reduce_sum_f64(u_loc[ia]);
                if (lane_id == 0) u_cart_d[ia] = wsum;
            }
            if (lane_id == 0) {
                transform_xl_axis_serial_device(
                    lp, static_cast<GpuAxisMode>(sp.axis_mode),
                    1, 1, 1.0, *tables.fused_xform, u_cart_d, u_out_d);
            }
        }
        __syncthreads();

        if (warp_active) {
            const double* u_out_d = s_xform_tmp + warp_id * 72 + 36;
            double* dst =
                d_v_aux_batch + static_cast<std::size_t>(warp_id) * naux +
                static_cast<std::size_t>(sp.bf_offset);
            for (int a = lane_id; a < sp.dim_out; a += 32) {
                if (u_out_d[a] != 0.0) gpu_atomic_add_f64(dst + a, u_out_d[a]);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_from_aux_batch` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 ("1 Warp = 1 Auxiliary Vector", `sub_nv <= 4`):
//    Static shared memory = 42,540 B (`41.54 KB < 48 KB` Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_from_aux_batch_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_batch)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double j_cart_all[kMaxDf3cBatchSubSize * 36];
    double j_tmp[36];
    contract_3c_from_aux_batch_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux_batch, sub_nv, nbf, naux, rsh, prescale, tables,
        j_cart_all, j_tmp, d_J_batch);
}

struct Df3cFromAuxBatchBlockPolicy {
    int lp;
    int l_hi;
    int l_lo;
    int np;
    int n_lo;
    int ncart_obs;
    int s_k;
    int s_l;
    int lane_id;
    bool warp_active;
    const double* c_v;
    double* j_v;

    __device__ inline void operator()(
        const double* __restrict__ vrr_x,
        const double* __restrict__ vrr_y,
        const double* __restrict__ vrr_z,
        const double (&)[3]) const noexcept
    {
        if (!warp_active) return;
        for (int bc = lane_id; bc < ncart_obs; bc += 32) {
            const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
            const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
            const int off_x = cl.lx * s_l + ch.lx * s_k;
            const int off_y = cl.ly * s_l + ch.ly * s_k;
            const int off_z = cl.lz * s_l + ch.lz * s_k;
            double sum = 0.0;
            for (int ia = 0; ia < np; ++ia) {
                const double ca = c_v[ia];
                if (ca == 0.0) continue;
                const GpuCcaComp cp = gpu_cca_component(lp, ia);
                const double v =
                    vrr_x[off_x + cp.lx] *
                    vrr_y[off_y + cp.ly] *
                    vrr_z[off_z + cp.lz];
                sum = std::fma(ca, v, sum);
            }
            j_v[bc] += sum;
        }
    }
};

__global__ __launch_bounds__(kDf3cBatchThreads) void df_3c_from_aux_batch_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_c_aux_batch,
    int sub_nv,
    std::size_t nbf,
    std::size_t naux,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_J_batch)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_j_cart[kMaxDf3cBatchSubSize][784];
    __shared__ double s_xform_tmp[784];
    __shared__ double s_c_cart[kMaxDf3cBatchSubSize][36];
    __shared__ double s_c_tmp[36];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ const double* s_j_blk;
    __shared__ int s_total_roots;
    __shared__ unsigned int s_active_mask;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const std::size_t nbf2 = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        if (tid == 0) {
            unsigned int mask = 0u;
            for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
                (void)load_aux_shell_weight_cart_serial_device(
                    sp, d_c_aux_batch + static_cast<std::size_t>(v_idx) * naux,
                    1.0, *tables.fused_xform, s_c_tmp, s_c_cart[v_idx]);
                for (int ia = 0; ia < np; ++ia) {
                    if (s_c_cart[v_idx][ia] != 0.0) {
                        mask |= (1u << v_idx);
                        break;
                    }
                }
            }
            s_active_mask = mask;
        }
        __syncthreads();

        const unsigned int active_mask = s_active_mask;
        if (active_mask == 0u) continue;

        const bool warp_active =
            (warp_id < sub_nv) && ((active_mask & (1u << warp_id)) != 0u);
        if (warp_active) {
            for (int bc = lane_id; bc < ncart_obs; bc += 32) {
                s_j_cart[warp_id][bc] = 0.0;
            }
        }
        __syncthreads();

        const Df3cRysMeta meta = make_df3c_rys_meta<0>(lp, l_hi, l_lo);
        DfRysBlockCtx<392> ctx{s_vrr, s_t2, s_pw, &s_total_roots};
        Df3cFromAuxBatchBlockPolicy policy{
            lp, l_hi, l_lo, np, n_lo, ncart_obs, meta.s_k, meta.s_l,
            lane_id, warp_active,
            warp_active ? s_c_cart[warp_id] : nullptr,
            warp_active ? s_j_cart[warp_id] : nullptr};
        for_each_df3c_rys_vrr_root_device<0>(
            sp, aux_prim_pairs, kp_entry, obs_prim_pairs, meta, rsh, tables, ctx, policy);

        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_obs_dim = dim_hi * dim_lo;
        const auto bf_hi = static_cast<std::size_t>(s_hi.bf_offset);
        const auto bf_lo = static_cast<std::size_t>(s_lo.bf_offset);
        const bool same_obs = (kp_entry.i == kp_entry.j);

        for (int v_idx = 0; v_idx < sub_nv; ++v_idx) {
            if ((active_mask & (1u << v_idx)) == 0u) continue;
            if (tid == 0) {
                s_j_blk = transform_2c_axes_serial_device(
                    l_hi, l_lo,
                    static_cast<GpuAxisMode>(s_hi.axis_mode),
                    static_cast<GpuAxisMode>(s_lo.axis_mode),
                    prescale, *tables.fused_xform,
                    s_j_cart[v_idx], s_xform_tmp);
            }
            __syncthreads();

            const double* j_blk = s_j_blk;
            double* d_J = d_J_batch + static_cast<std::size_t>(v_idx) * nbf2;
            for (int idx = tid; idx < total_obs_dim; idx += kDf3cBatchThreads) {
                const double val = j_blk[idx];
                if (val == 0.0) continue;
                const int a = idx / dim_lo;
                const int b = idx % dim_lo;
                const std::size_t mu = bf_hi + static_cast<std::size_t>(a);
                const std::size_t nu = bf_lo + static_cast<std::size_t>(b);
                gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
                if (!same_obs) {
                    gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
                }
            }
            __syncthreads();
        }
    }
}


}  // namespace

void rys_or_general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    double* v_aux_or_d_v,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, obs_basis, caller);
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_size(ndens, nbf2, caller);
    const std::size_t v_elems = checked_mul_size(ndens, naux, caller);

    if (ndens > 0 && d_elems > 0 && D_or_d_D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (!io_is_device) {
        validate_host_finite(D_or_d_D, d_elems, "D", caller);
    }
    if (v_elems > 0) {
        if (v_aux_or_d_v == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null v_aux_out buffer");
        }
        if (buffers_overlap(D_or_d_D, d_elems, v_aux_or_d_v, v_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": D and v_aux_out must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_to_aux_batch_gpu(
            ev, ndens, D_or_d_D, v_aux_or_d_v, io_is_device, ws, cutoff, dnorms_envelope);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (v_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                v_aux_or_d_v, 0, v_elems * sizeof(double), stream));
        } else {
            std::fill_n(v_aux_or_d_v, v_elems, 0.0);
        }
    }
    if (v_elems == 0 || d_elems == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* env_ptr = dnorms_envelope;
    if (env_ptr == nullptr && !io_is_device) {
        if (ndens == 1u) {
            local_env = compute_shell_block_norms(obs_basis, D_or_d_D);
        } else {
            local_env = compute_batch_shell_block_norms(obs_basis, ndens, D_or_d_D);
        }
        env_ptr = &local_env;
    }
    if (env_ptr != nullptr && !(env_ptr->global_l1_max > 0.0)) return;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    const bool use_sb_host = (env_ptr != nullptr) && ctx.use_sb;

    struct AuxCand {
        int p = 0;
        int l = 0;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    aux_cands.reserve(static_cast<std::size_t>(aux_cache.nshells));
    for (int p = 0; p < aux_cache.nshells; ++p) {
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        const double an = ctx.use_sb ? ctx.sb->aux_schwarz_norm(p) : 1.0;
        if (ctx.use_sb && !(an > 0.0)) continue;
        aux_cands.push_back({p, sp.l, an});
    }
    if (aux_cands.empty() || obs_cache.host_shell_pairs.empty()) return;
    if (ctx.use_sb && aux_cands.size() > 1) {
        std::stable_sort(
            aux_cands.begin(), aux_cands.end(),
            [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
    }
    const double max_aux_norm = aux_cands.front().norm;

    const std::size_t max_sub_by_mem =
        (!io_is_device && nbf2 > 0)
            ? std::max<std::size_t>(1u, kMaxDf3cBatchDeviceDoubles / nbf2)
            : static_cast<std::size_t>(kMaxDf3cBatchSubSize);
    const std::size_t sub_cap =
        std::min<std::size_t>(static_cast<std::size_t>(kMaxDf3cBatchSubSize), max_sub_by_mem);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const auto nsh_obs_u = static_cast<std::size_t>(obs_basis.nshells());
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    std::vector<Df3cJEngineAuxCand> herm_aux_cands;
    herm_aux_cands.reserve(aux_cands.size());
    for (const auto& ac : aux_cands) {
        if (ac.l <= 4) {
            Df3cJEngineAuxCand hac{};
            hac.aux_sh = ac.p;
            hac.lp = ac.l;
            hac.scr_val = ac.norm;
            herm_aux_cands.push_back(hac);
        }
    }

    Df3cToAuxHermitePlan herm_plan;
    herm_plan.prepare(
        obs_basis, env_ptr, ctx.sb, ctx.sb_scale, ctx.use_sb,
        ctx.eff_cutoff, ctx.abs_ps, herm_aux_cands, max_aux_norm, sub_cap, ws_impl);

    DfTaskWaveLauncher<Df3cContractTask> waves;

    for (std::size_t d0 = 0; d0 < ndens; d0 += sub_cap) {
        GpuScratchScope sub_scope(ws_impl.scratch_arena, stream);
        const std::size_t sub_nd = std::min(sub_cap, ndens - d0);
        const double* d_D_sub = io_is_device
            ? (D_or_d_D + d0 * nbf2)
            : sub_scope.upload(D_or_d_D + d0 * nbf2, sub_nd * nbf2);
        double* d_v_sub = io_is_device
            ? (v_aux_or_d_v + d0 * naux)
            : sub_scope.zero<double>(sub_nd * naux);

        if (herm_plan.active) {
            herm_plan.execute_sub_batch(
                d_D_sub, sub_nd, nbf, naux, ctx.prescale, ctx.rsh,
                /*compute_l1_on_device=*/(env_ptr == nullptr), d_v_sub, ws_impl);
        }

        const bool need_rys_fallback =
            !herm_plan.active || (aux_cache.max_l > 4) || (obs_cache.max_l > 4) ||
            (aux_cache.max_l + 2 * obs_cache.max_l > 10);
        if (need_rys_fallback) {
            auto flush_batch = [&]() {
                waves.flush(
                    ws_impl.scratch_arena, stream,
                    [&](const Df3cContractTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                        df_3c_to_aux_batch_tier1_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                            d_t1, static_cast<int>(n_t1),
                            aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            d_D_sub, static_cast<int>(sub_nd),
                            nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_v_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    },
                    [&](const Df3cContractTask* d_t2, std::size_t n_t2, int, GpuScratchScope&) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        df_3c_to_aux_batch_tier2_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                            d_t2, static_cast<int>(n_t2),
                            aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            d_D_sub, static_cast<int>(sub_nd),
                            nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_v_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    });
            };

            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                const auto ui = static_cast<std::size_t>(kp.i);
                const auto uj = static_cast<std::size_t>(kp.j);
                double obs_fac = 0.0;
                if (env_ptr != nullptr) {
                    const double w_l1 = (kp.i == kp.j)
                        ? env_ptr->pair_l1[ui * nsh_obs_u + ui]
                        : (env_ptr->pair_l1[ui * nsh_obs_u + uj] +
                           env_ptr->pair_l1[uj * nsh_obs_u + ui]);
                    if (!(w_l1 > 0.0)) continue;
                    if (use_sb_host) {
                        obs_fac = ctx.sb->schwarz_norm(kp.i, kp.j) * ctx.sb_scale * ctx.abs_ps * w_l1;
                        if (max_aux_norm * obs_fac < ctx.eff_cutoff) continue;
                    }
                }

                const int li = obs_shells[ui].contr[0].l;
                const int lj = obs_shells[uj].contr[0].l;
                const int l_obs_sum = li + lj;
                const bool obs_covered = herm_plan.active && (li <= 4 && lj <= 4);
                for (const auto& ac : aux_cands) {
                    if (use_sb_host && ac.norm * obs_fac < ctx.eff_cutoff) break;
                    if (obs_covered && ac.l <= 4 && ac.l + l_obs_sum <= 10) continue;
                    const Df3cContractTask t{ac.p, pair_idx};
                    if (ac.l + l_obs_sum <= 4) {
                        waves.push_tier1(t);
                    } else {
                        waves.push_tier2(t);
                    }
                    if (waves.size() >= kMaxDf3cBatchTasksPerWave) {
                        flush_batch();
                    }
                }
            }
            flush_batch();
        }

        if (!io_is_device) {
            sub_scope.copy_d2h(v_aux_or_d_v + d0 * naux, d_v_sub, sub_nd * naux);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void rys_or_general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_or_d_c,
    double* J_or_d_J,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    bool is_xs_xx = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, is_xs_xx, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(caller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t c_elems = checked_mul_size(nvecs, naux, caller);
    const std::size_t j_elems = checked_mul_size(nvecs, nbf2, caller);

    if (nvecs > 0 && c_elems > 0 && c_aux_or_d_c == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null c_aux buffer");
    }
    if (!io_is_device) {
        validate_host_finite(c_aux_or_d_c, c_elems, "c_aux", caller);
    }
    if (j_elems > 0) {
        if (J_or_d_J == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null J_out buffer");
        }
        if (buffers_overlap(c_aux_or_d_c, c_elems, J_or_d_J, j_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": c_aux and J_out must not overlap");
        }
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    if (!ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega)) {
        general_contract_3c_from_aux_batch_gpu(
            ev, nvecs, c_aux_or_d_c, J_or_d_J, io_is_device, ws, cutoff);
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (j_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                J_or_d_J, 0, j_elems * sizeof(double), stream));
        } else {
            std::fill_n(J_or_d_J, j_elems, 0.0);
        }
    }
    if (j_elems == 0 || c_elems == 0 || ev.is_zero_operator()) return;

    const GpuRshParams rsh_chk = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh_chk.is_zero() || !(std::abs(ev.prescaled_by()) > 0.0)) return;

    Df3cRshContext ctx;
    ctx.prepare(
        ev, aux_basis, obs_basis, /*deriv_order=*/0, cutoff,
        rsh_full, rsh_erf, rsh_omega, /*allow_auto_sb=*/true, ws_impl);

    const auto& aux_cache = ws_impl.aux_cache_a;
    const auto& obs_cache = ws_impl.basis_cache;
    if (obs_cache.host_shell_pairs.empty()) return;

    const int nsh_aux = aux_cache.nshells;
    const auto& aux_sh2bf = aux_basis.shell2bf();
    const bool use_sb_any = ctx.use_sb;
    const bool use_sb = !io_is_device && use_sb_any;

    const std::size_t max_sub_by_mem =
        (!io_is_device && nbf2 > 0)
            ? std::max<std::size_t>(1u, kMaxDf3cBatchDeviceDoubles / nbf2)
            : static_cast<std::size_t>(kMaxDf3cBatchSubSize);
    const std::size_t sub_cap =
        std::min<std::size_t>(static_cast<std::size_t>(kMaxDf3cBatchSubSize), max_sub_by_mem);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    Df3cFromAuxHermitePlan herm_plan;
    herm_plan.prepare_obs(obs_basis, ctx.sb, ctx.sb_scale, use_sb_any, ctx.abs_ps, ws_impl);

    struct WeightedAuxCand {
        int p = 0;
        int l = 0;
        double weighted_norm = 0.0;
    };
    std::vector<WeightedAuxCand> aux_cands;
    DfTaskWaveLauncher<Df3cContractTask> waves;

    for (std::size_t v0 = 0; v0 < nvecs; v0 += sub_cap) {
        const std::size_t sub_nv = std::min(sub_cap, nvecs - v0);

        aux_cands.clear();
        aux_cands.reserve(static_cast<std::size_t>(nsh_aux));
        std::array<std::vector<Df3cJEngineAuxCand>, 5> herm_aux_by_lp;
        std::size_t c_herm_per_vec_doubles = 0;

        for (int p = 0; p < nsh_aux; ++p) {
            const auto sp_u = static_cast<std::size_t>(p);
            const auto& sp = aux_cache.host_shells[sp_u];
            if (sp.nprim_pairs <= 0) continue;
            if (!io_is_device) {
                const std::size_t sz_p = aux_basis.shell_size(p);
                const std::size_t bf_p = aux_sh2bf[sp_u];
                double env_l1 = 0.0;
                for (std::size_t v_rel = 0; v_rel < sub_nv; ++v_rel) {
                    const double* c_v = c_aux_or_d_c + (v0 + v_rel) * naux + bf_p;
                    double s_l1 = 0.0;
                    for (std::size_t a = 0; a < sz_p; ++a) s_l1 += std::abs(c_v[a]);
                    env_l1 = std::max(env_l1, s_l1);
                }
                if (!(env_l1 > 0.0)) continue;
                const double an = use_sb_any ? ctx.sb->aux_schwarz_norm(p) : 1.0;
                const double wn = use_sb ? (an * env_l1) : env_l1;
                if (use_sb && !(wn > 0.0)) continue;
                aux_cands.push_back({p, sp.l, wn});
                if (herm_plan.have_e_cache && sp.l <= 4) {
                    Df3cJEngineAuxCand hac{};
                    hac.aux_sh = p;
                    hac.lp = sp.l;
                    hac.herm_offset = static_cast<std::int64_t>(c_herm_per_vec_doubles * sub_nv);
                    hac.scr_val = use_sb ? wn : 1.0;
                    herm_aux_by_lp[static_cast<std::size_t>(sp.l)].push_back(hac);
                    c_herm_per_vec_doubles +=
                        static_cast<std::size_t>(sp.nprim_pairs) *
                        static_cast<std::size_t>(gpu_num_hermite(sp.l));
                }
            } else {
                const double an = use_sb_any ? ctx.sb->aux_schwarz_norm(p) : 1.0;
                if (use_sb_any && !(an > 0.0)) continue;
                aux_cands.push_back({p, sp.l, 1.0});
                if (herm_plan.have_e_cache && sp.l <= 4) {
                    Df3cJEngineAuxCand hac{};
                    hac.aux_sh = p;
                    hac.lp = sp.l;
                    hac.herm_offset = static_cast<std::int64_t>(c_herm_per_vec_doubles * sub_nv);
                    hac.scr_val = an;
                    herm_aux_by_lp[static_cast<std::size_t>(sp.l)].push_back(hac);
                    c_herm_per_vec_doubles +=
                        static_cast<std::size_t>(sp.nprim_pairs) *
                        static_cast<std::size_t>(gpu_num_hermite(sp.l));
                }
            }
        }
        if (aux_cands.empty()) continue;
        if (use_sb && aux_cands.size() > 1) {
            std::stable_sort(
                aux_cands.begin(), aux_cands.end(),
                [](const WeightedAuxCand& a, const WeightedAuxCand& b) noexcept {
                    return a.weighted_norm > b.weighted_norm;
                });
        }
        const double max_wn = aux_cands.front().weighted_norm;

        const bool aux_sorted_by_scr = (!io_is_device && use_sb);
        std::vector<Df3cJEngineAuxCand> herm_aux_cands;
        Df3cJEngineLpSlices aux_lp_slices{};
        herm_aux_cands.reserve(aux_cands.size());
        for (int lp = 0; lp <= 4; ++lp) {
            auto& vec = herm_aux_by_lp[static_cast<std::size_t>(lp)];
            aux_lp_slices.off[lp] = static_cast<int>(herm_aux_cands.size());
            if (aux_sorted_by_scr && vec.size() > 1) {
                std::stable_sort(
                    vec.begin(), vec.end(),
                    [](const Df3cJEngineAuxCand& a, const Df3cJEngineAuxCand& b) noexcept {
                        return a.scr_val > b.scr_val;
                    });
            }
            herm_aux_cands.insert(herm_aux_cands.end(), vec.begin(), vec.end());
        }
        aux_lp_slices.off[5] = static_cast<int>(herm_aux_cands.size());

        GpuScratchScope sub_scope(ws_impl.scratch_arena, stream);
        const double* d_c_sub = io_is_device
            ? (c_aux_or_d_c + v0 * naux)
            : sub_scope.upload(c_aux_or_d_c + v0 * naux, sub_nv * naux);
        double* d_J_sub = io_is_device
            ? (J_or_d_J + v0 * nbf2)
            : sub_scope.zero<double>(sub_nv * nbf2);

        const bool use_hermite_j = herm_plan.execute_sub_batch(
            herm_aux_cands, aux_lp_slices, c_herm_per_vec_doubles,
            use_sb_any, aux_sorted_by_scr, ctx.eff_cutoff, io_is_device,
            d_c_sub, sub_nv, nbf, naux, ctx.prescale, ctx.rsh, d_J_sub, ws_impl);

        const bool need_rys_fallback =
            !use_hermite_j || (aux_cache.max_l > 4) || (obs_cache.max_l > 4) ||
            (aux_cache.max_l + 2 * obs_cache.max_l > 10);
        if (need_rys_fallback) {
            auto flush_batch = [&]() {
                waves.flush(
                    ws_impl.scratch_arena, stream,
                    [&](const Df3cContractTask* d_t1, std::size_t n_t1, GpuScratchScope&) {
                        const unsigned int grid = static_cast<unsigned int>(
                            (n_t1 + kDf3cBatchThreads - 1u) / kDf3cBatchThreads);
                        df_3c_from_aux_batch_tier1_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                            d_t1, static_cast<int>(n_t1),
                            aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            d_c_sub, static_cast<int>(sub_nv),
                            nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_J_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    },
                    [&](const Df3cContractTask* d_t2, std::size_t n_t2, int, GpuScratchScope&) {
                        const unsigned int grid =
                            std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                        df_3c_from_aux_batch_tier2_kernel<<<grid, kDf3cBatchThreads, 0, stream>>>(
                            d_t2, static_cast<int>(n_t2),
                            aux_cache.d_shells.data(), aux_cache.d_prim_pairs.data(),
                            obs_cache.d_shells.data(), obs_cache.d_shell_pairs.data(),
                            obs_cache.d_prim_pairs.data(),
                            d_c_sub, static_cast<int>(sub_nv),
                            nbf, naux, ctx.rsh, ctx.prescale, tables_view, d_J_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    });
            };

            for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
                const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
                double obs_fac = 0.0;
                if (use_sb) {
                    obs_fac = ctx.sb->schwarz_norm(kp.i, kp.j) * ctx.sb_scale * ctx.abs_ps;
                    if (max_wn * obs_fac < ctx.eff_cutoff) continue;
                }

                const int li = obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l;
                const int lj = obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
                const int l_obs_sum = li + lj;
                const bool obs_covered = use_hermite_j && (li <= 4 && lj <= 4);
                for (const auto& ac : aux_cands) {
                    if (use_sb && ac.weighted_norm * obs_fac < ctx.eff_cutoff) break;
                    if (obs_covered && ac.l <= 4 && ac.l + l_obs_sum <= 10) continue;
                    const Df3cContractTask t{ac.p, pair_idx};
                    if (ac.l + l_obs_sum <= 4) {
                        waves.push_tier1(t);
                    } else {
                        waves.push_tier2(t);
                    }
                    if (waves.size() >= kMaxDf3cBatchTasksPerWave) {
                        flush_batch();
                    }
                }
            }
            flush_batch();
        }

        if (!io_is_device) {
            sub_scope.copy_d2h(J_or_d_J + v0 * nbf2, d_J_sub, sub_nv * nbf2);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}


}  // namespace detail


void contract_3c_to_aux_batch(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch,
    double* v_aux_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    detail::rys_or_general_contract_3c_to_aux_batch_gpu(
        ev, ndens, D_batch, v_aux_batch_out, /*io_is_device=*/false,
        ws, cutoff, dnorms_envelope, "libaoint::gpu::contract_3c_to_aux_batch");
}

void contract_3c_from_aux_batch(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch,
    double* J_batch_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_3c_from_aux_batch_gpu(
        ev, nvecs, c_aux_batch, J_batch_out, /*io_is_device=*/false,
        ws, cutoff, "libaoint::gpu::contract_3c_from_aux_batch");
}


}  // namespace libaoint::gpu
