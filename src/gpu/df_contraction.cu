// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct contraction drivers for 3-centre Density-Fitting (`BraKet::xs_xx`
// and `BraKet::xx_xs`) Coulomb and range-separated Coulomb integrals:
//   - `gpu::contract_3c_to_aux`   (`d0`: `v_P = sum_{mu,nu} (P | mu nu) D_{mu,nu}`)
//   - `gpu::contract_3c_from_aux` (`d0`: `J_{mu,nu} = sum_P c_P (P | mu nu)`)
//   - `gpu::contract_3c_deriv1`   (`d1`: nuclear energy gradient contribution)
//   - `gpu::contract_3c_deriv2`   (`d2`: nuclear energy Hessian contribution)

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "df_contraction_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDf3cContractThreads = 128;
inline constexpr std::size_t kMaxDf3cContractTasksPerBatch = 1u << 20;  // 1M tasks (8 MB)

std::size_t checked_mul_df3c(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool df3c_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_df3c_shell_block_norms(
    const ShellBlockNorms& dn,
    const BasisContext& obs_basis,
    const char* caller)
{
    const int nsh = obs_basis.nshells();
    const auto n = static_cast<std::size_t>(nsh);
    if (dn.nshells != nsh ||
        dn.nbf != obs_basis.nbf() ||
        dn.pair_max.size() != n * n ||
        dn.pair_l1.size() != n * n ||
        dn.row_max.size() != n ||
        dn.row_l1_max.size() != n) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms dimension mismatch");
    }
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

bool rsh_is_definite_sign_df3c(const GpuRshParams& rsh) noexcept
{
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

std::unique_ptr<SchwarzBounds> build_auto_3c_schwarz_bounds(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    const GpuRshParams& rsh,
    int deriv_order,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& bound_scale_out)
{
    bound_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        bound_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::coulomb, deriv_order,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        bound_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erf_coulomb, deriv_order,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, deriv_order,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        obs_basis, aux_basis, Operator::coulomb, deriv_order,
        default_parameters{}, cart_norm, shg_order);
}

// ---------------------------------------------------------------------------
// 1. `contract_3c_to_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 23.0 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ void df_3c_to_aux_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double w0[36];
    double w1[36];
    contract_3c_to_aux_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_D, nbf, rsh, prescale, tables, w0, w1, d_v_aux);
}

__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_to_aux_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    const double* __restrict__ d_D,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_v_aux)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_w0[784];
    __shared__ double s_w1[784];
    __shared__ double s_u_warp[4][36];
    __shared__ double s_u_cart[36];
    __shared__ double s_u_out[36];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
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
            s_w_cart = transform_2c_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const double* w_cart = s_w_cart;
        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;
        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        double u_loc[36];
        for (int ia = 0; ia < np; ++ia) u_loc[ia] = 0.0;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int tot_roots = s_total_roots;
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

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int bc = tid; bc < ncart_obs; bc += kDf3cContractThreads) {
                        const double w = w_cart[bc];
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
                    __syncthreads();
                }
            }
        }

        for (int ia = 0; ia < np; ++ia) {
            const double v = warp_reduce_sum_f64(u_loc[ia]);
            if (lane_id == 0) s_u_warp[warp_id][ia] = v;
        }
        __syncthreads();

        for (int ia = tid; ia < np; ia += kDf3cContractThreads) {
            s_u_cart[ia] =
                s_u_warp[0][ia] + s_u_warp[1][ia] + s_u_warp[2][ia] + s_u_warp[3][ia];
        }
        __syncthreads();

        if (tid == 0) {
            transform_xl_axis_serial_device(
                lp, static_cast<GpuAxisMode>(sp.axis_mode),
                1, 1, 1.0, *tables.fused_xform, s_u_cart, s_u_out);
        }
        __syncthreads();

        double* dst = d_v_aux + sp.bf_offset;
        for (int a = tid; a < sp.dim_out; a += kDf3cContractThreads) {
            gpu_atomic_add_f64(dst + a, s_u_out[a]);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 2. `contract_3c_from_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 22.4 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ void df_3c_from_aux_tier1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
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
    double* __restrict__ d_J)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double j0[36];
    double j1[36];
    contract_3c_from_aux_serial_device<64>(
        tasks[tid], aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        d_c_aux, nbf, rsh, prescale, tables, j0, j1, d_J);
}

__global__ __launch_bounds__(kDf3cContractThreads) void df_3c_from_aux_tier2_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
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
    double* __restrict__ d_J)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_j0[784];
    __shared__ double s_j1[784];
    __shared__ double s_c0[36];
    __shared__ double s_c1[36];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;
    __shared__ const double* s_j_blk;

    const int tid = static_cast<int>(threadIdx.x);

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
            (void)load_aux_shell_weight_cart_serial_device(
                sp, d_c_aux, 1.0, *tables.fused_xform, s_c0, s_c1);
        }
        for (int bc = tid; bc < ncart_obs; bc += kDf3cContractThreads) {
            s_j0[bc] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int tot_roots = s_total_roots;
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

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int bc = tid; bc < ncart_obs; bc += kDf3cContractThreads) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
                        const int off_x = cl.lx * s_l + ch.lx * s_k;
                        const int off_y = cl.ly * s_l + ch.ly * s_k;
                        const int off_z = cl.lz * s_l + ch.lz * s_k;
                        double sum = 0.0;
                        for (int ia = 0; ia < np; ++ia) {
                            const double ca = s_c1[ia];
                            if (ca == 0.0) continue;
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            const double v =
                                vrr_x[off_x + cp.lx] *
                                vrr_y[off_y + cp.ly] *
                                vrr_z[off_z + cp.lz];
                            sum = std::fma(ca, v, sum);
                        }
                        s_j0[bc] += sum;
                    }
                    __syncthreads();
                }
            }
        }

        if (tid == 0) {
            s_j_blk = transform_2c_axes_serial_device(
                l_hi, l_lo,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_j0, s_j1);
        }
        __syncthreads();

        const double* j_blk = s_j_blk;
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
            const double val = j_blk[idx];
            gpu_atomic_add_f64(d_J + mu * nbf + nu, val);
            if (!same_obs) {
                gpu_atomic_add_f64(d_J + nu * nbf + mu, val);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3. `contract_3c_deriv1` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 17.1 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ void df_3c_contract_d1_tier1_kernel(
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
            s_w_cart = transform_2c_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const double* w_cart = s_w_cart;
        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        double acc6[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int tot_roots = s_total_roots;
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

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = tid; elem < ncart3; elem += kDf3cContractThreads) {
                        const int ia = elem / nh_nl;
                        const int bc = elem % nh_nl;
                        const double w = s_c1[ia] * w_cart[bc];
                        if (w == 0.0) continue;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
                        double d6[6];
                        eval_df3c_d1_6_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d6);
                        for (int s = 0; s < 6; ++s) {
                            acc6[s] = std::fma(w, d6[s], acc6[s]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int s = 0; s < 6; ++s) {
            const double v = warp_reduce_sum_f64(acc6[s]);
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
                atoms_c[c0], atoms_c[c1], atoms_c[drop_c], tot6, d_grad);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4. `contract_3c_deriv2` Tier-1 & Tier-2 CUDA kernels
//    Tier-2 static shared memory = 14.1 KB (< 48 KB Pascal sm_61 limit).
// ---------------------------------------------------------------------------
__global__ void df_3c_contract_d2_tier1_kernel(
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
            s_w_cart = transform_2c_weight_transpose_serial_device(
                s_hi.l, s_lo.l,
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform, s_w0, s_w1);
        }
        __syncthreads();

        const double* w_cart = s_w_cart;
        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int kept_c[2] = {1, 2};
        choose_df3c_dropped_center_device(lp, l_hi, l_lo, drop_c, kept_c);
        const int c0 = kept_c[0];
        const int c1 = kept_c[1];

        const int lp_ext = lp + ((drop_c != 0) ? 2 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int nh_nl = n_hi * n_lo;
        const int ncart3 = np * nh_nl;

        const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        double acc21[21]{};
        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = obs_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, kp.two_alpha_a, kp.two_alpha_b};

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (tid == 0) {
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int tot_roots = s_total_roots;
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

                for (int r = 0; r < tot_roots; ++r) {
                    const double tr = s_t2[r];
                    const double b00 = ex41h * tr;
                    const double b10 = std::fma(-b10t, tr, kp.half_inv);
                    const double bp01 = std::fma(-bp01t, tr, bp.half_inv);

                    if (tid < 3) {
                        double* dst_vrr = (tid == 0) ? vrr_x : ((tid == 1) ? vrr_y : vrr_z);
                        const double seed = (tid == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[tid], tr, kp.minus_first[tid]),
                            std::fma(cx[tid], tr, kp.minus_second[tid]),
                            -cpx[tid] * tr, -cpx[tid] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int elem = tid; elem < ncart3; elem += kDf3cContractThreads) {
                        const int ia = elem / nh_nl;
                        const int bc = elem % nh_nl;
                        const double w = s_c1[ia] * w_cart[bc];
                        if (w == 0.0) continue;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, bc / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, bc % n_lo);
                        double d21[21];
                        eval_df3c_d2_21_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, d21);
                        for (int s = 0; s < 21; ++s) {
                            acc21[s] = std::fma(w, d21[s], acc21[s]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        for (int s = 0; s < 21; ++s) {
            const double v = warp_reduce_sum_f64(acc21[s]);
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
                atoms_c[c0], atoms_c[c1], atoms_c[drop_c], ncoords, tot21, d_hess);
        }
        __syncthreads();
    }
}

std::vector<double> compute_aux_shell_l1_norms(
    const BasisContext& aux_basis,
    const double* c_aux,
    const char* caller)
{
    const int nsh_aux = aux_basis.nshells();
    const auto& sh2bf = aux_basis.shell2bf();
    std::vector<double> norms(static_cast<std::size_t>(nsh_aux), 0.0);
    for (int p = 0; p < nsh_aux; ++p) {
        const auto sp = static_cast<std::size_t>(p);
        const std::size_t bf_p = sh2bf[sp];
        const std::size_t sz_p = aux_basis.shell_size(p);
        double sum = 0.0;
        for (std::size_t a = 0; a < sz_p; ++a) {
            const double v = std::abs(c_aux[bf_p + a]);
            if (!std::isfinite(v)) {
                throw std::invalid_argument(
                    std::string(caller) + ": c_aux contains non-finite values");
            }
            sum += v;
        }
        norms[sp] = sum;
    }
    return norms;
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
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_to_aux";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(kCaller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_df3c(nbf, nbf, kCaller);

    if (naux > 0) {
        if (v_aux_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null v_aux_out buffer");
        }
        if (nbf2 > 0 && detail::df3c_buffers_overlap(D, nbf2, v_aux_out, naux)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D and v_aux_out buffers must not overlap");
        }
        std::fill_n(v_aux_out, naux, 0.0);
    }
    if (nbf2 > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (dnorms != nullptr) {
        detail::validate_df3c_shell_block_norms(*dnorms, obs_basis, kCaller);
    }
    if (naux == 0 || nbf == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy != FallbackPolicy::cpu_fallback) {
            throw unsupported_operation(
                std::string(kCaller) +
                ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
                "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
        }
        if (zero_op) return;
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i = 0; i < nsh_obs; ++i) {
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                for (int p = 0; p < nsh_aux; ++p) {
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    for (std::size_t a = 0; a < sz_p; ++a) {
                        double acc = 0.0;
                        for (std::size_t b = 0; b < sz_i; ++b) {
                            const std::size_t mu = bf_i + b;
                            for (std::size_t c = 0; c < sz_j; ++c) {
                                const std::size_t nu = bf_j + c;
                                const double w = (i == j)
                                    ? D[mu * nbf + nu]
                                    : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                                const double val = is_xs_xx
                                    ? tile[(a * sz_i + b) * sz_j + c]
                                    : tile[(b * sz_j + c) * sz_p + a];
                                acc = std::fma(val, w, acc);
                            }
                        }
                        v_aux_out[bf_p + a] += acc;
                    }
                }
            }
        }
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr == nullptr) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }
    if (!(dn_ptr->global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_df3c(rsh)) {
        auto_sb = detail::build_auto_3c_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const int nsh_aux = aux_cache.nshells;
    const int nsh_obs = obs_cache.nshells;
    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());

    struct AuxCand {
        int p = 0;
        int l = 0;
        double norm = 0.0;
    };
    std::vector<AuxCand> aux_cands;
    aux_cands.reserve(static_cast<std::size_t>(nsh_aux));
    for (int p = 0; p < nsh_aux; ++p) {
        const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
        if (sp.nprim_pairs <= 0) continue;
        const double an = use_sb ? sb->aux_schwarz_norm(p) : 1.0;
        if (use_sb && !(an > 0.0)) continue;
        aux_cands.push_back({p, sp.l, an});
    }
    if (aux_cands.empty() || obs_cache.host_shell_pairs.empty()) return;
    if (use_sb && aux_cands.size() > 1) {
        std::stable_sort(
            aux_cands.begin(), aux_cands.end(),
            [](const AuxCand& a, const AuxCand& b) noexcept { return a.norm > b.norm; });
    }
    const double max_aux_norm = aux_cands.front().norm;

    ws_impl.d_D.upload(D, nbf2, stream);
    ws_impl.d_aux_vec.zero(naux, stream);
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    auto flush_batch = [&]() {
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
        upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
        ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

        if (n_t1 > 0) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
            detail::df_3c_to_aux_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data(),
                static_cast<int>(n_t1),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                nbf, rsh, prescale, tables_view,
                ws_impl.d_aux_vec.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const unsigned int grid = std::min(
                static_cast<unsigned int>(n_t2), max_tier2_blocks);
            detail::df_3c_to_aux_tier2_kernel<<<grid, detail::kDf3cContractThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_D.data(),
                nbf, rsh, prescale, tables_view,
                ws_impl.d_aux_vec.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        tier1_tasks.clear();
        tier2_tasks.clear();
    };

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        const double w_l1 =
            ((kp.i == kp.j) ? 1.0 : 2.0) *
            dn_ptr->pair_l1[static_cast<std::size_t>(kp.i * nsh_obs + kp.j)];
        if (!(w_l1 > 0.0)) continue;

        double obs_fac = 0.0;
        if (use_sb) {
            obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps * w_l1;
            if (max_aux_norm * obs_fac < eff_cutoff) continue;
        }

        const int l_obs_sum =
            obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
            obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

        for (const auto& ac : aux_cands) {
            if (use_sb && ac.norm * obs_fac < eff_cutoff) break;
            const detail::Df3cContractTask t{ac.p, pair_idx};
            if (ac.l + l_obs_sum <= 4) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
            }
            if (tier1_tasks.size() + tier2_tasks.size() >=
                detail::kMaxDf3cContractTasksPerBatch) {
                flush_batch();
            }
        }
    }
    flush_batch();

    ws_impl.d_aux_vec.download(v_aux_out, naux, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void contract_3c_from_aux(
    const Evaluator& ev,
    const double* c_aux,
    double* J_out,
    Workspace& ws,
    double cutoff)
{
    constexpr const char* kCaller = "libaoint::gpu::contract_3c_from_aux";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    (void)ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            std::string(kCaller) + ": requires Evaluator deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_df3c(nbf, nbf, kCaller);

    if (nbf2 > 0) {
        if (J_out == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null J_out buffer");
        }
        if (naux > 0 && detail::df3c_buffers_overlap(c_aux, naux, J_out, nbf2)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and J_out buffers must not overlap");
        }
        std::fill_n(J_out, nbf2, 0.0);
    }
    if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }
    if (naux == 0 || nbf == 0) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_shell_l1_norms(aux_basis, c_aux, kCaller);

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy != FallbackPolicy::cpu_fallback) {
            throw unsupported_operation(
                std::string(kCaller) +
                ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
                "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
        }
        if (zero_op) return;
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i = 0; i < nsh_obs; ++i) {
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                for (int p = 0; p < nsh_aux; ++p) {
                    if (!(c_l1[static_cast<std::size_t>(p)] > 0.0)) continue;
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;
                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    for (std::size_t b = 0; b < sz_i; ++b) {
                        const std::size_t mu = bf_i + b;
                        for (std::size_t c = 0; c < sz_j; ++c) {
                            const std::size_t nu = bf_j + c;
                            double acc = 0.0;
                            for (std::size_t a = 0; a < sz_p; ++a) {
                                const double val = is_xs_xx
                                    ? tile[(a * sz_i + b) * sz_j + c]
                                    : tile[(b * sz_j + c) * sz_p + a];
                                acc = std::fma(c_aux[bf_p + a], val, acc);
                            }
                            J_out[mu * nbf + nu] += acc;
                            if (i != j) J_out[nu * nbf + mu] += acc;
                        }
                    }
                }
            }
        }
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_df3c(rsh)) {
        auto_sb = detail::build_auto_3c_schwarz_bounds(
            obs_basis, aux_basis, rsh, /*deriv_order=*/0,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const int nsh_aux = aux_cache.nshells;
    const bool use_sb = (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux());

    struct WeightedAuxCand {
        int p = 0;
        int l = 0;
        double weighted_norm = 0.0;
    };
    std::vector<WeightedAuxCand> aux_cands;
    aux_cands.reserve(static_cast<std::size_t>(nsh_aux));
    for (int p = 0; p < nsh_aux; ++p) {
        const auto sp_u = static_cast<std::size_t>(p);
        const auto& sp = aux_cache.host_shells[sp_u];
        if (sp.nprim_pairs <= 0 || !(c_l1[sp_u] > 0.0)) continue;
        const double wn = use_sb ? (sb->aux_schwarz_norm(p) * c_l1[sp_u]) : c_l1[sp_u];
        if (use_sb && !(wn > 0.0)) continue;
        aux_cands.push_back({p, sp.l, wn});
    }
    if (aux_cands.empty() || obs_cache.host_shell_pairs.empty()) return;
    if (use_sb && aux_cands.size() > 1) {
        std::stable_sort(
            aux_cands.begin(), aux_cands.end(),
            [](const WeightedAuxCand& a, const WeightedAuxCand& b) noexcept {
                return a.weighted_norm > b.weighted_norm;
            });
    }
    const double max_wn = aux_cands.front().weighted_norm;

    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_J.zero(nbf2, stream);
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    auto flush_batch = [&]() {
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
        upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
        ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

        if (n_t1 > 0) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
            detail::df_3c_from_aux_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data(),
                static_cast<int>(n_t1),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_aux_vec.data(),
                nbf, rsh, prescale, tables_view,
                ws_impl.d_J.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        if (n_t2 > 0) {
            const unsigned int grid = std::min(
                static_cast<unsigned int>(n_t2), max_tier2_blocks);
            detail::df_3c_from_aux_tier2_kernel<<<grid, detail::kDf3cContractThreads, 0, stream>>>(
                ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                static_cast<int>(n_t2),
                aux_cache.d_shells.data(),
                aux_cache.d_prim_pairs.data(),
                obs_cache.d_shells.data(),
                obs_cache.d_shell_pairs.data(),
                obs_cache.d_prim_pairs.data(),
                ws_impl.d_aux_vec.data(),
                nbf, rsh, prescale, tables_view,
                ws_impl.d_J.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        tier1_tasks.clear();
        tier2_tasks.clear();
    };

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        double obs_fac = 0.0;
        if (use_sb) {
            obs_fac = sb->schwarz_norm(kp.i, kp.j) * sb_scale * abs_ps;
            if (max_wn * obs_fac < eff_cutoff) continue;
        }

        const int l_obs_sum =
            obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
            obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;

        for (const auto& ac : aux_cands) {
            if (use_sb && ac.weighted_norm * obs_fac < eff_cutoff) break;
            const detail::Df3cContractTask t{ac.p, pair_idx};
            if (ac.l + l_obs_sum <= 4) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
            }
            if (tier1_tasks.size() + tier2_tasks.size() >=
                detail::kMaxDf3cContractTasksPerBatch) {
                flush_batch();
            }
        }
    }
    flush_batch();

    ws_impl.d_J.download(J_out, nbf2, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = static_cast<std::size_t>(3 * natoms);
    const std::size_t out_len =
        (required_deriv == 1)
            ? ncoords
            : detail::checked_mul_df3c(ncoords, ncoords, caller);
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_df3c(nbf, nbf, caller);

    if (out_len > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        if ((naux > 0 && detail::df3c_buffers_overlap(c_aux, naux, out_buf, out_len)) ||
            (nbf2 > 0 && detail::df3c_buffers_overlap(D, nbf2, out_buf, out_len))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
        std::fill_n(out_buf, out_len, 0.0);
    }
    if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null c_aux buffer");
    }
    if (nbf2 > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (dnorms != nullptr) {
        detail::validate_df3c_shell_block_norms(*dnorms, obs_basis, caller);
    }
    if (out_len == 0 || naux == 0 || nbf == 0) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_shell_l1_norms(aux_basis, c_aux, caller);

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy != FallbackPolicy::cpu_fallback) {
            throw unsupported_operation(
                std::string(caller) +
                ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
                "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
        }
        if (zero_op) return;
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        const std::size_t nsets = ev.nshellsets();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i = 0; i < nsh_obs; ++i) {
            const int ai = obs_basis.shell_atom(i);
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const int aj = obs_basis.shell_atom(j);
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                for (int p = 0; p < nsh_aux; ++p) {
                    if (!(c_l1[static_cast<std::size_t>(p)] > 0.0)) continue;
                    const int ap = aux_basis.shell_atom(p);
                    if (ap == ai && ai == aj) continue;
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;

                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    const std::size_t blk_sz = sz_p * sz_i * sz_j;
                    double dot[45]{};
                    for (std::size_t a = 0; a < sz_p; ++a) {
                        const double ca = c_aux[bf_p + a];
                        if (ca == 0.0) continue;
                        for (std::size_t b = 0; b < sz_i; ++b) {
                            const std::size_t mu = bf_i + b;
                            for (std::size_t c = 0; c < sz_j; ++c) {
                                const std::size_t nu = bf_j + c;
                                const double w_obs = (i == j)
                                    ? D[mu * nbf + nu]
                                    : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                                const double w = ca * w_obs;
                                if (w == 0.0) continue;
                                const std::size_t elem = is_xs_xx
                                    ? ((a * sz_i + b) * sz_j + c)
                                    : ((b * sz_j + c) * sz_p + a);
                                for (std::size_t s = 0; s < nsets; ++s) {
                                    dot[s] = std::fma(w, tile[s * blk_sz + elem], dot[s]);
                                }
                            }
                        }
                    }

                    const int slot_atoms[3] = {
                        is_xs_xx ? ap : ai,
                        is_xs_xx ? ai : aj,
                        is_xs_xx ? aj : ap,
                    };
                    if (required_deriv == 1) {
                        for (int slot = 0; slot < 3; ++slot) {
                            const int at = slot_atoms[slot];
                            if (at < 0) continue;
                            for (int ax = 0; ax < 3; ++ax) {
                                out_buf[3 * at + ax] += dot[3 * slot + ax];
                            }
                        }
                    } else {
                        int s = 0;
                        for (int c1 = 0; c1 < 9; ++c1) {
                            const int a1 = slot_atoms[c1 / 3];
                            const int ax1 = c1 % 3;
                            for (int c2 = c1; c2 < 9; ++c2, ++s) {
                                const int a2 = slot_atoms[c2 / 3];
                                const int ax2 = c2 % 3;
                                if (a1 < 0 || a2 < 0) continue;
                                const std::size_t i1 = static_cast<std::size_t>(3 * a1 + ax1);
                                const std::size_t i2 = static_cast<std::size_t>(3 * a2 + ax2);
                                out_buf[i1 * ncoords + i2] += dot[s];
                                if (c1 != c2) out_buf[i2 * ncoords + i1] += dot[s];
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr == nullptr) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }
    if (!(dn_ptr->global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_df3c(rsh)) {
        auto_sb = detail::build_auto_3c_schwarz_bounds(
            obs_basis, aux_basis, rsh, required_deriv,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    auto& obs_cache = ws_impl.basis_cache;
    obs_cache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const int nsh_aux = aux_cache.nshells;
    const int nsh_obs = obs_cache.nshells;
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         ((required_deriv == 1) ? (sb->has_deriv1() && sb->has_aux_deriv1())
                                : (sb->has_deriv2() && sb->has_aux_deriv2())));

    std::vector<int> active_aux;
    active_aux.reserve(static_cast<std::size_t>(nsh_aux));
    for (int p = 0; p < nsh_aux; ++p) {
        const auto sp_u = static_cast<std::size_t>(p);
        if (aux_cache.host_shells[sp_u].nprim_pairs <= 0 || !(c_l1[sp_u] > 0.0)) continue;
        active_aux.push_back(p);
    }
    if (active_aux.empty() || obs_cache.host_shell_pairs.empty()) return;

    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_D.upload(D, nbf2, stream);
    if (required_deriv == 1) {
        ws_impl.d_grad.zero(out_len, stream);
    } else {
        ws_impl.d_hess.zero(out_len, stream);
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const int tier1_lsum_cap = (required_deriv == 1) ? 3 : 2;

    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    auto flush_batch = [&]() {
        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 == 0) return;

        upload_buf.clear();
        upload_buf.reserve(n_t1 + n_t2);
        upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
        upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
        ws_impl.d_df_3c_contract_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

        if (required_deriv == 1) {
            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_3c_contract_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    ws_impl.d_D.data(),
                    nbf, rsh, prescale, tables_view,
                    ws_impl.d_grad.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_contract_d1_tier2_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    ws_impl.d_D.data(),
                    nbf, rsh, prescale, tables_view,
                    ws_impl.d_grad.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        } else {
            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_3c_contract_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    ws_impl.d_D.data(),
                    nbf, ncoords, rsh, prescale, tables_view,
                    ws_impl.d_hess.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_contract_d2_tier2_kernel<<<
                    grid, detail::kDf3cContractThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    ws_impl.d_D.data(),
                    nbf, ncoords, rsh, prescale, tables_view,
                    ws_impl.d_hess.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }
        tier1_tasks.clear();
        tier2_tasks.clear();
    };

    const auto& obs_shells = obs_basis.shells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());
    for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
        const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
        const double w_l1 =
            ((kp.i == kp.j) ? 1.0 : 2.0) *
            dn_ptr->pair_l1[static_cast<std::size_t>(kp.i * nsh_obs + kp.j)];
        if (!(w_l1 > 0.0)) continue;

        const int ai = obs_basis.shell_atom(kp.i);
        const int aj = obs_basis.shell_atom(kp.j);
        const int l_obs_sum =
            obs_shells[static_cast<std::size_t>(kp.i)].contr[0].l +
            obs_shells[static_cast<std::size_t>(kp.j)].contr[0].l;
        const double pair_fac = sb_scale * abs_ps * w_l1;

        for (const int p : active_aux) {
            const auto& sp = aux_cache.host_shells[static_cast<std::size_t>(p)];
            if (sp.atom == ai && ai == aj) continue;
            if (use_sb) {
                const double bnd =
                    (required_deriv == 1)
                        ? sb->max_triplet_bound_d1(p, kp.i, kp.j)
                        : sb->max_triplet_bound_d2(p, kp.i, kp.j);
                if (bnd * pair_fac * c_l1[static_cast<std::size_t>(p)] < eff_cutoff) {
                    continue;
                }
            }
            const detail::Df3cContractTask t{p, pair_idx};
            if (sp.l + l_obs_sum <= tier1_lsum_cap) {
                tier1_tasks.push_back(t);
            } else {
                tier2_tasks.push_back(t);
            }
            if (tier1_tasks.size() + tier2_tasks.size() >=
                detail::kMaxDf3cContractTasksPerBatch) {
                flush_batch();
            }
        }
    }
    flush_batch();

    if (required_deriv == 1) {
        ws_impl.d_grad.download(out_buf, out_len, stream);
    } else {
        ws_impl.d_hess.download(out_buf, out_len, stream);
    }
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
