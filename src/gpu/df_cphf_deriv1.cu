// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for RI-CPHF / RI-CPKS and analytical RI-Hessian 2-centre
// and 3-centre Density-Fitting 1st nuclear derivative skeleton contractions:
//   - `gpu::contract_2c_deriv1_to_aux*`   (`BraKet::xs_xs`, `d1`, `l_aux <= 6`)
//   - `gpu::contract_3c_deriv1_to_aux*`   (`BraKet::xs_xx` / `xx_xs`, `d1`,
//                                          `l_aux <= 6, l_obs <= 5`)
//   - `gpu::contract_3c_deriv1_from_aux*` (`BraKet::xs_xx` / `xx_xs`, `d1`,
//                                          `l_aux <= 6, l_obs <= 5`).

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "df_cphf_deriv1_kernels.cuh"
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
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDfCphfThreads = 128;
inline constexpr std::size_t kMaxDfCphfTasksPerBatch = 1u << 20;  // 1M tasks

std::size_t checked_mul_dfcphf(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool dfcphf_buffers_overlap(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_dfcphf_shell_block_norms(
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

std::vector<double> compute_aux_l1_norms_dfcphf(
    const BasisContext& aux_basis,
    const double* c_aux,
    const char* caller)
{
    const int nsh = aux_basis.nshells();
    const auto& sh2bf = aux_basis.shell2bf();
    std::vector<double> norms(static_cast<std::size_t>(nsh), 0.0);
    for (int p = 0; p < nsh; ++p) {
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(p)];
        const std::size_t sz = aux_basis.shell_size(p);
        double s = 0.0;
        for (std::size_t a = 0; a < sz; ++a) {
            const double v = c_aux[bf0 + a];
            if (!std::isfinite(v)) {
                throw std::invalid_argument(
                    std::string(caller) + ": c_aux contains non-finite values");
            }
            s += std::abs(v);
        }
        norms[static_cast<std::size_t>(p)] = s;
    }
    return norms;
}

bool rsh_is_definite_sign_dfcphf(const GpuRshParams& rsh) noexcept
{
    if (rsh.is_zero()) return true;
    const double s0 = rsh.full_scale;
    const double s_inf = rsh.full_scale + (rsh.has_lr ? rsh.erf_scale : 0.0);
    return (s0 >= 0.0 && s_inf >= 0.0) || (s0 <= 0.0 && s_inf <= 0.0);
}

std::unique_ptr<SchwarzBounds> build_auto_dfcphf_schwarz_bounds(
    const BasisContext& obs_basis,
    const BasisContext& aux_basis,
    const GpuRshParams& rsh,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order,
    double& bound_scale_out)
{
    bound_scale_out = 1.0;
    if (!rsh.has_lr && rsh.has_full) {
        bound_scale_out = std::abs(rsh.full_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::coulomb, /*deriv_order=*/1,
            default_parameters{}, cart_norm, shg_order);
    }
    if (rsh.has_lr && !rsh.has_full) {
        bound_scale_out = std::abs(rsh.erf_scale);
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erf_coulomb, /*deriv_order=*/1,
            std::sqrt(rsh.omega2), cart_norm, shg_order);
    }
    if (rsh.has_lr && rsh.has_full) {
        const double w = std::sqrt(rsh.omega2);
        const std::array<double, 3> triple{{w, rsh.full_scale + rsh.erf_scale, rsh.full_scale}};
        return std::make_unique<SchwarzBounds>(
            obs_basis, aux_basis, Operator::erfx_coulomb, /*deriv_order=*/1,
            triple, cart_norm, shg_order);
    }
    return std::make_unique<SchwarzBounds>(
        obs_basis, aux_basis, Operator::coulomb, /*deriv_order=*/1,
        default_parameters{}, cart_norm, shg_order);
}

// ---------------------------------------------------------------------------
// 1. `contract_2c_deriv1_to_aux` Tier-1 & Tier-2 CUDA kernels
//    Tier-1 (`l_P + l_Q <= 3`): 0 B static shared memory.
//    Tier-2 (`l_P, l_Q <= 6`): 8,068 B (7.88 KB < 48 KB) static shared memory,
//    6 scalar FP64 registers per thread, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ void df_2c_deriv1_to_aux_tier1_kernel(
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

        const int X = (lp <= lq) ? 0 : 1;
        const int lp_ext = lp + (X == 0 ? 1 : 0);
        const int lq_ext = lq + (X == 1 ? 1 : 0);
        const int s_k = lp_ext + 1;
        const int step_x = (X == 0) ? 1 : s_k;
        const double sign_p = (X == 0) ? 1.0 : -1.0;
        const int nroots = (lp + lq + 1) / 2 + 1;

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        // 6 scalar registers per lane (`lane_id < np` owns `ia = lane_id` for `up`;
        // `lane_id < nq` owns `ib_c = lane_id` for `uq`).
        double up0 = 0.0, up1 = 0.0, up2 = 0.0;
        double uq0 = 0.0, uq1 = 0.0, uq2 = 0.0;

        const GpuRysPreparedPair* b_pp = aux_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = aux_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double two_aX = (X == 0) ? bp.two_alpha_a : kp.two_alpha_a;

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lq_ext, 0, seed,
                            cx[ax] * tr, cx[ax] * tr, -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    if (lane_id < np) {
                        const GpuCcaComp cp = gpu_cca_component(lp, lane_id);
                        for (int ib_c = warp_id; ib_c < nq; ib_c += 4) {
                            const double cq_b = s_cq_cart[ib_c];
                            if (cq_b == 0.0) continue;
                            const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                            double d1[3];
                            eval_2c_d1_elem_from_vrr_device(
                                cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
                            up0 = std::fma(sign_p * d1[0], cq_b, up0);
                            up1 = std::fma(sign_p * d1[1], cq_b, up1);
                            up2 = std::fma(sign_p * d1[2], cq_b, up2);
                        }
                    }
                    if (lane_id < nq) {
                        const GpuCcaComp cq = gpu_cca_component(lq, lane_id);
                        for (int ia = warp_id; ia < np; ia += 4) {
                            const double cp_a = s_cp_cart[ia];
                            if (cp_a == 0.0) continue;
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            double d1[3];
                            eval_2c_d1_elem_from_vrr_device(
                                cp, cq, s_k, X, step_x, two_aX, vrr_x, vrr_y, vrr_z, d1);
                            uq0 = std::fma(sign_p * d1[0], cp_a, uq0);
                            uq1 = std::fma(sign_p * d1[1], cp_a, uq1);
                            uq2 = std::fma(sign_p * d1[2], cp_a, uq2);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (lane_id < np) {
            s_up_warp[warp_id][0 * np + lane_id] = up0;
            s_up_warp[warp_id][1 * np + lane_id] = up1;
            s_up_warp[warp_id][2 * np + lane_id] = up2;
        }
        if (lane_id < nq) {
            s_uq_warp[warp_id][0 * nq + lane_id] = uq0;
            s_uq_warp[warp_id][1 * nq + lane_id] = uq1;
            s_uq_warp[warp_id][2 * nq + lane_id] = uq2;
        }
        __syncthreads();

        // Reuse `s_vrr[0..83]` and `s_vrr[84..167]` for reduced & transformed 1D vectors.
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
//    Tier-1 (`L_total <= 3`): 0 B static shared memory.
//    Tier-2 (`l_aux <= 6, l_obs <= 5`): 24,832 B (24.25 KB < 48 KB) static
//    shared memory, 6 scalar FP64 registers per thread, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ void df_3c_deriv1_to_aux_tier1_kernel(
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

        const int np = gpu_ncart(lp);  // <= 28 < 32
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart_obs = n_hi * n_lo;

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

        // 6 scalar registers owned by `ia = lane_id` (`lane_id < np <= 28`)
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0;
        double acc3 = 0.0, acc4 = 0.0, acc5 = 0.0;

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
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    if (lane_id < np) {
                        const GpuCcaComp cp = gpu_cca_component(lp, lane_id);
                        for (int obs_idx = warp_id; obs_idx < ncart_obs; obs_idx += 4) {
                            const double w = w_cart[obs_idx];
                            if (w == 0.0) continue;
                            const GpuCcaComp ch = gpu_cca_component(l_hi, obs_idx / n_lo);
                            const GpuCcaComp cl = gpu_cca_component(l_lo, obs_idx % n_lo);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
                                vrr_x, vrr_y, vrr_z, d6);
                            acc0 = std::fma(w, d6[0], acc0);
                            acc1 = std::fma(w, d6[1], acc1);
                            acc2 = std::fma(w, d6[2], acc2);
                            acc3 = std::fma(w, d6[3], acc3);
                            acc4 = std::fma(w, d6[4], acc4);
                            acc5 = std::fma(w, d6[5], acc5);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (lane_id < np) {
            s_u6_warp[warp_id][0 * np + lane_id] = acc0;
            s_u6_warp[warp_id][1 * np + lane_id] = acc1;
            s_u6_warp[warp_id][2 * np + lane_id] = acc2;
            s_u6_warp[warp_id][3 * np + lane_id] = acc3;
            s_u6_warp[warp_id][4 * np + lane_id] = acc4;
            s_u6_warp[warp_id][5 * np + lane_id] = acc5;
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
            const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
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
//    Tier-1 (`L_total <= 3`): 0 B static shared memory.
//    Tier-2 (`l_aux <= 6, l_obs <= 5`): 31,328 B (30.59 KB < 48 KB) static
//    shared memory, 0 B global scratch, 0 B local-memory spill.
// ---------------------------------------------------------------------------
__global__ void df_3c_deriv1_from_aux_tier1_kernel(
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
        const int ncart_obs = n_hi * n_lo;

        for (int idx = tid; idx < 6 * ncart_obs; idx += kDfCphfThreads) {
            s_j6_cart[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};

        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 392;
        double* vrr_z = s_vrr + 784;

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
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (tid == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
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
                    if (tid < 3) {
                        const int ax = tid;
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int obs_elem = tid; obs_elem < ncart_obs; obs_elem += kDfCphfThreads) {
                        const GpuCcaComp ch = gpu_cca_component(l_hi, obs_elem / n_lo);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, obs_elem % n_lo);
                        double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                        double a3 = 0.0, a4 = 0.0, a5 = 0.0;

                        for (int ia = 0; ia < np; ++ia) {
                            const double ca = s_c_buf1[ia];
                            if (ca == 0.0) continue;
                            const GpuCcaComp cp = gpu_cca_component(lp, ia);
                            double d6[6];
                            eval_df3c_d1_6_from_vrr_device(
                                cp, ch, cl, s_k, s_l,
                                c0, step_c[c0], two_a[c0],
                                c1, step_c[c1], two_a[c1],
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
                    __syncthreads();
                }
            }
        }

        // Reuse `s_vrr[0..440]` and `s_vrr[441..881]` for 2-axis OBS Cart->AO transform!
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
            const int sig0 = (atoms_c[c0] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
            const int sig1 = (atoms_c[c1] == A ? 1 : 0) - (atoms_c[drop_c] == A ? 1 : 0);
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
        detail::checked_mul_dfcphf(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t out_elems =
        detail::checked_mul_dfcphf(ncoords_sub, naux, kCaller);

    if (out_elems > 0) {
        if (w_aux_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null w_aux_deriv_out buffer");
        }
        if (c_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
        }
        if (detail::dfcphf_buffers_overlap(c_aux, naux, w_aux_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and w_aux_deriv_out buffers must not overlap");
        }
        std::fill_n(w_aux_deriv_out, out_elems, 0.0);
    } else if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!native_supported && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(kCaller) +
            ": only Coulomb-family 2-centre integrals are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (out_elems == 0 || zero_op) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_l1_norms_dfcphf(aux_basis, c_aux, kCaller);

    if (!native_supported) {
        const int nsh = aux_basis.nshells();
        const auto& sh2bf = aux_basis.shell2bf();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int p = 0; p < nsh; ++p) {
            const int ap = aux_basis.shell_atom(p);
            const std::size_t sz_p = aux_basis.shell_size(p);
            const std::size_t bf_p = sh2bf[static_cast<std::size_t>(p)];
            for (int q = 0; q < p; ++q) {
                const int aq = aux_basis.shell_atom(q);
                if (ap == aq) continue;
                if (!(c_l1[static_cast<std::size_t>(p)] > 0.0 ||
                      c_l1[static_cast<std::size_t>(q)] > 0.0)) {
                    continue;
                }
                if (!ev.compute2c(p, q, tile.data(), ws_impl.cpu_fallback_ws, cutoff)) {
                    continue;
                }
                const std::size_t sz_q = aux_basis.shell_size(q);
                const std::size_t bf_q = sh2bf[static_cast<std::size_t>(q)];
                const std::size_t blk_sz = sz_p * sz_q;
                const int atoms_pq[2] = {ap, aq};
                for (int slot = 0; slot < 2; ++slot) {
                    const int at = atoms_pq[slot];
                    if (at < 0) continue;
                    for (int ax = 0; ax < 3; ++ax) {
                        const auto x = static_cast<std::size_t>(3 * at + ax);
                        if (x < coord_begin || x >= coord_end) continue;
                        double* dst = w_aux_deriv_out + (x - coord_begin) * naux;
                        const double* blk =
                            tile.data() + static_cast<std::size_t>(3 * slot + ax) * blk_sz;
                        for (std::size_t a = 0; a < sz_p; ++a) {
                            const double cpa = c_aux[bf_p + a];
                            for (std::size_t b = 0; b < sz_q; ++b) {
                                const double v = blk[a * sz_q + b];
                                dst[bf_p + a] += v * c_aux[bf_q + b];
                                dst[bf_q + b] += v * cpa;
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
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_dfcphf(rsh)) {
        auto_sb = detail::build_auto_dfcphf_schwarz_bounds(
            BasisContext(), aux_basis, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() && sb->has_aux_deriv1());

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& aux_cache = ws_impl.aux_cache_a;
    aux_cache.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const int nsh = aux_cache.nshells;

    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, kMaxDeviceOutDoubles / naux);

    std::vector<detail::Df2cTask> tier1_tasks;
    std::vector<detail::Df2cTask> tier2_tasks;
    std::vector<detail::Df2cTask> upload_buf;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * naux;
        ws_impl.d_df_out.zero(win_elems, stream);

        tier1_tasks.clear();
        tier2_tasks.clear();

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

                if (use_sb) {
                    if (sb->max_aux_pair_bound_d1(p, q) * sb_scale * abs_ps * max_c < eff_cutoff) {
                        continue;
                    }
                }

                detail::Df2cTask t{};
                t.p = p;
                t.q = q;
                if (sp.l + sq.l <= 3) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                }
            }
        }

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            upload_buf.clear();
            upload_buf.reserve(n_t1 + n_t2);
            upload_buf.insert(upload_buf.end(), tier1_tasks.begin(), tier1_tasks.end());
            upload_buf.insert(upload_buf.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_2c_tasks.upload(upload_buf.data(), upload_buf.size(), stream);

            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128u;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_2c_deriv1_to_aux_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_2c_tasks.data(),
                    static_cast<int>(n_t1),
                    sub_c0, sub_c1,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    naux, rsh, prescale, tables_view,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_blocks);
                detail::df_2c_deriv1_to_aux_tier2_kernel<<<
                    grid, detail::kDfCphfThreads, 0, stream>>>(
                    ws_impl.d_df_2c_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    sub_c0, sub_c1,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    ws_impl.d_aux_vec.data(),
                    naux, rsh, prescale, tables_view,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        ws_impl.d_df_out.download(
            w_aux_deriv_out + (sub_c0 - coord_begin) * naux, win_elems, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
        detail::checked_mul_dfcphf(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_dfcphf(nbf, nbf, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_dfcphf(ncoords_sub, naux, kCaller);

    if (dnorms != nullptr) {
        detail::validate_dfcphf_shell_block_norms(*dnorms, obs_basis, kCaller);
    }
    if (out_elems > 0) {
        if (v_aux_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null v_aux_deriv_out buffer");
        }
        if (nbf2 > 0 && D == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
        }
        if (nbf2 > 0 && detail::dfcphf_buffers_overlap(D, nbf2, v_aux_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D and v_aux_deriv_out buffers must not overlap");
        }
        std::fill_n(v_aux_deriv_out, out_elems, 0.0);
    } else if (nbf2 > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!native_supported && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(kCaller) +
            ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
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

    if (!native_supported) {
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i = 0; i < nsh_obs; ++i) {
            const int ai = obs_basis.shell_atom(i);
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j <= i; ++j) {
                const double w_l1 =
                    ((i == j) ? 1.0 : 2.0) *
                    dn.pair_l1[static_cast<std::size_t>(i * nsh_obs + j)];
                if (!(w_l1 > 0.0)) continue;
                const int aj = obs_basis.shell_atom(j);
                const std::size_t sz_j = obs_basis.shell_size(j);
                const std::size_t bf_j = obs_sh2bf[static_cast<std::size_t>(j)];
                for (int p = 0; p < nsh_aux; ++p) {
                    const int ap = aux_basis.shell_atom(p);
                    if (ap == ai && ai == aj) continue;
                    const bool ok = is_xs_xx
                        ? ev.compute3c(p, i, j, tile.data(), ws_impl.cpu_fallback_ws, cutoff)
                        : ev.compute3c(i, j, p, tile.data(), ws_impl.cpu_fallback_ws, cutoff);
                    if (!ok) continue;

                    const std::size_t sz_p = aux_basis.shell_size(p);
                    const std::size_t bf_p = aux_sh2bf[static_cast<std::size_t>(p)];
                    const std::size_t blk_sz = sz_p * sz_i * sz_j;
                    const int slot_atoms[3] = {
                        is_xs_xx ? ap : ai,
                        is_xs_xx ? ai : aj,
                        is_xs_xx ? aj : ap,
                    };

                    for (int slot = 0; slot < 3; ++slot) {
                        const int at = slot_atoms[slot];
                        if (at < 0) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto x = static_cast<std::size_t>(3 * at + ax);
                            if (x < coord_begin || x >= coord_end) continue;
                            double* dst = v_aux_deriv_out + (x - coord_begin) * naux + bf_p;
                            const double* blk =
                                tile.data() + static_cast<std::size_t>(3 * slot + ax) * blk_sz;
                            for (std::size_t a = 0; a < sz_p; ++a) {
                                double acc = 0.0;
                                for (std::size_t b = 0; b < sz_i; ++b) {
                                    const std::size_t mu = bf_i + b;
                                    for (std::size_t c = 0; c < sz_j; ++c) {
                                        const std::size_t nu = bf_j + c;
                                        const double w_obs = (i == j)
                                            ? D[mu * nbf + nu]
                                            : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                                        const std::size_t elem = is_xs_xx
                                            ? ((a * sz_i + b) * sz_j + c)
                                            : ((b * sz_j + c) * sz_p + a);
                                        acc = std::fma(w_obs, blk[elem], acc);
                                    }
                                }
                                dst[a] += acc;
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
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_dfcphf(rsh)) {
        auto_sb = detail::build_auto_dfcphf_schwarz_bounds(
            obs_basis, aux_basis, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         sb->has_deriv1() && sb->has_aux_deriv1());
    const double half_eff_cutoff = 0.5 * eff_cutoff;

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

    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    ws_impl.d_D.upload(D, nbf2, stream);
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    const int nsh_aux = aux_cache.nshells;
    const int nsh_obs = obs_basis.nshells();
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, kMaxDeviceOutDoubles / naux);

    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * naux;
        ws_impl.d_df_out.zero(win_elems, stream);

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
                constexpr unsigned int kThreads = 128u;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_3c_deriv1_to_aux_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    sub_c0, sub_c1,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_D.data(),
                    nbf, naux, rsh, prescale, tables_view,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_deriv1_to_aux_tier2_kernel<<<
                    grid, detail::kDfCphfThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    sub_c0, sub_c1,
                    aux_cache.d_shells.data(),
                    aux_cache.d_prim_pairs.data(),
                    obs_cache.d_shells.data(),
                    obs_cache.d_shell_pairs.data(),
                    obs_cache.d_prim_pairs.data(),
                    ws_impl.d_D.data(),
                    nbf, naux, rsh, prescale, tables_view,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            tier1_tasks.clear();
            tier2_tasks.clear();
        };

        const auto& obs_host_shells = obs_basis.shells();
        for (int pair_idx = 0; pair_idx < num_obs_pairs; ++pair_idx) {
            const auto& kp = obs_cache.host_shell_pairs[static_cast<std::size_t>(pair_idx)];
            const double obs_w_l1 =
                ((kp.i == kp.j) ? 1.0 : 2.0) *
                dn.pair_l1[static_cast<std::size_t>(kp.i * nsh_obs + kp.j)];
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
                if (use_sb) {
                    if (sb->max_triplet_bound_d1(p, kp.i, kp.j) * sb_scale * abs_ps * obs_w_l1 <
                        half_eff_cutoff) {
                        continue;
                    }
                }

                const detail::Df3cContractTask t{p, pair_idx};
                if (sp.l + l_obs_sum <= 3) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                }
                if (tier1_tasks.size() + tier2_tasks.size() >=
                    detail::kMaxDfCphfTasksPerBatch) {
                    flush_batch();
                }
            }
        }
        flush_batch();

        ws_impl.d_df_out.download(
            v_aux_deriv_out + (sub_c0 - coord_begin) * naux, win_elems, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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
        detail::checked_mul_dfcphf(3u, static_cast<std::size_t>(natoms), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t nbf2 = detail::checked_mul_dfcphf(nbf, nbf, kCaller);
    const std::size_t out_elems =
        detail::checked_mul_dfcphf(ncoords_sub, nbf2, kCaller);

    if (out_elems > 0) {
        if (J_3c_deriv_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null J_3c_deriv_out buffer");
        }
        if (naux > 0 && c_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
        }
        if (naux > 0 && detail::dfcphf_buffers_overlap(c_aux, naux, J_3c_deriv_out, out_elems)) {
            throw std::invalid_argument(
                std::string(kCaller) + ": c_aux and J_3c_deriv_out buffers must not overlap");
        }
        std::fill_n(J_3c_deriv_out, out_elems, 0.0);
    } else if (naux > 0 && c_aux == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }

    if (aux_basis.max_l() > LIBAOINT_MAX_AM_FITTING_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_FITTING_DERIV1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }
    if (obs_basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1),
            static_cast<std::size_t>(obs_basis.max_l()));
    }

    double rsh_full = 0.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!native_supported && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(kCaller) +
            ": only Coulomb-family 3-centre integrals are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    if (out_elems == 0 || naux == 0 || zero_op) return;

    const std::vector<double> c_l1 =
        detail::compute_aux_l1_norms_dfcphf(aux_basis, c_aux, kCaller);

    if (!native_supported) {
        const int nsh_aux = aux_basis.nshells();
        const int nsh_obs = obs_basis.nshells();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_sh2bf = obs_basis.shell2bf();
        std::vector<double> tile(ev.max_buffer_size(), 0.0);
        for (int i = 0; i < nsh_obs; ++i) {
            const int ai = obs_basis.shell_atom(i);
            const std::size_t sz_i = obs_basis.shell_size(i);
            const std::size_t bf_i = obs_sh2bf[static_cast<std::size_t>(i)];
            for (int j = 0; j < nsh_obs; ++j) {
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
                    const int slot_atoms[3] = {
                        is_xs_xx ? ap : ai,
                        is_xs_xx ? ai : aj,
                        is_xs_xx ? aj : ap,
                    };
                    for (int slot = 0; slot < 3; ++slot) {
                        const int at = slot_atoms[slot];
                        if (at < 0) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            const auto x = static_cast<std::size_t>(3 * at + ax);
                            if (x < coord_begin || x >= coord_end) continue;
                            double* J_plane = J_3c_deriv_out + (x - coord_begin) * nbf2;
                            const double* blk =
                                tile.data() + static_cast<std::size_t>(3 * slot + ax) * blk_sz;
                            for (std::size_t b = 0; b < sz_i; ++b) {
                                const std::size_t mu = bf_i + b;
                                for (std::size_t c = 0; c < sz_j; ++c) {
                                    const std::size_t nu = bf_j + c;
                                    double acc = 0.0;
                                    for (std::size_t a = 0; a < sz_p; ++a) {
                                        const std::size_t elem = is_xs_xx
                                            ? ((a * sz_i + b) * sz_j + c)
                                            : ((b * sz_j + c) * sz_p + a);
                                        acc = std::fma(c_aux[bf_p + a], blk[elem], acc);
                                    }
                                    J_plane[mu * nbf + nu] += acc;
                                }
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
    if (rsh.is_zero() || !(abs_ps > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    double sb_scale = 1.0;
    if (sb == nullptr && eff_cutoff > 0.0 &&
        ev.screening_method() != ScreeningMethod::Invalid &&
        detail::rsh_is_definite_sign_dfcphf(rsh)) {
        auto_sb = detail::build_auto_dfcphf_schwarz_bounds(
            obs_basis, aux_basis, rsh,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            sb_scale);
        sb = auto_sb.get();
    }
    const bool use_sb =
        (eff_cutoff > 0.0 && sb != nullptr && sb->has_aux() &&
         sb->has_deriv1() && sb->has_aux_deriv1());
    const double half_eff_cutoff = 0.5 * eff_cutoff;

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

    if (aux_cache.nshells == 0 || obs_cache.host_shell_pairs.empty()) return;

    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    const int nsh_aux = aux_cache.nshells;
    const int num_obs_pairs = static_cast<int>(obs_cache.host_shell_pairs.size());

    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, kMaxDeviceOutDoubles / nbf2);

    std::vector<detail::Df3cContractTask> tier1_tasks;
    std::vector<detail::Df3cContractTask> tier2_tasks;
    std::vector<detail::Df3cContractTask> upload_buf;

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * nbf2;
        ws_impl.d_J.zero(win_elems, stream);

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
                constexpr unsigned int kThreads = 128u;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_3c_deriv1_from_aux_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data(),
                    static_cast<int>(n_t1),
                    sub_c0, sub_c1,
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
                const unsigned int grid =
                    std::min(static_cast<unsigned int>(n_t2), max_tier2_blocks);
                detail::df_3c_deriv1_from_aux_tier2_kernel<<<
                    grid, detail::kDfCphfThreads, 0, stream>>>(
                    ws_impl.d_df_3c_contract_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    sub_c0, sub_c1,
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
                if (use_sb) {
                    if (sb->max_triplet_bound_d1(p, kp.i, kp.j) * sb_scale * abs_ps * cp_l1 <
                        half_eff_cutoff) {
                        continue;
                    }
                }

                const detail::Df3cContractTask t{p, pair_idx};
                if (sp.l + l_obs_sum <= 3) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                }
                if (tier1_tasks.size() + tier2_tasks.size() >=
                    detail::kMaxDfCphfTasksPerBatch) {
                    flush_batch();
                }
            }
        }
        flush_batch();

        ws_impl.d_J.download(
            J_3c_deriv_out + (sub_c0 - coord_begin) * nbf2, win_elems, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace libaoint::gpu
