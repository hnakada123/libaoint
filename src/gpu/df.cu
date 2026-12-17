// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/evaluator.h"

#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "df_kernels.cuh"
#include "one_body_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kDfTier2Threads = 128;
inline constexpr std::size_t kMaxDfDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

std::size_t checked_mul_df(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

double sq_dist_arr3(const std::array<double, 3>& a, const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

double max_ln_coeff_shell_host(const Shell& s) noexcept
{
    double best = std::numeric_limits<double>::lowest();
    for (const double v : s.max_ln_coeff) {
        best = std::max(best, v);
    }
    return best;
}

double estimate_shell_unit_ln_scr_host(const Shell& s, ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    if (method != ScreeningMethod::Original) {
        const Shell& u = Shell::unit();
        return ShellPair::max_ln_scr_estimate(s, u, sq_dist_arr3(s.O, u.O), /*conservative=*/true);
    }
    if (s.alpha.empty()) return std::numeric_limits<double>::lowest();
    return max_ln_coeff_shell_host(s);
}

double estimate_obs_pair_ln_scr_host(
    const Shell& s1,
    const Shell& s2,
    ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    const double ab2 = sq_dist_arr3(s1.O, s2.O);
    if (method != ScreeningMethod::Original) {
        return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/true);
    }
    const std::size_t n1 = s1.alpha.size();
    const std::size_t n2 = s2.alpha.size();
    if (n1 == 0 || n2 == 0) return std::numeric_limits<double>::lowest();
    if (n1 == 1 && n2 == 1) {
        const double c1 = s1.max_ln_coeff.empty() ? 0.0 : s1.max_ln_coeff[0];
        const double c2 = s2.max_ln_coeff.empty() ? 0.0 : s2.max_ln_coeff[0];
        if (ab2 == 0.0) return c1 + c2;
        const double a1 = s1.alpha[0];
        const double a2 = s2.alpha[0];
        return -a1 * a2 / (a1 + a2) * ab2 + c1 + c2;
    }
    if (ab2 == 0.0) {
        return max_ln_coeff_shell_host(s1) + max_ln_coeff_shell_host(s2);
    }
    return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/false);
}

constexpr bool pass_ln_pair_host(double bra_est, double ket_est, double ln_cut) noexcept
{
    return bra_est >= ln_cut && ket_est >= ln_cut && (bra_est + ket_est > ln_cut);
}

// ---------------------------------------------------------------------------
// Block-parallel single-axis `xl_cartesian` -> `GpuAxisMode` transformation
// ---------------------------------------------------------------------------
__device__ void transform_df_axis_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst)
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_in * inner;
        for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += kDfTier2Threads) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int total = outer * dim_out * inner;
    for (int idx = static_cast<int>(threadIdx.x); idx < total; idx += kDfTier2Threads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
        }
        dst[idx] = scale * sum;
    }
}

// ---------------------------------------------------------------------------
// 2c DF Tier-1 kernel (`lP + lQ <= 4`, 1 thread = 1 `(P, Q)` pair)
// ---------------------------------------------------------------------------
__global__ void df_2c_tier1_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double buf0[36];
    double buf1[36];
    evaluate_2c_pair_serial_device(
        tasks[tid], bra_shells, bra_prim_pairs, ket_shells, ket_prim_pairs,
        rsh, prescale, tables, nbf_sub_ket, buf0, buf1, d_out);
}

// ---------------------------------------------------------------------------
// 2c DF Tier-2 kernel (`lP + lQ > 4`, `lP, lQ <= 7`, 1 block = 1 `(P, Q)` pair)
// Static shared memory: `(192 + 2592 + 32) * 8 + 4` = 22.0 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ void df_2c_tier2_kernel(
    const Df2cTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ bra_shells,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuAuxShellEntry* __restrict__ ket_shells,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 64];
    __shared__ double s_buf0[1296];  // max 36 * 36
    __shared__ double s_buf1[1296];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df2cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = bra_shells[task.p];
        const GpuAuxShellEntry sq = ket_shells[task.q];
        if (sp.nprim_pairs <= 0 || sq.nprim_pairs <= 0) continue;

        const int lp = sp.l;
        const int lq = sq.l;
        const int np = gpu_ncart(lp);
        const int nq = gpu_ncart(lq);
        const int ncart2 = np * nq;

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart2; idx += kDfTier2Threads) {
            s_buf0[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + lq) / 2 + 1;
        const int s_k = lp + 1;
        double* vrr_x = s_vrr;
        double* vrr_y = s_vrr + 64;
        double* vrr_z = s_vrr + 128;

        const GpuRysPreparedPair* b_pp = bra_prim_pairs + sp.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prim_pairs + sq.prim_pair_offset;

        for (int ib = 0; ib < sp.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            for (int ik = 0; ik < sq.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (threadIdx.x == 0) {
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

                    if (threadIdx.x < 3) {
                        const int ax = static_cast<int>(threadIdx.x);
                        double* dst_vrr = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, lq, 0, seed,
                            cx[ax] * tr, cx[ax] * tr,
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart2;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nq;
                        const int ib_c = idx % nq;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp cq = gpu_cca_component(lq, ib_c);
                        const double vx = vrr_x[cq.lx * s_k + cp.lx];
                        const double vy = vrr_y[cq.ly * s_k + cp.ly];
                        const double vz = vrr_z[cq.lz * s_k + cp.lz];
                        s_buf0[idx] = std::fma(vx * vy, vz, s_buf0[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode mp = static_cast<GpuAxisMode>(sp.axis_mode);
        const GpuAxisMode mq = static_cast<GpuAxisMode>(sq.axis_mode);
        const bool xform_q =
            !(lq == 0 || mq == GpuAxisMode::xl_cartesian ||
              (lq == 1 && mq == GpuAxisMode::uniform_cartesian));
        const bool xform_p =
            !(lp == 0 || mp == GpuAxisMode::xl_cartesian ||
              (lp == 1 && mp == GpuAxisMode::uniform_cartesian));

        double* cur = s_buf0;
        double* nxt = s_buf1;
        int dim_q = nq;
        bool scaled = false;

        if (xform_q) {
            transform_df_axis_block_device(
                lq, mq, np, 1, prescale, *tables.fused_xform, cur, nxt);
            __syncthreads();
            dim_q = sp.dim_out > 0 ? sq.dim_out : gpu_axis_output_dim(lq, mq);
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
        if (xform_p) {
            transform_df_axis_block_device(
                lp, mp, 1, dim_q, scaled ? 1.0 : prescale, *tables.fused_xform, cur, nxt);
            __syncthreads();
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        const int dim_p = sp.dim_out;
        dim_q = sq.dim_out;
        const int total_out = dim_p * dim_q;
        const double final_scale = scaled ? 1.0 : prescale;
        const auto row0 = static_cast<std::size_t>(task.row_off);
        const auto col0 = static_cast<std::size_t>(task.col_off);

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            const int a = idx / dim_q;
            const int b = idx % dim_q;
            const double val = final_scale * cur[idx];
            d_out[(row0 + static_cast<std::size_t>(a)) * nbf_sub_ket +
                  (col0 + static_cast<std::size_t>(b))] = val;
            if (task.mirror_row_off >= 0) {
                d_out[(static_cast<std::size_t>(task.mirror_row_off + b)) * nbf_sub_ket +
                      static_cast<std::size_t>(task.mirror_col_off + a)] = val;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Tier-1 kernel (`lP + l_hi + l_lo <= 4`, 1 thread = 1 triplet)
// ---------------------------------------------------------------------------
__global__ void df_3c_d0_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double buf0[54];
    double buf1[54];
    evaluate_3c_d0_serial_device(
        tasks[tid], aux_on_bra, aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables, n2, n3, buf0, buf1, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d0` Tier-2 kernel (`lP + l_hi + l_lo > 4`, 1 block = 1 triplet)
// Static shared memory: `(3*392 + 2*1536 + 40)*8 + 4` = 33.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ void df_3c_d0_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 1536;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small0[kSmallCartCap];
    __shared__ double s_small1[kSmallCartCap];
    __shared__ double s_t2[20];
    __shared__ double s_pw[20];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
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
        const int ncart3 = np * n_hi * n_lo;

        double* buf0 = (ncart3 <= kSmallCartCap)
                           ? s_small0
                           : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);
        double* buf1 = (ncart3 <= kSmallCartCap)
                           ? s_small1
                           : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart3; idx += kDfTier2Threads) {
            buf0[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo) / 2 + 1;
        const int s_k = lp + 1;
        const int s_l = (l_hi + 1) * s_k;
        const int nh_nl = n_hi * n_lo;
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

                if (threadIdx.x == 0) {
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

                    if (threadIdx.x < 3) {
                        const int ax = static_cast<int>(threadIdx.x);
                        double* dst_vrr = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp, 0, l_hi, l_lo, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        const double vx = vrr_x[cl.lx * s_l + ch.lx * s_k + cp.lx];
                        const double vy = vrr_y[cl.ly * s_l + ch.ly * s_k + cp.ly];
                        const double vz = vrr_z[cl.lz * s_l + ch.lz * s_k + cp.lz];
                        buf0[idx] = std::fma(vx * vy, vz, buf0[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        const int l_arr[3] = {lp, l_hi, l_lo};
        const GpuAxisMode m_arr[3] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
        };
        int dims[3] = {np, n_hi, n_lo};
        double* cur = buf0;
        double* nxt = buf1;
        bool scaled = false;

        for (int ax = 2; ax >= 0; --ax) {
            const int l = l_arr[ax];
            const GpuAxisMode mode = m_arr[ax];
            if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
                (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                continue;
            }
            int outer = 1, inner = 1;
            for (int k = 0; k < ax; ++k) outer *= dims[k];
            for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
            transform_df_axis_block_device(
                l, mode, outer, inner, scaled ? 1.0 : prescale, *tables.fused_xform, cur, nxt);
            __syncthreads();
            dims[ax] = gpu_axis_output_dim(l, mode);
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;
        const double final_scale = scaled ? 1.0 : prescale;
        const bool swapped = (task.swapped_obs != 0u);

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_3c_tile_element_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, task.mirror_r_o1, task.mirror_r_o2,
                n2, n3, idx, final_scale * cur[idx], d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-1 kernel (`lP + l_hi + l_lo <= 2`, 1 thread = 1 triplet)
// Max `ncart3` for `L_total <= 2` is `max(6*1*1, 3*3*1) = 9`, so `cart6[54]`.
// ---------------------------------------------------------------------------
__global__ void df_3c_d1_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart6[6 * 9];
    double xform_tmp[9];
    evaluate_3c_d1_serial_device(
        tasks[tid], aux_on_bra, aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables, n2, n3, set_vol, cart6, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d1` Tier-2 kernel (`lP + l_hi + l_lo > 2`, `l_aux <= 6, l_obs <= 5`,
// 1 block = 1 triplet, `nsets = 9`).
// Static shared memory: `(3*392 + 6*512 + 512 + 36)*8 + 4` = 37.5 KB (<= 48 KB).
// ---------------------------------------------------------------------------
__global__ void df_3c_d1_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart6_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    constexpr int kSmallCartCap = 512;
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart6[6 * kSmallCartCap];
    __shared__ double s_small_tmp[kSmallCartCap];
    __shared__ double s_t2[18];
    __shared__ double s_pw[18];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int best_l = lp;
        if (l_hi > best_l) {
            drop_c = 1;
            best_l = l_hi;
        }
        if (l_lo > best_l) {
            drop_c = 2;
        }
        const int kept_c[2] = {
            (drop_c == 0) ? 1 : 0,
            (drop_c == 2) ? 1 : 2,
        };

        const int lp_ext = lp + ((drop_c != 0) ? 1 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 1 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 1 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart6 =
            (ncart3 <= kSmallCartCap)
                ? s_small_cart6
                : (d_cart6_scratch + static_cast<std::size_t>(blockIdx.x) * 6u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCap)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 6 * ncart3; idx += kDfTier2Threads) {
            cart6[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 1) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        const int nh_nl = n_hi * n_lo;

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

                if (threadIdx.x == 0) {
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

                    if (threadIdx.x < 3) {
                        const int ax = static_cast<int>(threadIdx.x);
                        double* dst_vrr = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);

                        const int ex = cl.lx * s_l + ch.lx * s_k + cp.lx;
                        const int ey = cl.ly * s_l + ch.ly * s_k + cp.ly;
                        const int ez = cl.lz * s_l + ch.lz * s_k + cp.lz;
                        const int pw_x[3] = {cp.lx, ch.lx, cl.lx};
                        const int pw_y[3] = {cp.ly, ch.ly, cl.ly};
                        const int pw_z[3] = {cp.lz, ch.lz, cl.lz};

                        const double ix0 = vrr_x[ex];
                        const double iy0 = vrr_y[ey];
                        const double iz0 = vrr_z[ez];

                        for (int ki = 0; ki < 2; ++ki) {
                            const int c = kept_c[ki];
                            const int st = step_c[c];
                            const double ta = two_a[c];

                            double dx = ta * vrr_x[ex + st];
                            if (pw_x[c] > 0) dx -= static_cast<double>(pw_x[c]) * vrr_x[ex - st];
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[c] > 0) dy -= static_cast<double>(pw_y[c]) * vrr_y[ey - st];
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[c] > 0) dz -= static_cast<double>(pw_z[c]) * vrr_z[ez - st];

                            cart6[(3 * ki + 0) * ncart3 + idx] =
                                std::fma(dx * iy0, iz0, cart6[(3 * ki + 0) * ncart3 + idx]);
                            cart6[(3 * ki + 1) * ncart3 + idx] =
                                std::fma(ix0 * dy, iz0, cart6[(3 * ki + 1) * ncart3 + idx]);
                            cart6[(3 * ki + 2) * ncart3 + idx] =
                                std::fma(ix0 * iy0, dz, cart6[(3 * ki + 2) * ncart3 + idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const int l_arr[3] = {lp, l_hi, l_lo};
        const GpuAxisMode m_arr[3] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
        };
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 6; ++s) {
            double* slot_buf = cart6 + s * ncart3;
            int dims[3] = {np, n_hi, n_lo};
            double* cur = slot_buf;
            double* nxt = xform_tmp;
            bool scaled = false;

            for (int ax = 2; ax >= 0; --ax) {
                const int l = l_arr[ax];
                const GpuAxisMode mode = m_arr[ax];
                if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
                    (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                    continue;
                }
                int outer = 1, inner = 1;
                for (int k = 0; k < ax; ++k) outer *= dims[k];
                for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
                transform_df_axis_block_device(
                    l, mode, outer, inner, scaled ? 1.0 : prescale, *tables.fused_xform, cur, nxt);
                __syncthreads();
                dims[ax] = gpu_axis_output_dim(l, mode);
                scaled = true;
                double* tmp = cur;
                cur = nxt;
                nxt = tmp;
            }

            if (cur != slot_buf) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total_out;
                     idx += kDfTier2Threads) {
                    slot_buf[idx] = cur[idx];
                }
                __syncthreads();
            } else if (!scaled && prescale != 1.0) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total_out;
                     idx += kDfTier2Threads) {
                    slot_buf[idx] *= prescale;
                }
                __syncthreads();
            }
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[kept_c[0]];
        const int slot_k1 = out_slot_of_canon[kept_c[1]];
        const int slot_dr = out_slot_of_canon[drop_c];

        for (int ax = 0; ax < 3; ++ax) {
            const double* v0 = cart6 + (0 + ax) * ncart3;
            const double* v1 = cart6 + (3 + ax) * ncart3;
            double* dst_k0 = d_out + static_cast<std::size_t>(3 * slot_k0 + ax) * set_vol;
            double* dst_k1 = d_out + static_cast<std::size_t>(3 * slot_k1 + ax) * set_vol;
            double* dst_dr = d_out + static_cast<std::size_t>(3 * slot_dr + ax) * set_vol;

            for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
                const double g0 = v0[idx];
                const double g1 = v1[idx];
                const double gd = -(g0 + g1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g0, dst_k0);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, g1, dst_k1);
                scatter_3c_tile_element_device(
                    aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                    task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gd, dst_dr);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-1 kernel (`lp + l_hi + l_lo <= 1`, `ncart3 <= 3`, 1 thread/triplet)
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void df_3c_d2_tier1_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart21[21 * 3];
    double xform_tmp[3];
    evaluate_3c_d2_serial_device<64>(
        tasks[tid], aux_on_bra,
        aux_shells, aux_prim_pairs,
        obs_shells, obs_pairs, obs_prim_pairs,
        rsh, prescale, tables,
        n2, n3, set_vol,
        cart21, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// 3c DF `d2` Tier-2 kernel (`l_aux <= 5, l_obs <= 4`, `nsets = 45`)
// Static shared memory: `(1176 + 3024 + 144 + 32) * 8 + 4` = 35,012 B (`34.19 KB < 48 KB`).
// ---------------------------------------------------------------------------
inline constexpr int kSmallCartCapD2 = 144;

__global__ __launch_bounds__(kDfTier2Threads) void df_3c_d2_tier2_kernel(
    const Df3cTask* __restrict__ tasks,
    int num_tasks,
    bool aux_on_bra,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prim_pairs,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart21_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t cart_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * 392];
    __shared__ double s_small_cart21[21 * kSmallCartCapD2];
    __shared__ double s_small_tmp[kSmallCartCapD2];
    __shared__ double s_t2[16];
    __shared__ double s_pw[16];
    __shared__ int s_total_roots;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry kp_entry = obs_pairs[task.obs_pair_idx];
        if (sp.nprim_pairs <= 0 || kp_entry.nprim_pairs <= 0) continue;

        const GpuShellData s_hi = obs_shells[kp_entry.i];
        const GpuShellData s_lo = obs_shells[kp_entry.j];

        const int lp = sp.l;
        const int l_hi = s_hi.l;
        const int l_lo = s_lo.l;

        int drop_c = 0;
        int best_l = lp;
        if (l_hi > best_l) {
            drop_c = 1;
            best_l = l_hi;
        }
        if (l_lo > best_l) {
            drop_c = 2;
        }
        const int kept_c[2] = {
            (drop_c == 0) ? 1 : 0,
            (drop_c == 2) ? 1 : 2,
        };

        const int lp_ext  = lp   + ((drop_c != 0) ? 2 : 0);
        const int lhi_ext = l_hi + ((drop_c != 1) ? 2 : 0);
        const int llo_ext = l_lo + ((drop_c != 2) ? 2 : 0);

        const int np = gpu_ncart(lp);
        const int n_hi = gpu_ncart(l_hi);
        const int n_lo = gpu_ncart(l_lo);
        const int ncart3 = np * n_hi * n_lo;

        double* cart21 =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_cart21
                : (d_cart21_scratch + static_cast<std::size_t>(blockIdx.x) * 21u * cart_stride);
        double* xform_tmp =
            (ncart3 <= kSmallCartCapD2)
                ? s_small_tmp
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride);

        for (int idx = static_cast<int>(threadIdx.x); idx < 21 * ncart3; idx += kDfTier2Threads) {
            cart21[idx] = 0.0;
        }
        __syncthreads();

        const int nroots = (lp + l_hi + l_lo + 2) / 2 + 1;
        const int s_k = lp_ext + 1;
        const int s_l = (lhi_ext + 1) * s_k;
        const int step_c[3] = {1, s_k, s_l};
        const int nh_nl = n_hi * n_lo;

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
                const int c0 = kept_c[0];
                const int c1 = kept_c[1];

                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;

                if (threadIdx.x == 0) {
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

                    if (threadIdx.x < 3) {
                        const int ax = static_cast<int>(threadIdx.x);
                        double* dst_vrr = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        build_rys_vrr_1d_device(
                            lp_ext, 0, lhi_ext, llo_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            -cpx[ax] * tr, -cpx[ax] * tr,
                            b10, b00, bp01, dst_vrr);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart3;
                         idx += kDfTier2Threads) {
                        const int ia = idx / nh_nl;
                        const int rem = idx % nh_nl;
                        const int ib_c = rem / n_lo;
                        const int ic = rem % n_lo;
                        const GpuCcaComp cp = gpu_cca_component(lp, ia);
                        const GpuCcaComp ch = gpu_cca_component(l_hi, ib_c);
                        const GpuCcaComp cl = gpu_cca_component(l_lo, ic);
                        accumulate_df3c_d2_elem_from_vrr_device(
                            cp, ch, cl, s_k, s_l,
                            c0, step_c[c0], two_a[c0],
                            c1, step_c[c1], two_a[c1],
                            vrr_x, vrr_y, vrr_z, ncart3, idx, cart21);
                    }
                    __syncthreads();
                }
            }
        }

        const int l_arr[3] = {lp, l_hi, l_lo};
        const GpuAxisMode m_arr[3] = {
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
        };
        const int dim_p = sp.dim_out;
        const int dim_hi = s_hi.dim_out;
        const int dim_lo = s_lo.dim_out;
        const int total_out = dim_p * dim_hi * dim_lo;

        for (int s = 0; s < 21; ++s) {
            double* slot_buf = cart21 + s * ncart3;
            int dims[3] = {np, n_hi, n_lo};
            double* cur = slot_buf;
            double* nxt = xform_tmp;
            bool scaled = false;

            for (int ax = 2; ax >= 0; --ax) {
                const int l = l_arr[ax];
                const GpuAxisMode mode = m_arr[ax];
                if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
                    (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                    continue;
                }
                int outer = 1, inner = 1;
                for (int k = 0; k < ax; ++k) outer *= dims[k];
                for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
                transform_df_axis_block_device(
                    l, mode, outer, inner, scaled ? 1.0 : prescale, *tables.fused_xform, cur, nxt);
                __syncthreads();
                dims[ax] = gpu_axis_output_dim(l, mode);
                scaled = true;
                double* tmp = cur;
                cur = nxt;
                nxt = tmp;
            }

            if (cur != slot_buf) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total_out;
                     idx += kDfTier2Threads) {
                    slot_buf[idx] = cur[idx];
                }
                __syncthreads();
            } else if (!scaled && prescale != 1.0) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total_out;
                     idx += kDfTier2Threads) {
                    slot_buf[idx] *= prescale;
                }
                __syncthreads();
            }
        }

        const bool swapped = (task.swapped_obs != 0u);
        const int out_slot_of_canon[3] = {
            aux_on_bra ? 0 : 2,
            aux_on_bra ? (swapped ? 2 : 1) : (swapped ? 1 : 0),
            aux_on_bra ? (swapped ? 1 : 2) : (swapped ? 0 : 1),
        };
        const int slot_k0 = out_slot_of_canon[kept_c[0]];
        const int slot_k1 = out_slot_of_canon[kept_c[1]];
        const int slot_dr = out_slot_of_canon[drop_c];

        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kDfTier2Threads) {
            scatter_df3c_d2_hess45_elem_device(
                aux_on_bra, swapped, dim_p, dim_hi, dim_lo,
                task.r1, task.r2, task.r3, n2, n3, set_vol,
                cart21, ncart3, idx, slot_k0, slot_k1, slot_dr, d_out);
        }
        __syncthreads();
    }
}

}  // namespace

}  // namespace detail

void compute_matrix(
    const Evaluator& ev,
    double* out,
    Workspace& ws)
{
    (void)ev.nshellsets();  // validates non-moved-from `Evaluator`
    compute_matrix_block(
        ev,
        0, ev.bra_basis().nshells(),
        0, ev.ket_basis().nshells(),
        out, ws, -1.0);
}

void compute_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const std::size_t ncomp = ev.nshellsets();
    if (ev.deriv_order() != 0) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: only deriv_order == 0 is supported");
    }
    if (ev.braket() != BraKet::x_x && ev.braket() != BraKet::xs_xs) {
        throw std::logic_error(
            "libaoint::gpu::compute_matrix_block: requires BraKet::x_x or BraKet::xs_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_matrix_block: cutoff must be finite");
    }
    if (ev.braket() == BraKet::x_x) {
        detail::compute_one_body_matrix_block(
            ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end, out, ws);
        return;
    }
    const bool zero_op = ev.is_zero_operator();

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t nbf_sub_bra = bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket = ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t mat_elems = detail::checked_mul_df(
        nbf_sub_bra, nbf_sub_ket, "libaoint::gpu::compute_matrix_block");
    const std::size_t total_elems = detail::checked_mul_df(
        ncomp, mat_elems, "libaoint::gpu::compute_matrix_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_matrix_block: null output buffer");
    }

    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported =
        (ev.braket() == BraKet::xs_xs) &&
        ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            ev.compute_matrix_block(
                bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
                out, ws_impl.cpu_fallback_ws, cutoff);
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::compute_matrix_block: non-Coulomb two-centre "
            "(BraKet::xs_xs) evaluators are not supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate to CPU)");
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        std::fill_n(out, total_elems, 0.0);
        return;
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const bool same_ctx = bra_basis.same_shells(ket_basis);
    auto& bra_cache = ws_impl.aux_cache_a;
    bra_cache.prepare(
        bra_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);
    auto& ket_cache = same_ctx ? ws_impl.aux_cache_a : ws_impl.aux_cache_b;
    if (!same_ctx) {
        ket_cache.prepare(
            ket_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            stream);
    }

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const SchwarzBounds* sb = ev.schwarz_bounds();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    std::vector<double> bra_ln_est;
    std::vector<double> ket_ln_est;
    if (use_ln_scr) {
        const auto& b_shells = bra_basis.shells();
        bra_ln_est.resize(static_cast<std::size_t>(bra_sh_end - bra_sh_begin));
        for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
            bra_ln_est[static_cast<std::size_t>(i - bra_sh_begin)] =
                detail::estimate_shell_unit_ln_scr_host(
                    b_shells[static_cast<std::size_t>(i)], scr_method);
        }
        if (same_ctx && bra_sh_begin == ket_sh_begin && bra_sh_end == ket_sh_end) {
            ket_ln_est = bra_ln_est;
        } else {
            const auto& k_shells = ket_basis.shells();
            ket_ln_est.resize(static_cast<std::size_t>(ket_sh_end - ket_sh_begin));
            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                ket_ln_est[static_cast<std::size_t>(j - ket_sh_begin)] =
                    detail::estimate_shell_unit_ln_scr_host(
                        k_shells[static_cast<std::size_t>(j)], scr_method);
            }
        }
    }

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf_bra_base = b_sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base = k_sh2bf[static_cast<std::size_t>(ket_sh_begin)];
    const bool single_pass = (mat_elems <= detail::kMaxDfDeviceDoubles);

    std::vector<detail::Df2cTask> tier1_tasks;
    std::vector<detail::Df2cTask> tier2_tasks;

    int cur_bra = bra_sh_begin;
    while (cur_bra < bra_sh_end) {
        int next_bra = bra_sh_end;
        if (!single_pass) {
            next_bra = cur_bra + 1;
            while (next_bra < bra_sh_end) {
                const std::size_t rows =
                    bra_basis.shell_range_nbf(cur_bra, next_bra + 1);
                if (rows * nbf_sub_ket > detail::kMaxDfDeviceDoubles) break;
                ++next_bra;
            }
        }

        const std::size_t chunk_bra_nbf = bra_basis.shell_range_nbf(cur_bra, next_bra);
        const std::size_t chunk_elems = chunk_bra_nbf * nbf_sub_ket;
        const std::size_t bf_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_bra)];
        const bool use_sym = single_pass && same_ctx;
        const int ov_begin = std::max(cur_bra, ket_sh_begin);
        const int ov_end = std::min(next_bra, ket_sh_end);

        tier1_tasks.clear();
        tier2_tasks.clear();

        for (int i = cur_bra; i < next_bra; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const auto& sp = bra_cache.host_shells[si];
            if (sp.nprim_pairs <= 0) continue;

            const int off_i = static_cast<int>(b_sh2bf[si] - bf_chunk_base);
            const bool i_in_ov = use_sym && (i >= ov_begin && i < ov_end);

            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
                if (both_in_ov && j > i) continue;

                const auto sj = static_cast<std::size_t>(j);
                const auto& sq = ket_cache.host_shells[sj];
                if (sq.nprim_pairs <= 0) continue;

                if (eff_cutoff > 0.0) {
                    if (sb != nullptr) {
                        if (sb->has_aux() &&
                            sb->aux_pair_bound_d0(i, j) * abs_ps < eff_cutoff) {
                            continue;
                        }
                    } else if (use_ln_scr) {
                        const double be =
                            bra_ln_est[static_cast<std::size_t>(i - bra_sh_begin)];
                        const double ke =
                            ket_ln_est[static_cast<std::size_t>(j - ket_sh_begin)];
                        if (!detail::pass_ln_pair_host(be, ke, ln_cut)) continue;
                    }
                }

                detail::Df2cTask t{};
                t.p = i;
                t.q = j;
                t.row_off = off_i;
                t.col_off = static_cast<int>(k_sh2bf[sj] - bf_ket_base);
                if (both_in_ov && i != j) {
                    t.mirror_row_off = static_cast<int>(b_sh2bf[sj] - bf_chunk_base);
                    t.mirror_col_off = static_cast<int>(k_sh2bf[si] - bf_ket_base);
                }

                if (sp.l + sq.l <= 4) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                }
            }
        }

        ws_impl.d_df_out.zero(chunk_elems, stream);
        const detail::GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<detail::Df2cTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_2c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                detail::df_2c_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                    ws_impl.d_df_2c_tasks.data(),
                    static_cast<int>(n_t1),
                    bra_cache.d_shells.data(),
                    bra_cache.d_prim_pairs.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    nbf_sub_ket, ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
            if (n_t2 > 0) {
                const unsigned int max_blocks =
                    static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_blocks);
                detail::df_2c_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                    ws_impl.d_df_2c_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    bra_cache.d_shells.data(),
                    bra_cache.d_prim_pairs.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prim_pairs.data(),
                    rsh, prescale, tables_view,
                    nbf_sub_ket, ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        const std::size_t dst_row_off = bf_chunk_base - bf_bra_base;
        ws_impl.d_df_out.download(
            out + dst_row_off * nbf_sub_ket, chunk_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

        cur_bra = next_bra;
    }
}

void compute3c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const std::size_t nsets = ev.nshellsets();
    if (ev.braket() != BraKet::xs_xx && ev.braket() != BraKet::xx_xs) {
        throw std::logic_error(
            "libaoint::gpu::compute3c_block: requires BraKet::xs_xx or BraKet::xx_xs");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute3c_block: cutoff must be finite");
    }
    const bool zero_op = ev.is_zero_operator();

    const bool is_xs_xx = (ev.braket() == BraKet::xs_xx);
    const BasisContext& ctx1 = ev.bra_basis();
    const BasisContext& ctx2 = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const BasisContext& ctx3 = ev.ket_basis();

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);

    const std::size_t n23 = detail::checked_mul_df(
        n2, n3, "libaoint::gpu::compute3c_block");
    const std::size_t vol = detail::checked_mul_df(
        n1, n23, "libaoint::gpu::compute3c_block");
    const std::size_t total_elems = detail::checked_mul_df(
        nsets, vol, "libaoint::gpu::compute3c_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::compute3c_block: null output buffer");
    }

    const int deriv = ev.deriv_order();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported =
        (deriv >= 0 && deriv <= 2) &&
        ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            ev.compute3c_block(
                s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end,
                out, ws_impl.cpu_fallback_ws, cutoff);
            return;
        }
        throw unsupported_operation(
            "libaoint::gpu::compute3c_block: only Coulomb-family 3-centre integrals "
            "(deriv_order 0, 1, or 2) are supported natively on the GPU "
            "(set FallbackPolicy::cpu_fallback to delegate other operators to CPU)");
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) {
        std::fill_n(out, total_elems, 0.0);
        return;
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const BasisContext& aux_basis = is_xs_xx ? ev.bra_basis() : ev.ket_basis();
    const BasisContext& obs_basis = is_xs_xx ? ev.ket_basis() : ev.bra_basis();
    const SchwarzBounds* sb = ev.schwarz_bounds();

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
        sb, /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/(
            (deriv == 2 && sb != nullptr && sb->has_deriv2()) ? 2
          : ((deriv == 1 && sb != nullptr && sb->has_deriv1()) ? 1 : 0)));

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    const int aux_full_beg = is_xs_xx ? s1_begin : s3_begin;
    const int aux_full_end = is_xs_xx ? s1_end : s3_end;
    std::vector<double> aux_ln_est;
    if (use_ln_scr) {
        const auto& a_shells = aux_basis.shells();
        aux_ln_est.resize(static_cast<std::size_t>(aux_full_end - aux_full_beg));
        for (int sa = aux_full_beg; sa < aux_full_end; ++sa) {
            aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)] =
                detail::estimate_shell_unit_ln_scr_host(
                    a_shells[static_cast<std::size_t>(sa)], scr_method);
        }
    }

    const auto& sh2bf1 = ctx1.shell2bf();
    const auto& sh2bf2 = ctx2.shell2bf();
    const auto& sh2bf3 = ctx3.shell2bf();
    const std::size_t bf1_base = sh2bf1[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = sh2bf2[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = sh2bf3[static_cast<std::size_t>(s3_begin)];

    const bool single_pass = (total_elems <= detail::kMaxDfDeviceDoubles);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));

    std::vector<detail::Df3cTask> tier1_tasks;
    std::vector<detail::Df3cTask> tier2_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = s1_end;
        if (!single_pass) {
            next_s1 = cur_s1 + 1;
            while (next_s1 < s1_end) {
                const std::size_t rows1 = ctx1.shell_range_nbf(cur_s1, next_s1 + 1);
                if (nsets * rows1 * n23 > detail::kMaxDfDeviceDoubles) break;
                ++next_s1;
            }
        }

        const std::size_t chunk_n1 = ctx1.shell_range_nbf(cur_s1, next_s1);
        const std::size_t chunk_vol = chunk_n1 * n23;
        const std::size_t chunk_total = nsets * chunk_vol;
        const std::size_t bf1_chunk_base = sh2bf1[static_cast<std::size_t>(cur_s1)];

        const int obs1_beg = is_xs_xx ? s2_begin : cur_s1;
        const int obs1_end = is_xs_xx ? s2_end : next_s1;
        const int obs2_beg = is_xs_xx ? s3_begin : s2_begin;
        const int obs2_end = is_xs_xx ? s3_end : s2_end;
        const int aux_beg = is_xs_xx ? cur_s1 : s3_begin;
        const int aux_end = is_xs_xx ? next_s1 : s3_end;

        const std::size_t bf_obs1_base = is_xs_xx ? bf2_base : bf1_chunk_base;
        const std::size_t bf_obs2_base = is_xs_xx ? bf3_base : bf2_base;
        const std::size_t bf_aux_base = is_xs_xx ? bf1_chunk_base : bf3_base;
        const auto& obs_sh2bf = obs_basis.shell2bf();
        const auto& aux_sh2bf = aux_basis.shell2bf();
        const auto& obs_host_shells = obs_basis.shells();

        const bool use_pair_sym = (deriv == 0) && single_pass;
        const int ov_begin = std::max(obs1_beg, obs2_beg);
        const int ov_end = std::min(obs1_end, obs2_end);

        tier1_tasks.clear();
        tier2_tasks.clear();
        int max_tier2_ncart3 = 0;

        for (int o1 = obs1_beg; o1 < obs1_end; ++o1) {
            const auto io1 = static_cast<std::size_t>(o1);
            const int r_o1 = static_cast<int>(obs_sh2bf[io1] - bf_obs1_base);
            const bool o1_in_ov = use_pair_sym && (o1 >= ov_begin && o1 < ov_end);

            for (int o2 = obs2_beg; o2 < obs2_end; ++o2) {
                const bool both_in_ov = o1_in_ov && (o2 >= ov_begin && o2 < ov_end);
                if (both_in_ov && o2 > o1) continue;

                const int p_hi = std::max(o1, o2);
                const int p_lo = std::min(o1, o2);
                const std::size_t tri =
                    static_cast<std::size_t>(p_hi) *
                        (static_cast<std::size_t>(p_hi) + 1u) / 2u +
                    static_cast<std::size_t>(p_lo);
                const int pair_idx = obs_cache.host_tri_to_pair_idx[tri];
                if (pair_idx < 0) continue;

                double obs_est = 0.0;
                if (use_ln_scr) {
                    obs_est = detail::estimate_obs_pair_ln_scr_host(
                        obs_host_shells[io1],
                        obs_host_shells[static_cast<std::size_t>(o2)],
                        scr_method);
                    if (obs_est < ln_cut) continue;
                }

                const auto io2 = static_cast<std::size_t>(o2);
                const int r_o2 = static_cast<int>(obs_sh2bf[io2] - bf_obs2_base);
                const int mirror_o1 =
                    (both_in_ov && o1 != o2)
                        ? static_cast<int>(obs_sh2bf[io2] - bf_obs1_base)
                        : -1;
                const int mirror_o2 =
                    (both_in_ov && o1 != o2)
                        ? static_cast<int>(obs_sh2bf[io1] - bf_obs2_base)
                        : -1;
                const std::uint8_t swapped = (o1 < o2) ? 1u : 0u;

                const int l_hi = obs_host_shells[static_cast<std::size_t>(p_hi)].contr[0].l;
                const int l_lo = obs_host_shells[static_cast<std::size_t>(p_lo)].contr[0].l;
                const int nc_obs = detail::gpu_ncart(l_hi) * detail::gpu_ncart(l_lo);

                for (int sa = aux_beg; sa < aux_end; ++sa) {
                    const auto ia = static_cast<std::size_t>(sa);
                    const auto& sp = aux_cache.host_shells[ia];
                    if (sp.nprim_pairs <= 0) continue;

                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr) {
                            if (deriv == 0) {
                                if (sb->has_aux() &&
                                    sb->triplet_bound_d0(sa, o1, o2) * abs_ps < eff_cutoff) {
                                    continue;
                                }
                            } else if (deriv == 1) {
                                if (sb->has_aux() && sb->has_deriv1() &&
                                    sb->has_aux_deriv1() &&
                                    sb->max_triplet_bound_d1(sa, o1, o2) * abs_ps <
                                        eff_cutoff) {
                                    continue;
                                }
                            } else if (deriv == 2) {
                                if (sb->has_aux() && sb->has_deriv2() &&
                                    sb->has_aux_deriv2() &&
                                    sb->max_triplet_bound_d2(sa, o1, o2) * abs_ps <
                                        eff_cutoff) {
                                    continue;
                                }
                            }
                        } else if (use_ln_scr) {
                            const double ae =
                                aux_ln_est[static_cast<std::size_t>(sa - aux_full_beg)];
                            if (!detail::pass_ln_pair_host(ae, obs_est, ln_cut)) continue;
                        }
                    }

                    const int r_aux = static_cast<int>(aux_sh2bf[ia] - bf_aux_base);
                    detail::Df3cTask t{};
                    t.aux_sh = sa;
                    t.obs_pair_idx = pair_idx;
                    t.r1 = is_xs_xx ? r_aux : r_o1;
                    t.r2 = is_xs_xx ? r_o1 : r_o2;
                    t.r3 = is_xs_xx ? r_o2 : r_aux;
                    t.mirror_r_o1 = mirror_o1;
                    t.mirror_r_o2 = mirror_o2;
                    t.swapped_obs = swapped;

                    const int l_tot = sp.l + l_hi + l_lo;
                    const int tier1_limit = (deriv == 0) ? 4 : ((deriv == 1) ? 2 : 1);
                    if (l_tot <= tier1_limit) {
                        tier1_tasks.push_back(t);
                    } else {
                        tier2_tasks.push_back(t);
                        max_tier2_ncart3 =
                            std::max(max_tier2_ncart3, detail::gpu_ncart(sp.l) * nc_obs);
                    }
                }
            }
        }

        ws_impl.d_df_out.zero(chunk_total, stream);
        const detail::GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<detail::Df3cTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_df_3c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            if (deriv == 0) {
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    detail::df_3c_d0_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data(),
                        static_cast<int>(n_t1),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3, ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_tier2_blocks);
                    std::size_t stride = 0;
                    if (max_tier2_ncart3 > 1536) {
                        stride = static_cast<std::size_t>(max_tier2_ncart3);
                        ws_impl.d_block_cart_scratch.ensure(grid * stride);
                        ws_impl.d_block_xform_scratch.ensure(grid * stride);
                    }
                    detail::df_3c_d0_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        stride,
                        ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else if (deriv == 1) {
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    detail::df_3c_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data(),
                        static_cast<int>(n_t1),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3, chunk_vol, ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_tier2_blocks);
                    std::size_t stride = 0;
                    if (max_tier2_ncart3 > 512) {
                        stride = static_cast<std::size_t>(max_tier2_ncart3);
                        ws_impl.d_block_cart_scratch.ensure(grid * 6u * stride);
                        ws_impl.d_block_xform_scratch.ensure(grid * stride);
                    }
                    detail::df_3c_d1_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3, chunk_vol,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        stride,
                        ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else {
                // `deriv == 2` (`nsets == 45`)
                if (n_t1 > 0) {
                    constexpr unsigned int kThreads = 128;
                    const unsigned int grid =
                        static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                    detail::df_3c_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data(),
                        static_cast<int>(n_t1),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3, chunk_vol, ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_tier2_blocks);
                    std::size_t stride = 0;
                    if (max_tier2_ncart3 > detail::kSmallCartCapD2) {
                        stride = static_cast<std::size_t>(max_tier2_ncart3);
                        ws_impl.d_block_cart_scratch.ensure(grid * 21u * stride);
                        ws_impl.d_block_xform_scratch.ensure(grid * stride);
                    }
                    detail::df_3c_d2_tier2_kernel<<<grid, detail::kDfTier2Threads, 0, stream>>>(
                        ws_impl.d_df_3c_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        is_xs_xx,
                        aux_cache.d_shells.data(),
                        aux_cache.d_prim_pairs.data(),
                        obs_cache.d_shells.data(),
                        obs_cache.d_shell_pairs.data(),
                        obs_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view,
                        n2, n3, chunk_vol,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        stride,
                        ws_impl.d_df_out.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n23;
        if (single_pass) {
            ws_impl.d_df_out.download(out, chunk_total, stream);
        } else {
            for (std::size_t set = 0; set < nsets; ++set) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    out + set * vol + r1_dst_off,
                    ws_impl.d_df_out.data() + set * chunk_vol,
                    chunk_vol * sizeof(double),
                    cudaMemcpyDeviceToHost,
                    stream));
            }
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

        cur_s1 = next_s1;
    }
}

}  // namespace libaoint::gpu
