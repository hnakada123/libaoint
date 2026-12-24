// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI 4-stage `O(N^5)` AO -> MO half-transform and full MO-transform
// GPU kernels, shared Stage-1/2 batch driver, and public entry points.

#include "libaoint/gpu/fock.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "eri4c/eri4c_mo_kernels.cuh"
#include "general_2body/general_2body_drivers.hpp"
#include "core/linalg.cuh"
#include "eri4c/eri4c_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kEri4cTier2Threads = 256;
inline constexpr int kEri4cD0SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr std::size_t kMaxEri4cDeviceDoubles = 32u * 1024u * 1024u;  // 256 MB
inline constexpr std::size_t kMaxMoStageDoubles = 16u * 1024u * 1024u;      // 128 MB

// ---------------------------------------------------------------------------
// 4-stage `O(N^5)` AO -> MO pipeline CUDA kernels
// ---------------------------------------------------------------------------

// Stage 1a: Tier-1 quarter-1 kernel (`la + lb + lc + ld <= 4`, `0 KB` shared)
__global__ __launch_bounds__(128) void eri4c_quarter1_tier1_kernel(
    const Eri4cQuarter1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ T_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart_buf[81];
    double xform_buf[81];
    double vrr_buf[3 * 16];
    contract_4c_quarter1_serial_device(
        tasks[tid], shells, shell_pairs, prim_pairs,
        rsh, prescale, tables, C4_sub, s_len, nbf,
        cart_buf, xform_buf, vrr_buf, T_out);
}

// Stage 1b: Tier-2 quarter-1 kernel (`la + lb + lc + ld > 4`, `41.59 KB < 48 KB` shared)
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_quarter1_tier2_kernel(
    const Eri4cQuarter1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C4_sub,
    std::size_t s_len,
    std::size_t nbf,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ T_out)
{
    __shared__ double s_vrr[3 * kEri4cD0SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[784];
    __shared__ std::uint16_t s_bra_y[784];
    __shared__ std::uint16_t s_bra_z[784];
    __shared__ std::uint16_t s_ket_x[784];
    __shared__ std::uint16_t s_ket_y[784];
    __shared__ std::uint16_t s_ket_z[784];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cQuarter1Task task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];
        const GpuShellData si = shells[bp_entry.i];
        const GpuShellData sj = shells[bp_entry.j];
        const GpuShellData sk = shells[kp_entry.i];
        const GpuShellData sl = shells[kp_entry.j];

        const int la = si.l;
        const int lb = sj.l;
        const int lc = sk.l;
        const int ld = sl.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int nd = gpu_ncart(ld);
        const int nAB = na * nb;
        const int nCD = nc * nd;
        const int ncart4 = nAB * nCD;
        const int nroots = (la + lb + lc + ld) / 2 + 1;

        const int s_b = la + 1;
        const int s_c = (lb + 1) * s_b;
        const int s_d = (lc + 1) * s_c;
        const int prod_l1 = (ld + 1) * s_d;

        double* vrr_base = (prod_l1 <= kEri4cD0SharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2401u);
        double* Ix = vrr_base;
        double* Iy = vrr_base + prod_l1;
        double* Iz = vrr_base + 2 * prod_l1;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
        }
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
            cart_buf[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0u) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_prefW);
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
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_prefW[r] : 1.0;
                        double* axis_dst = (ax == 0) ? Ix : ((ax == 1) ? Iy : Iz);
                        build_rys_vrr_1d_device(
                            la, lb, lc, ld, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ncart4;
                         idx += kEri4cTier2Threads) {
                        const int ab = idx / nCD;
                        const int cd = idx % nCD;
                        const double vx = Ix[static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab])];
                        const double vy = Iy[static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab])];
                        const double vz = Iz[static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab])];
                        cart_buf[idx] = std::fma(vx * vy, vz, cart_buf[idx]);
                    }
                    __syncthreads();
                }
            }
        }

        const double* eri_out = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, cart_buf, xform_buf);

        const int ni = si.dim_out;
        const int nj = sj.dim_out;
        const int nk = sk.dim_out;
        const int nl = sl.dim_out;
        const int n_ab = ni * nj;
        const int n_cd = nk * nl;
        const int off_k = sk.bf_offset;
        const int off_l = sl.bf_offset;
        const int s_len_i = static_cast<int>(s_len);

        const int tot_c = n_ab * s_len_i * nk;
        for (int idx = static_cast<int>(threadIdx.x); idx < tot_c; idx += kEri4cTier2Threads) {
            const int c = idx % nk;
            const int tmp = idx / nk;
            const int s_rel = tmp % s_len_i;
            const int ab_loc = tmp / s_len_i;
            const double* eri_abc = eri_out + ab_loc * n_cd + c * nl;
            double acc = 0.0;
            for (int d = 0; d < nl; ++d) {
                acc = std::fma(
                    eri_abc[d],
                    gpu_ldg(C4_sub + static_cast<std::size_t>(off_l + d) * s_len +
                            static_cast<std::size_t>(s_rel)),
                    acc);
            }
            if (acc != 0.0) {
                const std::size_t row =
                    static_cast<std::size_t>(task.ab_base + ab_loc) * s_len +
                    static_cast<std::size_t>(s_rel);
                gpu_atomic_add_f64(T_out + row * nbf + off_k + c, acc);
            }
        }

        if (kp_entry.i != kp_entry.j) {
            const int tot_d = n_ab * s_len_i * nl;
            for (int idx = static_cast<int>(threadIdx.x); idx < tot_d; idx += kEri4cTier2Threads) {
                const int d = idx % nl;
                const int tmp = idx / nl;
                const int s_rel = tmp % s_len_i;
                const int ab_loc = tmp / s_len_i;
                const double* eri_ab = eri_out + ab_loc * n_cd;
                double acc2 = 0.0;
                for (int c = 0; c < nk; ++c) {
                    acc2 = std::fma(
                        eri_ab[c * nl + d],
                        gpu_ldg(C4_sub + static_cast<std::size_t>(off_k + c) * s_len +
                                static_cast<std::size_t>(s_rel)),
                        acc2);
                }
                if (acc2 != 0.0) {
                    const std::size_t row =
                        static_cast<std::size_t>(task.ab_base + ab_loc) * s_len +
                        static_cast<std::size_t>(s_rel);
                    gpu_atomic_add_f64(T_out + row * nbf + off_l + d, acc2);
                }
            }
        }
        __syncthreads();
    }
}


// Half-transform unpack kernel: scatters `H_tilde[(ab * s_len + s) * r_len + r]`
// into `d_half_dst[((sub_mu * nbf + nu) * dst_nmo1 + (r_off + r)) * dst_nmo2 + (s_off + s)]`.
__global__ void eri4c_half_unpack_kernel(
    const Eri4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ H_tilde,
    std::size_t nbf,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo1,
    std::size_t dst_nmo2,
    std::size_t r_off,
    std::size_t s_off,
    double* __restrict__ d_half_dst)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t dst_k_rs = dst_nmo1 * dst_nmo2;
    for (int b_idx = static_cast<int>(blockIdx.x);
         b_idx < n_metas;
         b_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBraBatchMeta meta = metas[b_idx];
        const int n_ab = meta.dim_i * meta.dim_j;
        const std::size_t total = static_cast<std::size_t>(n_ab) * k_rs;

        for (std::size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const std::size_t rs = idx % k_rs;
            const int ab_loc = static_cast<int>(idx / k_rs);
            const std::size_t r = rs / s_len;
            const std::size_t s = rs % s_len;
            const std::size_t dst_rs = (r_off + r) * dst_nmo2 + (s_off + s);
            const int a = ab_loc / meta.dim_j;
            const int b = ab_loc % meta.dim_j;

            const double val = H_tilde[
                (static_cast<std::size_t>(meta.ab_base + ab_loc) * s_len + s) * r_len + r];

            if (meta.sub_off_i >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_i + a);
                const auto col = static_cast<std::size_t>(meta.off_j + b);
                d_half_dst[(row * nbf + col) * dst_k_rs + dst_rs] = val;
            }
            if (meta.sh_i != meta.sh_j && meta.sub_off_j >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_j + b);
                const auto col = static_cast<std::size_t>(meta.off_i + a);
                d_half_dst[(row * nbf + col) * dst_k_rs + dst_rs] = val;
            }
        }
    }
}

// Stage 3 kernel: `blockIdx.x` indexes `meta` in `[0, n_metas)`, threads stride
// over `(p * k_rs + rs)` and contract along `dim_i` / `dim_j` into `V_out`.
__global__ void eri4c_stage3_bra_accum_kernel(
    const Eri4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ H_tilde,
    const double* __restrict__ C1_sub,
    std::size_t p_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t nbf,
    double* __restrict__ V_out)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t n_prs = p_len * k_rs;

    for (int b_idx = static_cast<int>(blockIdx.x);
         b_idx < n_metas;
         b_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBraBatchMeta meta = metas[b_idx];

        const std::size_t tot1 = n_prs * static_cast<std::size_t>(meta.dim_j);
        for (std::size_t idx = threadIdx.x; idx < tot1; idx += blockDim.x) {
            const int b_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_j));
            const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_j);
            const std::size_t p = prs / k_rs;
            const std::size_t rs = prs % k_rs;
            const std::size_t r = rs / s_len;
            const std::size_t s = rs % s_len;
            const std::size_t sr = s * r_len + r;

            double acc = 0.0;
            for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                const auto ab = static_cast<std::size_t>(
                    meta.ab_base + a_ao * meta.dim_j + b_ao);
                const double h_val = H_tilde[ab * k_rs + sr];
                const double c_val = gpu_ldg(
                    C1_sub + static_cast<std::size_t>(meta.off_i + a_ao) * p_len + p);
                acc = std::fma(c_val, h_val, acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(V_out + prs * nbf + meta.off_j + b_ao, acc);
            }
        }

        if (meta.sh_i != meta.sh_j) {
            const std::size_t tot2 = n_prs * static_cast<std::size_t>(meta.dim_i);
            for (std::size_t idx = threadIdx.x; idx < tot2; idx += blockDim.x) {
                const int a_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_i));
                const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_i);
                const std::size_t p = prs / k_rs;
                const std::size_t rs = prs % k_rs;
                const std::size_t r = rs / s_len;
                const std::size_t s = rs % s_len;
                const std::size_t sr = s * r_len + r;

                double acc2 = 0.0;
                for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                    const auto ab = static_cast<std::size_t>(
                        meta.ab_base + a_ao * meta.dim_j + b_ao);
                    const double h_val = H_tilde[ab * k_rs + sr];
                    const double c_val = gpu_ldg(
                        C1_sub + static_cast<std::size_t>(meta.off_j + b_ao) * p_len + p);
                    acc2 = std::fma(c_val, h_val, acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(V_out + prs * nbf + meta.off_i + a_ao, acc2);
                }
            }
        }
    }
}

// Stage 4 permute kernel: `W[(p * k_rs + rs) * q_len + q]` ->
// `d_out[(((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s)]`.
__global__ void eri4c_stage4_permute_kernel(
    const double* __restrict__ W_in,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* __restrict__ d_out)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t total = p_len * q_len * k_rs;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const std::size_t rs = idx % k_rs;
    const std::size_t pq = idx / k_rs;
    const std::size_t q = pq % q_len;
    const std::size_t p = pq / q_len;
    const std::size_t r = rs / s_len;
    const std::size_t s = rs % s_len;
    const std::size_t dst_idx =
        (((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s);
    d_out[dst_idx] = W_in[(p * k_rs + rs) * q_len + q];
}

}  // namespace

void launch_eri4c_stage4_permute(
    const double* d_W,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* d_out,
    cudaStream_t stream)
{
    const std::size_t total = p_len * q_len * r_len * s_len;
    if (total == 0) return;
    constexpr unsigned int kThreads = 256u;
    const unsigned int grid = static_cast<unsigned int>((total + kThreads - 1u) / kThreads);
    eri4c_stage4_permute_kernel<<<grid, kThreads, 0, stream>>>(
        d_W, p_len, q_len, r_len, s_len,
        dst_nmo2, dst_nmo3, dst_nmo4,
        p_off, q_off, r_off, s_off,
        d_out);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

namespace {

// Shared Stage-1 (Quarter-1 Rys AO->MO contraction) + Stage-2 (`T * C3` DGEMM) +
// `Eri4cBraBatchMeta` upload helper used by both `half_transform` and `mo_transform`.
struct Eri4cQuarter12BatchResult {
    double* d_H_tilde = nullptr;
    Eri4cBraBatchMeta* d_metas = nullptr;
};

Eri4cQuarter12BatchResult eval_eri4c_quarter12_batch_to_device(
    GpuWorkspaceImpl& ws_impl,
    GpuScratchScope& batch_scope,
    const DeviceBasisCache& cache,
    const std::vector<Eri4cQuarter1Task>& t1_tasks,
    const std::vector<Eri4cQuarter1Task>& t2_tasks,
    std::vector<Eri4cQuarter1Task>& all_tasks,
    const std::vector<Eri4cBraBatchMeta>& batch_metas,
    std::size_t m_b,
    int max_t2_ncart4,
    bool need_vrr,
    const GpuRshParams& rsh,
    double prescale,
    const GpuMathTablesView& tables_view,
    const double* d_c3_ptr,
    std::size_t c3_ldb,
    std::size_t r_len,
    const double* d_c4_ptr,
    std::size_t s_len,
    std::size_t nbf,
    unsigned int max_tier2_blocks)
{
    cudaStream_t stream = ws_impl.stream;
    const std::size_t n_t1 = t1_tasks.size();
    const std::size_t n_t2 = t2_tasks.size();
    const std::size_t m_rows = m_b * s_len;

    double* d_T = batch_scope.zero<double>(m_rows * nbf);

    all_tasks.clear();
    all_tasks.reserve(n_t1 + n_t2);
    all_tasks.insert(all_tasks.end(), t1_tasks.begin(), t1_tasks.end());
    all_tasks.insert(all_tasks.end(), t2_tasks.begin(), t2_tasks.end());
    Eri4cQuarter1Task* d_q1_tasks =
        batch_scope.upload(all_tasks.data(), all_tasks.size());

    constexpr std::size_t kMaxQ1Launch = 16u * 1024u * 1024u;
    for (std::size_t t0 = 0; t0 < n_t1; t0 += kMaxQ1Launch) {
        const std::size_t sub = std::min(kMaxQ1Launch, n_t1 - t0);
        constexpr unsigned int kThreads = 128u;
        const unsigned int grid =
            static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
        eri4c_quarter1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
            d_q1_tasks + t0, static_cast<int>(sub),
            cache.d_shells.data(), cache.d_shell_pairs.data(),
            cache.d_prim_pairs.data(),
            rsh, prescale, tables_view,
            d_c4_ptr, s_len, nbf, d_T);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }

    if (n_t2 > 0) {
        const std::size_t stride =
            static_cast<std::size_t>(std::max(1, max_t2_ncart4));
        const std::size_t mem_cap_blocks =
            std::max<std::size_t>(1u, kMaxEri4cDeviceDoubles / (2u * stride));
        const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>({
            n_t2,
            static_cast<std::size_t>(max_tier2_blocks),
            mem_cap_blocks}));

        GpuScratchScope q1_scope(ws_impl.scratch_arena, stream);
        double* d_q1_cart =
            q1_scope.alloc<double>(static_cast<std::size_t>(grid) * stride);
        double* d_q1_xform =
            q1_scope.alloc<double>(static_cast<std::size_t>(grid) * stride);
        double* d_q1_vrr = need_vrr
            ? q1_scope.alloc<double>(static_cast<std::size_t>(grid) * 3u * 2401u)
            : nullptr;

        for (std::size_t t0 = 0; t0 < n_t2; t0 += kMaxQ1Launch) {
            const std::size_t sub = std::min(kMaxQ1Launch, n_t2 - t0);
            const unsigned int sub_grid = static_cast<unsigned int>(
                std::min<std::size_t>(sub, static_cast<std::size_t>(grid)));
            eri4c_quarter1_tier2_kernel<<<sub_grid, kEri4cTier2Threads, 0, stream>>>(
                d_q1_tasks + n_t1 + t0, static_cast<int>(sub),
                cache.d_shells.data(), cache.d_shell_pairs.data(),
                cache.d_prim_pairs.data(),
                rsh, prescale, tables_view,
                d_c4_ptr, s_len, nbf, stride,
                d_q1_cart, d_q1_xform, d_q1_vrr, d_T);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    }

    double* d_H_tilde = batch_scope.alloc<double>(m_rows * r_len);
    launch_gpu_dgemm(
        false, false, m_rows, r_len, nbf,
        1.0, d_T, nbf, d_c3_ptr, c3_ldb,
        0.0, d_H_tilde, r_len, stream);

    Eri4cBraBatchMeta* d_metas =
        batch_scope.upload(batch_metas.data(), batch_metas.size());
    return Eri4cQuarter12BatchResult{d_H_tilde, d_metas};
}

}  // namespace

void rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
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
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }

    const std::size_t nbf_bra_sub = basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf = basis.nbf();
    const std::size_t c_k1_elems = checked_mul_size(nbf, nmo_ket1, caller);
    const std::size_t c_k2_elems = checked_mul_size(nbf, nmo_ket2, caller);
    const std::size_t k_rs = checked_mul_size(nmo_ket1, nmo_ket2, caller);
    const std::size_t bra_ao_elems = checked_mul_size(nbf_bra_sub, nbf, caller);
    const std::size_t out_elems = checked_mul_size(bra_ao_elems, k_rs, caller);

    if (c_k1_elems > 0) {
        if (C_ket1_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket1_mo buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C_ket1_or_d, c_k1_elems, "C_ket1_mo", caller);
        }
    }
    if (c_k2_elems > 0) {
        if (C_ket2_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket2_mo buffer");
        }
        if (!io_is_device && (C_ket2_or_d != C_ket1_or_d || c_k2_elems != c_k1_elems)) {
            validate_host_finite(C_ket2_or_d, c_k2_elems, "C_ket2_mo", caller);
        }
    }
    if (out_elems > 0) {
        if (half_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null half_out buffer");
        }
        if (buffers_overlap(half_out_or_d, out_elems, C_ket1_or_d, c_k1_elems) ||
            buffers_overlap(half_out_or_d, out_elems, C_ket2_or_d, c_k2_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": half_out must not alias input MO coefficient buffers");
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(half_out_or_d, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(half_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        general_contract_4c_half_transform_bra_shell_range_gpu(
            ev, bra_sh_begin, bra_sh_end,
            C_ket1_or_d, nmo_ket1, C_ket2_or_d, nmo_ket2,
            half_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = !io_is_device && (eff_cutoff > 0.0);
    auto& cache = ws_impl.basis_cache;
    cache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(),
        want_auto_sb,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const bool use_schwarz = !io_is_device && (eff_cutoff > 0.0) && cache.cached_has_schwarz;
    const auto& sh2bf = basis.shell2bf();
    const std::size_t bf_bra_sub_base = sh2bf[static_cast<std::size_t>(bra_sh_begin)];

    struct ActiveBraPair {
        int pair_idx = 0;
        Eri4cBraBatchMeta meta{};
        double schwarz = 0.0;
        int l_sum = 0;
        int ncart2 = 0;
    };

    std::vector<ActiveBraPair> active_bra;
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& bp = cache.host_shell_pairs[idx];
        const bool i_in = (bp.i >= bra_sh_begin && bp.i < bra_sh_end);
        const bool j_in = (bp.j >= bra_sh_begin && bp.j < bra_sh_end);
        if (!i_in && !j_in) continue;

        const int la = basis.shells()[static_cast<std::size_t>(bp.i)].contr[0].l;
        const int lb = basis.shells()[static_cast<std::size_t>(bp.j)].contr[0].l;
        ActiveBraPair abp{};
        abp.pair_idx = static_cast<int>(idx);
        abp.meta.sh_i = bp.i;
        abp.meta.sh_j = bp.j;
        abp.meta.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
        abp.meta.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
        abp.meta.dim_i = static_cast<int>(basis.shell_size(bp.i));
        abp.meta.dim_j = static_cast<int>(basis.shell_size(bp.j));
        abp.meta.sub_off_i = i_in ? static_cast<int>(
            sh2bf[static_cast<std::size_t>(bp.i)] - bf_bra_sub_base) : -1;
        abp.meta.sub_off_j = j_in ? static_cast<int>(
            sh2bf[static_cast<std::size_t>(bp.j)] - bf_bra_sub_base) : -1;
        abp.schwarz = bp.schwarz_norm;
        abp.l_sum = la + lb;
        abp.ncart2 = gpu_ncart(la) * gpu_ncart(lb);
        active_bra.push_back(abp);
    }
    if (active_bra.empty()) return;

    struct ActiveKetPair {
        int pair_idx = 0;
        int k = 0;
        int l = 0;
        int lc = 0;
        int ld = 0;
        int ncart2 = 0;
        double schwarz = 0.0;
    };
    std::vector<ActiveKetPair> all_ket;
    all_ket.reserve(cache.host_shell_pairs.size());
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& kp = cache.host_shell_pairs[idx];
        const int lc = basis.shells()[static_cast<std::size_t>(kp.i)].contr[0].l;
        const int ld = basis.shells()[static_cast<std::size_t>(kp.j)].contr[0].l;
        ActiveKetPair akp{};
        akp.pair_idx = static_cast<int>(idx);
        akp.k = kp.i;
        akp.l = kp.j;
        akp.lc = lc;
        akp.ld = ld;
        akp.ncart2 = gpu_ncart(lc) * gpu_ncart(ld);
        akp.schwarz = kp.schwarz_norm;
        all_ket.push_back(akp);
    }
    if (all_ket.empty()) return;

    const std::size_t max_rs_for_tile = std::max<std::size_t>(
        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, bra_ao_elems));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket2, 32u), 1u, max_rs_for_tile);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket1, 32u), 1u, std::max<std::size_t>(1u, max_rs_for_tile / s_cap));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_c3_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(nbf * r_cap);
    double* d_c4_sub_buf = outer_scope.alloc<double>(nbf * s_cap);
    double* d_half_tile =
        io_is_device ? nullptr : outer_scope.alloc<double>(bra_ao_elems * r_cap * s_cap);

    std::vector<double> h_half_tile;
    std::vector<Eri4cQuarter1Task> t1_tasks;
    std::vector<Eri4cQuarter1Task> t2_tasks;
    std::vector<Eri4cQuarter1Task> all_tasks;
    std::vector<Eri4cBraBatchMeta> batch_metas;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_cap) {
        const std::size_t r_len = std::min<std::size_t>(r_cap, nmo_ket1 - r0);
        const double* d_c3_ptr = nullptr;
        std::size_t c3_ldb = r_len;
        if (io_is_device) {
            d_c3_ptr = C_ket1_or_d + r0;
            c3_ldb = nmo_ket1;
        } else {
            slice_matrix_cols_to_device_ptr(
                C_ket1_or_d, false, nbf, nmo_ket1, r0, r_len, d_c3_sub_buf, stream);
            d_c3_ptr = d_c3_sub_buf;
        }
        const std::vector<double> b_k1 =
            use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket1_or_d, nmo_ket1, r0, r0 + r_len)
                        : std::vector<double>();

        for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_cap) {
            const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_ket2 - s0);
            const double* d_c4_ptr = nullptr;
            if (io_is_device && s0 == 0 && s_len == nmo_ket2) {
                d_c4_ptr = C_ket2_or_d;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C_ket2_or_d, io_is_device, nbf, nmo_ket2, s0, s_len, d_c4_sub_buf, stream);
                d_c4_ptr = d_c4_sub_buf;
            }
            const std::vector<double> b_k2 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket2_or_d, nmo_ket2, s0, s0 + s_len)
                            : std::vector<double>();

            const std::size_t sub_rs = r_len * s_len;
            const std::size_t tile_elems = bra_ao_elems * sub_rs;
            if (!io_is_device) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_half_tile, 0, tile_elems * sizeof(double), stream));
            }

            const std::size_t max_mb = std::max<std::size_t>(
                784u, kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

            std::size_t b_cur = 0;
            while (b_cur < active_bra.size()) {
                batch_metas.clear();
                t1_tasks.clear();
                t2_tasks.clear();
                int max_t2_ncart4 = 0;
                bool need_vrr = false;
                std::size_t m_b = 0;

                std::size_t b_end = b_cur;
                while (b_end < active_bra.size()) {
                    const ActiveBraPair& abp = active_bra[b_end];
                    const auto pair_sz =
                        static_cast<std::size_t>(abp.meta.dim_i * abp.meta.dim_j);
                    if (b_end > b_cur && m_b + pair_sz > max_mb) break;

                    Eri4cBraBatchMeta meta = abp.meta;
                    meta.ab_base = static_cast<int>(m_b);
                    batch_metas.push_back(meta);

                    for (const ActiveKetPair& akp : all_ket) {
                        if (use_schwarz) {
                            const double fk =
                                b_k1[static_cast<std::size_t>(akp.k)] *
                                    b_k2[static_cast<std::size_t>(akp.l)] +
                                ((akp.k != akp.l)
                                     ? (b_k1[static_cast<std::size_t>(akp.l)] *
                                        b_k2[static_cast<std::size_t>(akp.k)])
                                     : 0.0);
                            if (abp.schwarz * akp.schwarz * abs_ps * fk < eff_cutoff) {
                                continue;
                            }
                        }

                        Eri4cQuarter1Task qt{};
                        qt.bra_pair_idx = abp.pair_idx;
                        qt.ket_pair_idx = akp.pair_idx;
                        qt.ab_base = meta.ab_base;

                        if (abp.l_sum + akp.lc + akp.ld <= 4) {
                            t1_tasks.push_back(qt);
                        } else {
                            t2_tasks.push_back(qt);
                            max_t2_ncart4 = std::max(max_t2_ncart4, abp.ncart2 * akp.ncart2);
                            const int la =
                                basis.shells()[static_cast<std::size_t>(meta.sh_i)].contr[0].l;
                            const int lb =
                                basis.shells()[static_cast<std::size_t>(meta.sh_j)].contr[0].l;
                            if ((la + 1) * (lb + 1) * (akp.lc + 1) * (akp.ld + 1) >
                                kEri4cD0SharedVrrMaxAxis) {
                                need_vrr = true;
                            }
                        }
                    }

                    m_b += pair_sz;
                    ++b_end;
                }

                if (m_b > 0 && (!t1_tasks.empty() || !t2_tasks.empty())) {
                    GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                    const auto q12 = eval_eri4c_quarter12_batch_to_device(
                        ws_impl, batch_scope, cache,
                        t1_tasks, t2_tasks, all_tasks, batch_metas,
                        m_b, max_t2_ncart4, need_vrr,
                        rsh, prescale, tables_view,
                        d_c3_ptr, c3_ldb, r_len, d_c4_ptr, s_len, nbf, max_tier2_blocks);
                    const unsigned int unpack_grid = std::min(
                        static_cast<unsigned int>(batch_metas.size()), max_tier2_blocks);
                    if (io_is_device) {
                        eri4c_half_unpack_kernel<<<unpack_grid, 128u, 0, stream>>>(
                            q12.d_metas, static_cast<int>(batch_metas.size()),
                            q12.d_H_tilde, nbf, r_len, s_len,
                            nmo_ket1, nmo_ket2, r0, s0, half_out_or_d);
                    } else {
                        eri4c_half_unpack_kernel<<<unpack_grid, 128u, 0, stream>>>(
                            q12.d_metas, static_cast<int>(batch_metas.size()),
                            q12.d_H_tilde, nbf, r_len, s_len,
                            r_len, s_len, 0u, 0u, d_half_tile);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }

                b_cur = b_end;
            }

            if (!io_is_device) {
                if (r_len == nmo_ket1 && s_len == nmo_ket2) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        half_out_or_d,
                        d_half_tile,
                        tile_elems * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                } else {
                    h_half_tile.resize(tile_elems);
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        h_half_tile.data(),
                        d_half_tile,
                        tile_elems * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t mn = 0; mn < bra_ao_elems; ++mn) {
                        double* dst_mn = half_out_or_d + mn * k_rs;
                        const double* src_mn = h_half_tile.data() + mn * sub_rs;
                        for (std::size_t r = 0; r < r_len; ++r) {
                            std::copy_n(
                                src_mn + r * s_len,
                                s_len,
                                dst_mn + (r0 + r) * nmo_ket2 + s0);
                        }
                    }
                }
            }
        }
    }
}

void rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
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
    double cutoff,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (p_begin > p_end || p_end > nmo_1) {
        throw std::out_of_range(
            std::string(caller) + ": [p_begin, p_end) out of range [0, nmo_1]");
    }

    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis must match");
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t p_total = p_end - p_begin;
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_1, caller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_2, caller);
    const std::size_t c3_elems = checked_mul_size(nbf, nmo_3, caller);
    const std::size_t c4_elems = checked_mul_size(nbf, nmo_4, caller);

    const std::size_t n34 = checked_mul_size(nmo_3, nmo_4, caller);
    const std::size_t n234 = checked_mul_size(nmo_2, n34, caller);
    const std::size_t out_elems = checked_mul_size(p_total, n234, caller);

    if (c1_elems > 0) {
        if (C1_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C1_mo buffer");
        }
        if (!io_is_device) {
            validate_host_finite(C1_or_d, c1_elems, "C1_mo", caller);
        }
    }
    if (c2_elems > 0) {
        if (C2_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C2_mo buffer");
        }
        if (!io_is_device && (C2_or_d != C1_or_d || c2_elems != c1_elems)) {
            validate_host_finite(C2_or_d, c2_elems, "C2_mo", caller);
        }
    }
    if (c3_elems > 0) {
        if (C3_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C3_mo buffer");
        }
        if (!io_is_device &&
            (C3_or_d != C1_or_d || c3_elems != c1_elems) &&
            (C3_or_d != C2_or_d || c3_elems != c2_elems)) {
            validate_host_finite(C3_or_d, c3_elems, "C3_mo", caller);
        }
    }
    if (c4_elems > 0) {
        if (C4_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C4_mo buffer");
        }
        if (!io_is_device &&
            (C4_or_d != C1_or_d || c4_elems != c1_elems) &&
            (C4_or_d != C2_or_d || c4_elems != c2_elems) &&
            (C4_or_d != C3_or_d || c4_elems != c3_elems)) {
            validate_host_finite(C4_or_d, c4_elems, "C4_mo", caller);
        }
    }

    if (out_elems > 0) {
        if (eri_mo_out_or_d == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null eri_mo_out buffer");
        }
        if (buffers_overlap(eri_mo_out_or_d, out_elems, C1_or_d, c1_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C2_or_d, c2_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C3_or_d, c3_elems) ||
            buffers_overlap(eri_mo_out_or_d, out_elems, C4_or_d, c4_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": eri_mo_out must not alias input MO coefficient buffers");
        }
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(eri_mo_out_or_d, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(eri_mo_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || nbf == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        general_contract_4c_mo_transform_bra_mo_range_gpu(
            ev, p_begin, p_end,
            C1_or_d, nmo_1, C2_or_d, nmo_2, C3_or_d, nmo_3, C4_or_d, nmo_4,
            eri_mo_out_or_d, io_is_device, ws, cutoff);
        return;
    }

    const GpuRshParams rsh = GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = !io_is_device && (eff_cutoff > 0.0);
    auto& cache = ws_impl.basis_cache;
    cache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(),
        want_auto_sb,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    if (cache.host_shell_pairs.empty()) return;

    const bool use_schwarz = !io_is_device && (eff_cutoff > 0.0) && cache.cached_has_schwarz;
    const auto& sh2bf = basis.shell2bf();

    struct PairInfo {
        int pair_idx = 0;
        int sh_i = 0;
        int sh_j = 0;
        int off_i = 0;
        int off_j = 0;
        int dim_i = 0;
        int dim_j = 0;
        int la = 0;
        int lb = 0;
        int ncart2 = 0;
        double schwarz = 0.0;
    };

    std::vector<PairInfo> all_pairs;
    all_pairs.reserve(cache.host_shell_pairs.size());
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const GpuShellPairEntry& sp = cache.host_shell_pairs[idx];
        const int la = basis.shells()[static_cast<std::size_t>(sp.i)].contr[0].l;
        const int lb = basis.shells()[static_cast<std::size_t>(sp.j)].contr[0].l;
        PairInfo pi{};
        pi.pair_idx = static_cast<int>(idx);
        pi.sh_i = sp.i;
        pi.sh_j = sp.j;
        pi.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(sp.i)]);
        pi.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(sp.j)]);
        pi.dim_i = static_cast<int>(basis.shell_size(sp.i));
        pi.dim_j = static_cast<int>(basis.shell_size(sp.j));
        pi.la = la;
        pi.lb = lb;
        pi.ncart2 = gpu_ncart(la) * gpu_ncart(lb);
        pi.schwarz = sp.schwarz_norm;
        all_pairs.push_back(pi);
    }

    const std::vector<double> b_c2 =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C2_or_d, nmo_2, 0, nmo_2)
                    : std::vector<double>();

    const std::size_t max_prs = std::max<std::size_t>(
        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, nbf));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_4, 32u), 1u, max_prs);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_3, 32u), 1u, std::max<std::size_t>(1u, max_prs / s_cap));
    const std::size_t p_cap = std::clamp<std::size_t>(
        p_total, 1u, std::max<std::size_t>(1u, max_prs / (r_cap * s_cap)));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_c1_sub_buf = outer_scope.alloc<double>(nbf * p_cap);
    double* d_c3_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(nbf * r_cap);
    double* d_c4_sub_buf = outer_scope.alloc<double>(nbf * s_cap);
    double* d_V = outer_scope.alloc<double>(p_cap * r_cap * s_cap * nbf);

    std::vector<double> h_out_tile;
    std::vector<double> f_bra(all_pairs.size(), 1.0);
    std::vector<double> f_ket(all_pairs.size(), 1.0);
    std::vector<Eri4cQuarter1Task> t1_tasks;
    std::vector<Eri4cQuarter1Task> t2_tasks;
    std::vector<Eri4cQuarter1Task> all_tasks;
    std::vector<Eri4cBraBatchMeta> batch_metas;

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t p0 = p_begin; p0 < p_end; p0 += p_cap) {
        const std::size_t p_len = std::min<std::size_t>(p_cap, p_end - p0);
        const double* d_c1_ptr = nullptr;
        if (io_is_device && p0 == 0 && p_len == nmo_1) {
            d_c1_ptr = C1_or_d;
        } else {
            slice_matrix_cols_to_device_ptr(
                C1_or_d, io_is_device, nbf, nmo_1, p0, p_len, d_c1_sub_buf, stream);
            d_c1_ptr = d_c1_sub_buf;
        }

        if (use_schwarz) {
            const std::vector<double> b_c1 =
                compute_shell_mo_col_l1_max(basis, C1_or_d, nmo_1, p0, p0 + p_len);
            for (std::size_t idx = 0; idx < all_pairs.size(); ++idx) {
                const PairInfo& bp = all_pairs[idx];
                const auto si = static_cast<std::size_t>(bp.sh_i);
                const auto sj = static_cast<std::size_t>(bp.sh_j);
                f_bra[idx] = b_c1[si] * b_c2[sj] +
                             ((bp.sh_i != bp.sh_j) ? (b_c1[sj] * b_c2[si]) : 0.0);
            }
        }

        for (std::size_t r0 = 0; r0 < nmo_3; r0 += r_cap) {
            const std::size_t r_len = std::min<std::size_t>(r_cap, nmo_3 - r0);
            const double* d_c3_ptr = nullptr;
            std::size_t c3_ldb = r_len;
            if (io_is_device) {
                d_c3_ptr = C3_or_d + r0;
                c3_ldb = nmo_3;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C3_or_d, false, nbf, nmo_3, r0, r_len, d_c3_sub_buf, stream);
                d_c3_ptr = d_c3_sub_buf;
            }
            const std::vector<double> b_c3 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C3_or_d, nmo_3, r0, r0 + r_len)
                            : std::vector<double>();

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += s_cap) {
                const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_4 - s0);
                const double* d_c4_ptr = nullptr;
                if (io_is_device && s0 == 0 && s_len == nmo_4) {
                    d_c4_ptr = C4_or_d;
                } else {
                    slice_matrix_cols_to_device_ptr(
                        C4_or_d, io_is_device, nbf, nmo_4, s0, s_len, d_c4_sub_buf, stream);
                    d_c4_ptr = d_c4_sub_buf;
                }

                double max_ket_prod = 0.0;
                if (use_schwarz) {
                    const std::vector<double> b_c4 =
                        compute_shell_mo_col_l1_max(basis, C4_or_d, nmo_4, s0, s0 + s_len);
                    for (std::size_t idx = 0; idx < all_pairs.size(); ++idx) {
                        const PairInfo& kp = all_pairs[idx];
                        const auto sk = static_cast<std::size_t>(kp.sh_i);
                        const auto sl = static_cast<std::size_t>(kp.sh_j);
                        f_ket[idx] = b_c3[sk] * b_c4[sl] +
                                     ((kp.sh_i != kp.sh_j) ? (b_c3[sl] * b_c4[sk]) : 0.0);
                        max_ket_prod = std::max(max_ket_prod, kp.schwarz * f_ket[idx]);
                    }
                    if (!(max_ket_prod > 0.0)) continue;
                }

                const std::size_t k_rs = r_len * s_len;
                const std::size_t n_prs = p_len * k_rs;
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_V, 0, n_prs * nbf * sizeof(double), stream));

                const std::size_t max_mb = std::max<std::size_t>(
                    784u, kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

                std::size_t b_cur = 0;
                while (b_cur < all_pairs.size()) {
                    batch_metas.clear();
                    t1_tasks.clear();
                    t2_tasks.clear();
                    int max_t2_ncart4 = 0;
                    bool need_vrr = false;
                    std::size_t m_b = 0;

                    std::size_t b_end = b_cur;
                    while (b_end < all_pairs.size()) {
                        const PairInfo& bp = all_pairs[b_end];
                        if (use_schwarz &&
                            bp.schwarz * f_bra[b_end] * max_ket_prod * abs_ps < eff_cutoff) {
                            ++b_end;
                            continue;
                        }

                        const auto pair_sz = static_cast<std::size_t>(bp.dim_i * bp.dim_j);
                        if (!batch_metas.empty() && m_b + pair_sz > max_mb) break;

                        bool any_ket = false;
                        const int ab_base = static_cast<int>(m_b);
                        for (std::size_t k_idx = 0; k_idx < all_pairs.size(); ++k_idx) {
                            const PairInfo& kp = all_pairs[k_idx];
                            if (use_schwarz) {
                                if (bp.schwarz * kp.schwarz * abs_ps *
                                        f_bra[b_end] * f_ket[k_idx] <
                                    eff_cutoff) {
                                    continue;
                                }
                            }
                            any_ket = true;

                            Eri4cQuarter1Task qt{};
                            qt.bra_pair_idx = bp.pair_idx;
                            qt.ket_pair_idx = kp.pair_idx;
                            qt.ab_base = ab_base;

                            if (bp.la + bp.lb + kp.la + kp.lb <= 4) {
                                t1_tasks.push_back(qt);
                            } else {
                                t2_tasks.push_back(qt);
                                max_t2_ncart4 =
                                    std::max(max_t2_ncart4, bp.ncart2 * kp.ncart2);
                                if ((bp.la + 1) * (bp.lb + 1) * (kp.la + 1) * (kp.lb + 1) >
                                    kEri4cD0SharedVrrMaxAxis) {
                                    need_vrr = true;
                                }
                            }
                        }

                        if (any_ket) {
                            Eri4cBraBatchMeta meta{};
                            meta.sh_i = bp.sh_i;
                            meta.sh_j = bp.sh_j;
                            meta.off_i = bp.off_i;
                            meta.off_j = bp.off_j;
                            meta.dim_i = bp.dim_i;
                            meta.dim_j = bp.dim_j;
                            meta.ab_base = ab_base;
                            batch_metas.push_back(meta);
                            m_b += pair_sz;
                        }
                        ++b_end;
                    }

                    if (m_b > 0 && (!t1_tasks.empty() || !t2_tasks.empty())) {
                        GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                        const auto q12 = eval_eri4c_quarter12_batch_to_device(
                            ws_impl, batch_scope, cache,
                            t1_tasks, t2_tasks, all_tasks, batch_metas,
                            m_b, max_t2_ncart4, need_vrr,
                            rsh, prescale, tables_view,
                            d_c3_ptr, c3_ldb, r_len, d_c4_ptr, s_len, nbf, max_tier2_blocks);
                        const unsigned int s3_grid = static_cast<unsigned int>(
                            std::min<std::size_t>(
                                batch_metas.size(), static_cast<std::size_t>(max_tier2_blocks)));
                        eri4c_stage3_bra_accum_kernel<<<s3_grid, 128u, 0, stream>>>(
                            q12.d_metas, static_cast<int>(batch_metas.size()),
                            q12.d_H_tilde, d_c1_ptr,
                            p_len, r_len, s_len, nbf, d_V);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    b_cur = b_end;
                }

                const std::size_t q_cap = std::clamp<std::size_t>(
                    nmo_2, 1u,
                    std::max<std::size_t>(
                        1u, kMaxMoStageDoubles / std::max<std::size_t>(1u, n_prs)));

                for (std::size_t q0 = 0; q0 < nmo_2; q0 += q_cap) {
                    GpuScratchScope q_scope(ws_impl.scratch_arena, stream);
                    const std::size_t q_len = std::min<std::size_t>(q_cap, nmo_2 - q0);
                    const double* d_c2_ptr = nullptr;
                    std::size_t c2_ldb = q_len;
                    if (io_is_device) {
                        d_c2_ptr = C2_or_d + q0;
                        c2_ldb = nmo_2;
                    } else {
                        double* d_c2_sub = q_scope.alloc<double>(nbf * q_len);
                        slice_matrix_cols_to_device_ptr(
                            C2_or_d, false, nbf, nmo_2, q0, q_len, d_c2_sub, stream);
                        d_c2_ptr = d_c2_sub;
                    }

                    const std::size_t tile_elems = n_prs * q_len;
                    double* d_W = q_scope.alloc<double>(tile_elems);
                    launch_gpu_dgemm(
                        false, false, n_prs, q_len, nbf,
                        1.0, d_V, nbf, d_c2_ptr, c2_ldb,
                        0.0, d_W, q_len, stream);

                    constexpr unsigned int kPermThreads = 256u;
                    const unsigned int perm_grid = static_cast<unsigned int>(
                        (tile_elems + kPermThreads - 1u) / kPermThreads);
                    if (io_is_device) {
                        eri4c_stage4_permute_kernel<<<
                            perm_grid, kPermThreads, 0, stream>>>(
                            d_W, p_len, q_len, r_len, s_len,
                            nmo_2, nmo_3, nmo_4,
                            p0 - p_begin, q0, r0, s0,
                            eri_mo_out_or_d);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    } else {
                        double* d_out_tile = q_scope.alloc<double>(tile_elems);
                        eri4c_stage4_permute_kernel<<<
                            perm_grid, kPermThreads, 0, stream>>>(
                            d_W, p_len, q_len, r_len, s_len,
                            q_len, r_len, s_len,
                            0u, 0u, 0u, 0u,
                            d_out_tile);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        if (p0 == p_begin && p_len == p_total &&
                            q0 == 0 && q_len == nmo_2 &&
                            r0 == 0 && r_len == nmo_3 &&
                            s0 == 0 && s_len == nmo_4) {
                            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                                eri_mo_out_or_d,
                                d_out_tile,
                                tile_elems * sizeof(double),
                                cudaMemcpyDeviceToHost,
                                stream));
                            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                        } else {
                            h_out_tile.resize(tile_elems);
                            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                                h_out_tile.data(),
                                d_out_tile,
                                tile_elems * sizeof(double),
                                cudaMemcpyDeviceToHost,
                                stream));
                            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                            for (std::size_t p_rel = 0; p_rel < p_len; ++p_rel) {
                                const std::size_t p_dst = (p0 - p_begin) + p_rel;
                                for (std::size_t q_rel = 0; q_rel < q_len; ++q_rel) {
                                    double* dst_pq =
                                        eri_mo_out_or_d + (p_dst * nmo_2 + (q0 + q_rel)) * n34;
                                    const double* src_pq =
                                        h_out_tile.data() + (p_rel * q_len + q_rel) * k_rs;
                                    for (std::size_t r_rel = 0; r_rel < r_len; ++r_rel) {
                                        std::copy_n(
                                            src_pq + r_rel * s_len,
                                            s_len,
                                            dst_pq + (r0 + r_rel) * nmo_4 + s0);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace detail

void contract_4c_half_transform_bra_shell_range(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
        ev, bra_sh_begin, bra_sh_end,
        C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
        half_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_half_transform_bra_shell_range");
}

void contract_4c_half_transform(
    const Evaluator& ev,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_half_transform_bra_shell_range_gpu(
        ev, 0, ev.bra_basis().nshells(),
        C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
        half_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_half_transform");
}

void contract_4c_mo_transform_bra_mo_range(
    const Evaluator& ev,
    std::size_t p_begin,
    std::size_t p_end,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
        ev, p_begin, p_end,
        C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
        eri_mo_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_mo_transform_bra_mo_range");
}

void contract_4c_mo_transform(
    const Evaluator& ev,
    const double* C1_mo,
    std::size_t nmo_1,
    const double* C2_mo,
    std::size_t nmo_2,
    const double* C3_mo,
    std::size_t nmo_3,
    const double* C4_mo,
    std::size_t nmo_4,
    double* eri_mo_out,
    Workspace& ws,
    double cutoff)
{
    detail::rys_or_general_contract_4c_mo_transform_bra_mo_range_gpu(
        ev, 0u, nmo_1,
        C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
        eri_mo_out, /*io_is_device=*/false, ws, cutoff,
        "libaoint::gpu::contract_4c_mo_transform");
}

}  // namespace libaoint::gpu
