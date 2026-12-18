// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "eri4c_mo_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

inline constexpr int kEri4cTier2Threads = 256;
inline constexpr int kEri4cD0SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr int kEri4cD1SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr int kEri4cD2SharedVrrMaxAxis = 1715;  // 7^3 * 5 = 1715 (all l <= 4)

inline constexpr std::size_t kMaxEri4cDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB
inline constexpr std::size_t kMaxMoStageDoubles = 8u * 1024u * 1024u;       // 64 MB

std::size_t checked_mul_4c(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool host_buffers_overlap_4c(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_finite_host_buffer_4c(
    const double* buf,
    std::size_t len,
    const char* name,
    const char* caller)
{
    for (std::size_t i = 0; i < len; ++i) {
        if (!std::isfinite(buf[i])) {
            throw std::invalid_argument(
                std::string(caller) + ": " + name + " contains non-finite values");
        }
    }
}

double sq_dist_arr3_4c(
    const std::array<double, 3>& a,
    const std::array<double, 3>& b) noexcept
{
    const double dx = a[0] - b[0];
    const double dy = a[1] - b[1];
    const double dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

double max_ln_coeff_shell_4c(const Shell& s) noexcept
{
    double best = std::numeric_limits<double>::lowest();
    for (const double v : s.max_ln_coeff) {
        best = std::max(best, v);
    }
    return best;
}

double estimate_pair_ln_scr_4c_host(
    const Shell& s1,
    const Shell& s2,
    ScreeningMethod method)
{
    if (method == ScreeningMethod::Invalid) {
        return std::numeric_limits<double>::infinity();
    }
    const double ab2 = sq_dist_arr3_4c(s1.O, s2.O);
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
        return max_ln_coeff_shell_4c(s1) + max_ln_coeff_shell_4c(s2);
    }
    return ShellPair::max_ln_scr_estimate(s1, s2, ab2, /*conservative=*/false);
}

constexpr bool pass_ln_pair_4c_host(double bra_est, double ket_est, double ln_cut) noexcept
{
    return bra_est >= ln_cut && ket_est >= ln_cut && (bra_est + ket_est > ln_cut);
}

std::vector<double> compute_shell_col_l1_max_4c(
    const BasisContext& basis,
    const double* C_mo,
    std::size_t row_stride,
    std::size_t col_begin,
    std::size_t col_end)
{
    const int nsh = basis.nshells();
    const auto& sh2bf = basis.shell2bf();
    std::vector<double> bounds(static_cast<std::size_t>(nsh), 0.0);
    if (col_end <= col_begin || C_mo == nullptr) return bounds;

    for (int s = 0; s < nsh; ++s) {
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(s)];
        const std::size_t sz = basis.shell_size(s);
        double max_col_l1 = 0.0;
        for (std::size_t p = col_begin; p < col_end; ++p) {
            double l1 = 0.0;
            for (std::size_t a = 0; a < sz; ++a) {
                l1 += std::abs(C_mo[(bf0 + a) * row_stride + p]);
            }
            if (l1 > max_col_l1) max_col_l1 = l1;
        }
        bounds[static_cast<std::size_t>(s)] = max_col_l1;
    }
    return bounds;
}

// ---------------------------------------------------------------------------
// Block-cooperative 4-axis `xl_cartesian` -> `GpuAxisMode` transformation
// with `prescale` (`256` threads per block).
// ---------------------------------------------------------------------------
__device__ void block_transform_4c_single_axis_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);
    const int total_out = outer * dim_out * inner;

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kEri4cTier2Threads) {
            const int tmp = idx / inner;
            const int c = tmp % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kEri4cTier2Threads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;

        const double* s_blk = src + o * dim_in * inner + in;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner], sum);
        }
        dst[idx] = scale * sum;
    }
}

__device__ const double* block_transform_4c_4axis_scaled_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4] = {
        gpu_ncart(la),
        gpu_ncart(lb),
        gpu_ncart(lc),
        gpu_ncart(ld),
    };

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        block_transform_4c_single_axis_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2] * dims[3];
        for (int idx = static_cast<int>(threadIdx.x); idx < tot; idx += kEri4cTier2Threads) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// ---------------------------------------------------------------------------
// `compute4c_block` Tier-1 kernels (`0 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ void eri4c_block_d0_tier1_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart_buf[81];
    double xform_buf[81];
    double vrr_buf[3 * 16];
    evaluate_4c_block_d0_serial_device(
        tasks[tid],
        bra_shells, bra_pairs, bra_prim_pairs,
        ket_shells, ket_pairs, ket_prim_pairs,
        rsh, prescale, tables, n2, n3, n4,
        cart_buf, xform_buf, vrr_buf, d_out);
}

__global__ void eri4c_block_d1_tier1_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `la + lb + lc + ld <= 2`: `ncart4 <= 9`, `prod_ext <= 24`
    double cart_buf[9 * 9];
    double xform_buf[9];
    double vrr_buf[3 * 24];
    evaluate_4c_block_d1_serial_device(
        tasks[tid],
        bra_shells, bra_pairs, bra_prim_pairs,
        ket_shells, ket_pairs, ket_prim_pairs,
        rsh, prescale, tables, n2, n3, n4, chunk_vol,
        cart_buf, xform_buf, vrr_buf, d_out);
}

__global__ void eri4c_block_d2_tier1_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    // `la + lb + lc + ld <= 1`: `ncart4 <= 3`, `prod_ext <= 54`
    double cart_buf[45 * 3];
    double xform_buf[3];
    double vrr_buf[3 * 54];
    evaluate_4c_block_d2_serial_device(
        tasks[tid],
        bra_shells, bra_pairs, bra_prim_pairs,
        ket_shells, ket_pairs, ket_prim_pairs,
        rsh, prescale, tables, n2, n3, n4, chunk_vol,
        cart_buf, xform_buf, vrr_buf, d_out);
}

// ---------------------------------------------------------------------------
// `compute4c_block` Tier-2 kernels (`256` threads/block, static shared < 48 KB)
// ---------------------------------------------------------------------------
// Static shared memory: `32,760 + 9,408 + 420 = 42,588 B` (`41.59 KB < 48 KB`).
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d0_tier2_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ d_out)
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
        const Eri4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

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

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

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

        const double* eri_out = block_transform_4c_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, cart_buf, xform_buf);

        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_elem_d0_device(task, a, b, c, d, eri_out[idx], n2, n3, n4, d_out);
        }
        __syncthreads();
    }
}

// Static shared memory (`l <= 5`, `ncart(5) == 21`, `nAB, nCD <= 441`):
//   `3 * 1365 * 8 + 6 * 441 * 2 + 6 * 441 * 1 + 420 = 41,118 B` (`40.15 KB < 48 KB`).
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d1_tier2_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * kEri4cD1SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[441];
    __shared__ std::uint16_t s_bra_y[441];
    __shared__ std::uint16_t s_bra_z[441];
    __shared__ std::uint16_t s_ket_x[441];
    __shared__ std::uint16_t s_ket_y[441];
    __shared__ std::uint16_t s_ket_z[441];
    __shared__ std::uint8_t s_bra_pwx[441];
    __shared__ std::uint8_t s_bra_pwy[441];
    __shared__ std::uint8_t s_bra_pwz[441];
    __shared__ std::uint8_t s_ket_pwx[441];
    __shared__ std::uint8_t s_ket_pwy[441];
    __shared__ std::uint8_t s_ket_pwz[441];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 9u * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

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
        const int nroots = (la + lb + lc + ld + 1) / 2 + 1;

        const int ea = la + 1;
        const int eb = lb + 1;
        const int ec = lc + 1;
        const int ed = ld;
        const int s_b = ea + 1;
        const int s_c = (eb + 1) * s_b;
        const int s_d = (ec + 1) * s_c;
        const int prod_ext = (ed + 1) * s_d;
        const int step[3] = {1, s_b, s_c};

        // Max `prod_ext` for `l <= 5`: `7 * 7 * 7 * 6 == 2058`.
        double* vrr_base = (prod_ext <= kEri4cD1SharedVrrMaxAxis)
            ? s_vrr
            : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
        double* Ix = vrr_base;
        double* Iy = vrr_base + prod_ext;
        double* Iz = vrr_base + 2 * prod_ext;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
            s_bra_pwx[ab] = static_cast<std::uint8_t>((cb.lx << 4) | ca.lx);
            s_bra_pwy[ab] = static_cast<std::uint8_t>((cb.ly << 4) | ca.ly);
            s_bra_pwz[ab] = static_cast<std::uint8_t>((cb.lz << 4) | ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
            s_ket_pwx[cd] = static_cast<std::uint8_t>(cc.lx);
            s_ket_pwy[cd] = static_cast<std::uint8_t>(cc.ly);
            s_ket_pwz[cd] = static_cast<std::uint8_t>(cc.lz);
        }
        for (int u = 0; u < 9; ++u) {
            double* blk = cart_buf + static_cast<std::size_t>(u) * block_cart_stride;
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
                blk[idx] = 0.0;
            }
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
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
                            ea, eb, ec, ed, seed,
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
                        const int ex_idx =
                            static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab]);
                        const int ey_idx =
                            static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab]);
                        const int ez_idx =
                            static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab]);

                        const std::uint8_t bx = s_bra_pwx[ab];
                        const std::uint8_t by = s_bra_pwy[ab];
                        const std::uint8_t bz = s_bra_pwz[ab];
                        const int pw_x[3] = {
                            static_cast<int>(bx & 0x0Fu),
                            static_cast<int>(bx >> 4),
                            static_cast<int>(s_ket_pwx[cd]),
                        };
                        const int pw_y[3] = {
                            static_cast<int>(by & 0x0Fu),
                            static_cast<int>(by >> 4),
                            static_cast<int>(s_ket_pwy[cd]),
                        };
                        const int pw_z[3] = {
                            static_cast<int>(bz & 0x0Fu),
                            static_cast<int>(bz >> 4),
                            static_cast<int>(s_ket_pwz[cd]),
                        };

                        const double ix0 = Ix[ex_idx];
                        const double iy0 = Iy[ey_idx];
                        const double iz0 = Iz[ez_idx];
                        double dx[3], dy[3], dz[3];
                        eval_4c_1d_kept3_d1_device(Ix, ex_idx, step, pw_x, two_a, dx);
                        eval_4c_1d_kept3_d1_device(Iy, ey_idx, step, pw_y, two_a, dy);
                        eval_4c_1d_kept3_d1_device(Iz, ez_idx, step, pw_z, two_a, dz);

                        const double yz = iy0 * iz0;
                        const double xz = ix0 * iz0;
                        const double xy = ix0 * iy0;
                        for (int pos = 0; pos < 3; ++pos) {
                            cart_buf[static_cast<std::size_t>(3 * pos + 0) * block_cart_stride + idx] +=
                                dx[pos] * yz;
                            cart_buf[static_cast<std::size_t>(3 * pos + 1) * block_cart_stride + idx] +=
                                dy[pos] * xz;
                            cart_buf[static_cast<std::size_t>(3 * pos + 2) * block_cart_stride + idx] +=
                                dz[pos] * xy;
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
        const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
        const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
        const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        for (int u = 0; u < 9; ++u) {
            double* blk = cart_buf + static_cast<std::size_t>(u) * block_cart_stride;
            const double* res = block_transform_4c_4axis_scaled_device(
                la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
            if (res != blk) {
                for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
                    blk[idx] = res[idx];
                }
                __syncthreads();
            }
        }

        const int stride_i = static_cast<int>(block_cart_stride);
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_elem_d1_device(
                task, a, b, c, d, idx, stride_i, cart_buf,
                n2, n3, n4, chunk_vol, d_out);
        }
        __syncthreads();
    }
}

// Static shared memory (`l <= 4`, `ncart(4) == 15`, `nAB, nCD <= 225`, `prod_ext <= 1715`):
//   `3 * 1715 * 8 + 6 * 225 * 2 + 6 * 225 * 1 + 420 = 45,630 B` (`44.56 KB < 48 KB`).
__global__ __launch_bounds__(kEri4cTier2Threads) void eri4c_block_d2_tier2_kernel(
    const Eri4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prim_pairs,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t chunk_vol,
    std::size_t block_cart_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_vrr[3 * kEri4cD2SharedVrrMaxAxis];
    __shared__ std::uint16_t s_bra_x[225];
    __shared__ std::uint16_t s_bra_y[225];
    __shared__ std::uint16_t s_bra_z[225];
    __shared__ std::uint16_t s_ket_x[225];
    __shared__ std::uint16_t s_ket_y[225];
    __shared__ std::uint16_t s_ket_z[225];
    __shared__ std::uint8_t s_bra_pwx[225];
    __shared__ std::uint8_t s_bra_pwy[225];
    __shared__ std::uint8_t s_bra_pwz[225];
    __shared__ std::uint8_t s_ket_pwx[225];
    __shared__ std::uint8_t s_ket_pwy[225];
    __shared__ std::uint8_t s_ket_pwz[225];
    __shared__ double s_t2[2 * kGpuRysNMax];
    __shared__ double s_prefW[2 * kGpuRysNMax];
    __shared__ int s_total_roots;

    double* cart_buf =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * 45u * block_cart_stride;
    double* xform_buf =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Eri4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData si = bra_shells[bp_entry.i];
        const GpuShellData sj = bra_shells[bp_entry.j];
        const GpuShellData sk = ket_shells[kp_entry.i];
        const GpuShellData sl = ket_shells[kp_entry.j];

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
        const int nroots = (la + lb + lc + ld + 2) / 2 + 1;

        const int ea = la + 2;
        const int eb = lb + 2;
        const int ec = lc + 2;
        const int ed = ld;
        const int s_b = ea + 1;
        const int s_c = (eb + 1) * s_b;
        const int s_d = (ec + 1) * s_c;
        const int prod_ext = (ed + 1) * s_d;
        const int step[3] = {1, s_b, s_c};

        double* Ix = s_vrr;
        double* Iy = s_vrr + prod_ext;
        double* Iz = s_vrr + 2 * prod_ext;

        for (int ab = static_cast<int>(threadIdx.x); ab < nAB; ab += kEri4cTier2Threads) {
            const GpuCcaComp ca = gpu_cca_component(la, ab / nb);
            const GpuCcaComp cb = gpu_cca_component(lb, ab % nb);
            s_bra_x[ab] = static_cast<std::uint16_t>(cb.lx * s_b + ca.lx);
            s_bra_y[ab] = static_cast<std::uint16_t>(cb.ly * s_b + ca.ly);
            s_bra_z[ab] = static_cast<std::uint16_t>(cb.lz * s_b + ca.lz);
            s_bra_pwx[ab] = static_cast<std::uint8_t>((cb.lx << 4) | ca.lx);
            s_bra_pwy[ab] = static_cast<std::uint8_t>((cb.ly << 4) | ca.ly);
            s_bra_pwz[ab] = static_cast<std::uint8_t>((cb.lz << 4) | ca.lz);
        }
        for (int cd = static_cast<int>(threadIdx.x); cd < nCD; cd += kEri4cTier2Threads) {
            const GpuCcaComp cc = gpu_cca_component(lc, cd / nd);
            const GpuCcaComp cdv = gpu_cca_component(ld, cd % nd);
            s_ket_x[cd] = static_cast<std::uint16_t>(cdv.lx * s_d + cc.lx * s_c);
            s_ket_y[cd] = static_cast<std::uint16_t>(cdv.ly * s_d + cc.ly * s_c);
            s_ket_z[cd] = static_cast<std::uint16_t>(cdv.lz * s_d + cc.lz * s_c);
            s_ket_pwx[cd] = static_cast<std::uint8_t>(cc.lx);
            s_ket_pwy[cd] = static_cast<std::uint8_t>(cc.ly);
            s_ket_pwz[cd] = static_cast<std::uint8_t>(cc.lz);
        }
        for (int k_tri = 0; k_tri < 45; ++k_tri) {
            double* blk = cart_buf + static_cast<std::size_t>(k_tri) * block_cart_stride;
            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kEri4cTier2Threads) {
                blk[idx] = 0.0;
            }
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = bra_prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = ket_prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[3] = {bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a};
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
                            ea, eb, ec, ed, seed,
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
                        const int ex_idx =
                            static_cast<int>(s_ket_x[cd]) + static_cast<int>(s_bra_x[ab]);
                        const int ey_idx =
                            static_cast<int>(s_ket_y[cd]) + static_cast<int>(s_bra_y[ab]);
                        const int ez_idx =
                            static_cast<int>(s_ket_z[cd]) + static_cast<int>(s_bra_z[ab]);

                        const std::uint8_t bx = s_bra_pwx[ab];
                        const std::uint8_t by = s_bra_pwy[ab];
                        const std::uint8_t bz = s_bra_pwz[ab];
                        const int pw_x[3] = {
                            static_cast<int>(bx & 0x0Fu),
                            static_cast<int>(bx >> 4),
                            static_cast<int>(s_ket_pwx[cd]),
                        };
                        const int pw_y[3] = {
                            static_cast<int>(by & 0x0Fu),
                            static_cast<int>(by >> 4),
                            static_cast<int>(s_ket_pwy[cd]),
                        };
                        const int pw_z[3] = {
                            static_cast<int>(bz & 0x0Fu),
                            static_cast<int>(bz >> 4),
                            static_cast<int>(s_ket_pwz[cd]),
                        };

                        const double ix0 = Ix[ex_idx];
                        const double iy0 = Iy[ey_idx];
                        const double iz0 = Iz[ez_idx];
                        double d1x[3], d1y[3], d1z[3];
                        double d2x[3][3], d2y[3][3], d2z[3][3];
                        eval_4c_1d_kept3_d1_d2_device(Ix, ex_idx, step, pw_x, two_a, d1x, d2x);
                        eval_4c_1d_kept3_d1_d2_device(Iy, ey_idx, step, pw_y, two_a, d1y, d2y);
                        eval_4c_1d_kept3_d1_d2_device(Iz, ez_idx, step, pw_z, two_a, d1z, d2z);

                        const double yz = iy0 * iz0;
                        const double xz = ix0 * iz0;
                        const double xy = ix0 * iy0;

                        int k_tri = 0;
                        for (int u = 0; u < 9; ++u) {
                            const int c1 = u / 3;
                            const int ax1 = u % 3;
                            for (int v = u; v < 9; ++v, ++k_tri) {
                                const int c2 = v / 3;
                                const int ax2 = v % 3;
                                double val = 0.0;
                                if (ax1 == ax2) {
                                    if (ax1 == 0) {
                                        val = d2x[c1][c2] * yz;
                                    } else if (ax1 == 1) {
                                        val = d2y[c1][c2] * xz;
                                    } else {
                                        val = d2z[c1][c2] * xy;
                                    }
                                } else if (ax1 == 0 && ax2 == 1) {
                                    val = (d1x[c1] * d1y[c2]) * iz0;
                                } else if (ax1 == 1 && ax2 == 0) {
                                    val = (d1y[c1] * d1x[c2]) * iz0;
                                } else if (ax1 == 0 && ax2 == 2) {
                                    val = (d1x[c1] * d1z[c2]) * iy0;
                                } else if (ax1 == 2 && ax2 == 0) {
                                    val = (d1z[c1] * d1x[c2]) * iy0;
                                } else if (ax1 == 1 && ax2 == 2) {
                                    val = (d1y[c1] * d1z[c2]) * ix0;
                                } else {
                                    val = (d1z[c1] * d1y[c2]) * ix0;
                                }
                                cart_buf[static_cast<std::size_t>(k_tri) * block_cart_stride + idx] +=
                                    val;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const GpuAxisMode ma = static_cast<GpuAxisMode>(si.axis_mode);
        const GpuAxisMode mb = static_cast<GpuAxisMode>(sj.axis_mode);
        const GpuAxisMode mc = static_cast<GpuAxisMode>(sk.axis_mode);
        const GpuAxisMode md = static_cast<GpuAxisMode>(sl.axis_mode);
        const int d0 = si.dim_out;
        const int d1 = sj.dim_out;
        const int d2 = sk.dim_out;
        const int d3 = sl.dim_out;
        const int d23 = d2 * d3;
        const int d123 = d1 * d23;
        const int nout4 = d0 * d123;

        for (int k_tri = 0; k_tri < 45; ++k_tri) {
            double* blk = cart_buf + static_cast<std::size_t>(k_tri) * block_cart_stride;
            const double* res = block_transform_4c_4axis_scaled_device(
                la, lb, lc, ld, ma, mb, mc, md, prescale, *tables.fused_xform, blk, xform_buf);
            if (res != blk) {
                for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
                    blk[idx] = res[idx];
                }
                __syncthreads();
            }
        }

        const int stride_i = static_cast<int>(block_cart_stride);
        for (int idx = static_cast<int>(threadIdx.x); idx < nout4; idx += kEri4cTier2Threads) {
            const int a = idx / d123;
            const int rem1 = idx % d123;
            const int b = rem1 / d23;
            const int rem2 = rem1 % d23;
            const int c = rem2 / d3;
            const int d = rem2 % d3;
            scatter_4c_elem_d2_device(
                task, a, b, c, d, idx, stride_i, cart_buf,
                n2, n3, n4, chunk_vol, d_out);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4-stage `O(N^5)` AO -> MO pipeline CUDA kernels
// ---------------------------------------------------------------------------

// Stage 1a: Tier-1 quarter-1 kernel (`la + lb + lc + ld <= 4`, `0 KB` shared)
__global__ void eri4c_quarter1_tier1_kernel(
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

        const double* eri_out = block_transform_4c_4axis_scaled_device(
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

// Stage 2 & Stage 4: 64x64 register-blocked FP64 GEMM (`C = A * B`,
// `A [M, K]`, `B [K, N]`, `C [M, N]`, `16x16` threads, `16.25 KB < 48 KB` shared).
__global__ __launch_bounds__(256) void eri4c_gemm_nn_kernel(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const double* __restrict__ A,
    const double* __restrict__ B,
    double* __restrict__ C)
{
    __shared__ double sA[16][65];
    __shared__ double sB[16][65];

    const int tx = static_cast<int>(threadIdx.x);  // 0..15
    const int ty = static_cast<int>(threadIdx.y);  // 0..15
    const int tid = ty * 16 + tx;                  // 0..255

    const std::size_t block_r = static_cast<std::size_t>(blockIdx.y) * 64u;
    const std::size_t block_c = static_cast<std::size_t>(blockIdx.x) * 64u;

    double acc[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0;
        }
    }

    for (std::size_t k0 = 0; k0 < K; k0 += 16u) {
        for (int step = 0; step < 4; ++step) {
            const int idx = tid + step * 256;
            const int r_loc = idx / 16;   // 0..63
            const int k_loc = idx % 16;   // 0..15
            const std::size_t gr = block_r + static_cast<std::size_t>(r_loc);
            const std::size_t gk = k0 + static_cast<std::size_t>(k_loc);
            sA[k_loc][r_loc] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0;

            const int b_k = idx / 64;     // 0..15
            const int b_c = idx % 64;     // 0..63
            const std::size_t gbk = k0 + static_cast<std::size_t>(b_k);
            const std::size_t gbc = block_c + static_cast<std::size_t>(b_c);
            sB[b_k][b_c] = (gbk < K && gbc < N) ? B[gbk * N + gbc] : 0.0;
        }
        __syncthreads();

        for (int kk = 0; kk < 16; ++kk) {
            const double a0 = sA[kk][ty * 4 + 0];
            const double a1 = sA[kk][ty * 4 + 1];
            const double a2 = sA[kk][ty * 4 + 2];
            const double a3 = sA[kk][ty * 4 + 3];
            const double b0 = sB[kk][tx * 4 + 0];
            const double b1 = sB[kk][tx * 4 + 1];
            const double b2 = sB[kk][tx * 4 + 2];
            const double b3 = sB[kk][tx * 4 + 3];

            acc[0][0] = std::fma(a0, b0, acc[0][0]);
            acc[0][1] = std::fma(a0, b1, acc[0][1]);
            acc[0][2] = std::fma(a0, b2, acc[0][2]);
            acc[0][3] = std::fma(a0, b3, acc[0][3]);

            acc[1][0] = std::fma(a1, b0, acc[1][0]);
            acc[1][1] = std::fma(a1, b1, acc[1][1]);
            acc[1][2] = std::fma(a1, b2, acc[1][2]);
            acc[1][3] = std::fma(a1, b3, acc[1][3]);

            acc[2][0] = std::fma(a2, b0, acc[2][0]);
            acc[2][1] = std::fma(a2, b1, acc[2][1]);
            acc[2][2] = std::fma(a2, b2, acc[2][2]);
            acc[2][3] = std::fma(a2, b3, acc[2][3]);

            acc[3][0] = std::fma(a3, b0, acc[3][0]);
            acc[3][1] = std::fma(a3, b1, acc[3][1]);
            acc[3][2] = std::fma(a3, b2, acc[3][2]);
            acc[3][3] = std::fma(a3, b3, acc[3][3]);
        }
        __syncthreads();
    }

    for (int i = 0; i < 4; ++i) {
        const std::size_t gr = block_r + static_cast<std::size_t>(ty * 4 + i);
        if (gr >= M) continue;
        for (int j = 0; j < 4; ++j) {
            const std::size_t gc = block_c + static_cast<std::size_t>(tx * 4 + j);
            if (gc < N) {
                C[gr * N + gc] = acc[i][j];
            }
        }
    }
}

void launch_eri4c_gemm_nn(
    std::size_t M,
    std::size_t N,
    std::size_t K,
    const double* d_A,
    const double* d_B,
    double* d_C,
    cudaStream_t stream)
{
    if (M == 0 || N == 0) return;
    if (K == 0) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_C, 0, M * N * sizeof(double), stream));
        return;
    }
    const dim3 threads(16u, 16u, 1u);
    const dim3 grid(
        static_cast<unsigned int>((N + 63u) / 64u),
        static_cast<unsigned int>((M + 63u) / 64u),
        1u);
    eri4c_gemm_nn_kernel<<<grid, threads, 0, stream>>>(M, N, K, d_A, d_B, d_C);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

// Half-transform unpack kernel: scatters `H_tilde[(ab * s_len + s) * r_len + r]`
// into `d_half_tile[((sub_mu * nbf + nu) * r_len + r) * s_len + s]`.
__global__ void eri4c_half_unpack_kernel(
    const Eri4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ H_tilde,
    std::size_t nbf,
    std::size_t r_len,
    std::size_t s_len,
    double* __restrict__ d_half_tile)
{
    const std::size_t k_rs = r_len * s_len;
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
            const int a = ab_loc / meta.dim_j;
            const int b = ab_loc % meta.dim_j;

            const double val = H_tilde[
                (static_cast<std::size_t>(meta.ab_base + ab_loc) * s_len + s) * r_len + r];

            if (meta.sub_off_i >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_i + a);
                const auto col = static_cast<std::size_t>(meta.off_j + b);
                d_half_tile[(row * nbf + col) * k_rs + rs] = val;
            }
            if (meta.sh_i != meta.sh_j && meta.sub_off_j >= 0) {
                const auto row = static_cast<std::size_t>(meta.sub_off_j + b);
                const auto col = static_cast<std::size_t>(meta.off_i + a);
                d_half_tile[(row * nbf + col) * k_rs + rs] = val;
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
// `d_out_tile[(p * q_len + q) * k_rs + rs]`.
__global__ void eri4c_stage4_permute_kernel(
    const double* __restrict__ W_in,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t k_rs,
    double* __restrict__ d_out_tile)
{
    const std::size_t total = p_len * q_len * k_rs;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const std::size_t rs = idx % k_rs;
    const std::size_t pq = idx / k_rs;
    const std::size_t q = pq % q_len;
    const std::size_t p = pq / q_len;
    d_out_tile[idx] = W_in[(p * k_rs + rs) * q_len + q];
}

// ---------------------------------------------------------------------------
// CPU fallback helpers (`ws.fallback_policy() == FallbackPolicy::cpu_fallback`)
// ---------------------------------------------------------------------------
void compute4c_block_cpu_fallback(
    const Evaluator& ev,
    int s1_begin, int s1_end,
    int s2_begin, int s2_end,
    int s3_begin, int s3_end,
    int s4_begin, int s4_end,
    std::size_t n2, std::size_t n3, std::size_t n4,
    std::size_t vol, std::size_t nsets,
    double* out,
    ::libaoint::Workspace& cpu_ws,
    double cutoff)
{
    std::fill_n(out, nsets * vol, 0.0);
    const BasisContext& b_ctx = ev.bra_basis();
    const BasisContext& k_ctx = ev.ket_basis();
    const auto& b_sh2bf = b_ctx.shell2bf();
    const auto& k_sh2bf = k_ctx.shell2bf();
    const std::size_t bf1_base = b_sh2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = b_sh2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = k_sh2bf[static_cast<std::size_t>(s3_begin)];
    const std::size_t bf4_base = k_sh2bf[static_cast<std::size_t>(s4_begin)];

    std::vector<double> tile(ev.max_buffer_size(), 0.0);
    for (int i1 = s1_begin; i1 < s1_end; ++i1) {
        const std::size_t sz1 = b_ctx.shell_size(i1);
        const std::size_t r1 = b_sh2bf[static_cast<std::size_t>(i1)] - bf1_base;
        for (int i2 = s2_begin; i2 < s2_end; ++i2) {
            const std::size_t sz2 = b_ctx.shell_size(i2);
            const std::size_t r2 = b_sh2bf[static_cast<std::size_t>(i2)] - bf2_base;
            for (int i3 = s3_begin; i3 < s3_end; ++i3) {
                const std::size_t sz3 = k_ctx.shell_size(i3);
                const std::size_t r3 = k_sh2bf[static_cast<std::size_t>(i3)] - bf3_base;
                for (int i4 = s4_begin; i4 < s4_end; ++i4) {
                    if (!ev.compute2(i1, i2, i3, i4, tile.data(), cpu_ws, cutoff)) {
                        continue;
                    }
                    const std::size_t sz4 = k_ctx.shell_size(i4);
                    const std::size_t r4 = k_sh2bf[static_cast<std::size_t>(i4)] - bf4_base;
                    const std::size_t blk_sz = sz1 * sz2 * sz3 * sz4;
                    for (std::size_t set = 0; set < nsets; ++set) {
                        double* dst = out + set * vol;
                        const double* src = tile.data() + set * blk_sz;
                        for (std::size_t a = 0; a < sz1; ++a) {
                            for (std::size_t b = 0; b < sz2; ++b) {
                                for (std::size_t c = 0; c < sz3; ++c) {
                                    std::copy_n(
                                        src + ((a * sz2 + b) * sz3 + c) * sz4,
                                        sz4,
                                        dst + (((r1 + a) * n2 + (r2 + b)) * n3 + (r3 + c)) * n4 + r4);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void contract_4c_half_transform_cpu_fallback(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    const double* C_ket1_mo,
    std::size_t nmo_ket1,
    const double* C_ket2_mo,
    std::size_t nmo_ket2,
    double* half_out,
    ::libaoint::Workspace& cpu_ws,
    double cutoff)
{
    const BasisContext& basis = ev.bra_basis();
    const int nsh = basis.nshells();
    const std::size_t nbf = basis.nbf();
    const std::size_t k_rs = nmo_ket1 * nmo_ket2;
    const auto& sh2bf = basis.shell2bf();
    const std::size_t bf_sub_base = sh2bf[static_cast<std::size_t>(bra_sh_begin)];

    std::vector<double> tile(ev.max_buffer_size(), 0.0);
    std::vector<double> t1(basis.max_shell_size() * nmo_ket2, 0.0);
    std::vector<double> h_rs(k_rs, 0.0);

    for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
        const std::size_t sz_i = basis.shell_size(i);
        const std::size_t sub_i = sh2bf[static_cast<std::size_t>(i)] - bf_sub_base;
        for (int j = 0; j < nsh; ++j) {
            const std::size_t sz_j = basis.shell_size(j);
            const std::size_t off_j = sh2bf[static_cast<std::size_t>(j)];
            for (int k = 0; k < nsh; ++k) {
                const std::size_t sz_k = basis.shell_size(k);
                const std::size_t off_k = sh2bf[static_cast<std::size_t>(k)];
                for (int l = 0; l <= k; ++l) {
                    if (!ev.compute2(i, j, k, l, tile.data(), cpu_ws, cutoff)) {
                        continue;
                    }
                    const std::size_t sz_l = basis.shell_size(l);
                    const std::size_t off_l = sh2bf[static_cast<std::size_t>(l)];
                    const std::size_t sz_kl = sz_k * sz_l;

                    for (std::size_t a = 0; a < sz_i; ++a) {
                        for (std::size_t b = 0; b < sz_j; ++b) {
                            const double* blk_kl = tile.data() + (a * sz_j + b) * sz_kl;
                            double* dst_rs = half_out + ((sub_i + a) * nbf + (off_j + b)) * k_rs;

                            for (std::size_t c = 0; c < sz_k; ++c) {
                                for (std::size_t s = 0; s < nmo_ket2; ++s) {
                                    double sum = 0.0;
                                    for (std::size_t d = 0; d < sz_l; ++d) {
                                        sum += blk_kl[c * sz_l + d] *
                                               C_ket2_mo[(off_l + d) * nmo_ket2 + s];
                                    }
                                    t1[c * nmo_ket2 + s] = sum;
                                }
                            }
                            for (std::size_t r = 0; r < nmo_ket1; ++r) {
                                for (std::size_t c = 0; c < sz_k; ++c) {
                                    const double cr = C_ket1_mo[(off_k + c) * nmo_ket1 + r];
                                    for (std::size_t s = 0; s < nmo_ket2; ++s) {
                                        dst_rs[r * nmo_ket2 + s] += cr * t1[c * nmo_ket2 + s];
                                    }
                                }
                            }

                            if (k != l) {
                                for (std::size_t d = 0; d < sz_l; ++d) {
                                    for (std::size_t s = 0; s < nmo_ket2; ++s) {
                                        double sum = 0.0;
                                        for (std::size_t c = 0; c < sz_k; ++c) {
                                            sum += blk_kl[c * sz_l + d] *
                                                   C_ket2_mo[(off_k + c) * nmo_ket2 + s];
                                        }
                                        t1[d * nmo_ket2 + s] = sum;
                                    }
                                }
                                for (std::size_t r = 0; r < nmo_ket1; ++r) {
                                    for (std::size_t d = 0; d < sz_l; ++d) {
                                        const double cr = C_ket1_mo[(off_l + d) * nmo_ket1 + r];
                                        for (std::size_t s = 0; s < nmo_ket2; ++s) {
                                            dst_rs[r * nmo_ket2 + s] += cr * t1[d * nmo_ket2 + s];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void contract_4c_mo_transform_cpu_fallback(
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
    ::libaoint::Workspace& cpu_ws,
    double cutoff)
{
    const BasisContext& basis = ev.bra_basis();
    const int nsh = basis.nshells();
    const std::size_t nbf = basis.nbf();
    const auto& sh2bf = basis.shell2bf();
    const std::size_t p_len = p_end - p_begin;
    const std::size_t k_rs = nmo_3 * nmo_4;

    // Stream one bra shell `i` at a time in `O(max_sh * nbf * r_sub * s_sub)` host memory.
    constexpr std::size_t kKetSubCap = 16u;
    std::vector<double> half_buf;
    std::vector<double> v_buf;

    for (std::size_t r0 = 0; r0 < nmo_3; r0 += kKetSubCap) {
        const std::size_t r_len = std::min<std::size_t>(kKetSubCap, nmo_3 - r0);
        std::vector<double> c3_sub(nbf * r_len);
        for (std::size_t ao = 0; ao < nbf; ++ao) {
            std::copy_n(C3_mo + ao * nmo_3 + r0, r_len, c3_sub.data() + ao * r_len);
        }

        for (std::size_t s0 = 0; s0 < nmo_4; s0 += kKetSubCap) {
            const std::size_t s_len = std::min<std::size_t>(kKetSubCap, nmo_4 - s0);
            std::vector<double> c4_sub(nbf * s_len);
            for (std::size_t ao = 0; ao < nbf; ++ao) {
                std::copy_n(C4_mo + ao * nmo_4 + s0, s_len, c4_sub.data() + ao * s_len);
            }

            const std::size_t sub_rs = r_len * s_len;
            v_buf.assign(p_len * nbf * sub_rs, 0.0);

            for (int i = 0; i < nsh; ++i) {
                const std::size_t sz_i = basis.shell_size(i);
                const std::size_t off_i = sh2bf[static_cast<std::size_t>(i)];
                half_buf.assign(sz_i * nbf * sub_rs, 0.0);
                contract_4c_half_transform_cpu_fallback(
                    ev, i, i + 1, c3_sub.data(), r_len, c4_sub.data(), s_len,
                    half_buf.data(), cpu_ws, cutoff);

                for (std::size_t p_rel = 0; p_rel < p_len; ++p_rel) {
                    const std::size_t p = p_begin + p_rel;
                    for (std::size_t a = 0; a < sz_i; ++a) {
                        const double cp = C1_mo[(off_i + a) * nmo_1 + p];
                        if (cp == 0.0) continue;
                        const double* h_row = half_buf.data() + a * nbf * sub_rs;
                        double* v_dst = v_buf.data() + p_rel * nbf * sub_rs;
                        for (std::size_t idx = 0; idx < nbf * sub_rs; ++idx) {
                            v_dst[idx] += cp * h_row[idx];
                        }
                    }
                }
            }

            for (std::size_t p_rel = 0; p_rel < p_len; ++p_rel) {
                const double* v_p = v_buf.data() + p_rel * nbf * sub_rs;
                for (std::size_t q = 0; q < nmo_2; ++q) {
                    double* dst_pq = eri_mo_out + (p_rel * nmo_2 + q) * k_rs;
                    for (std::size_t nu = 0; nu < nbf; ++nu) {
                        const double cq = C2_mo[nu * nmo_2 + q];
                        if (cq == 0.0) continue;
                        const double* v_p_nu = v_p + nu * sub_rs;
                        for (std::size_t r = 0; r < r_len; ++r) {
                            double* dst_row = dst_pq + (r0 + r) * nmo_4 + s0;
                            const double* src_row = v_p_nu + r * s_len;
                            for (std::size_t s = 0; s < s_len; ++s) {
                                dst_row[s] += cq * src_row[s];
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

}  // namespace detail

// ===========================================================================
// Public GPU Drivers
// ===========================================================================

void compute4c_block(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out,
    Workspace& ws,
    double cutoff)
{
    const char* const caller = "libaoint::gpu::compute4c_block";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    const int deriv = ev.deriv_order();
    if (deriv < 0 || deriv > 2) {
        throw std::logic_error(std::string(caller) + ": deriv_order must be 0, 1, or 2");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t n1 = bra_basis.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = bra_basis.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ket_basis.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n4 = ket_basis.shell_range_nbf(s4_begin, s4_end);
    const std::size_t nsets = ev.nshellsets();

    const std::size_t n34 = detail::checked_mul_4c(n3, n4, caller);
    const std::size_t n234 = detail::checked_mul_4c(n2, n34, caller);
    const std::size_t vol = detail::checked_mul_4c(n1, n234, caller);
    const std::size_t total_elems = detail::checked_mul_4c(nsets, vol, caller);
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            detail::compute4c_block_cpu_fallback(
                ev, s1_begin, s1_end, s2_begin, s2_end, s3_begin, s3_end, s4_begin, s4_end,
                n2, n3, n4, vol, nsets, out, ws_impl.cpu_fallback_ws, cutoff);
            return;
        }
        throw unsupported_operation(
            std::string(caller) + ": only Coulomb-family 4-centre integrals "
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

    const bool same_ctx =
        bra_basis.same_shells(ket_basis) &&
        (bra_basis.shell2atom() == ket_basis.shell2atom());
    const SchwarzBounds* sb = ev.schwarz_bounds();

    auto& bra_cache = ws_impl.basis_cache;
    bra_cache.prepare(
        bra_basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        same_ctx ? sb : nullptr,
        /*want_auto_schwarz=*/false,
        rsh_full, rsh_erf, rsh_omega,
        stream, deriv);

    auto& ket_cache = same_ctx ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_ctx) {
        ket_cache.prepare(
            ket_basis, ev.precision(),
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            nullptr,
            /*want_auto_schwarz=*/false,
            rsh_full, rsh_erf, rsh_omega,
            stream, deriv);
    }

    const auto& b_shells = bra_basis.shells();
    const auto& k_shells = ket_basis.shells();
    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf1_base = b_sh2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = b_sh2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = k_sh2bf[static_cast<std::size_t>(s3_begin)];
    const std::size_t bf4_base = k_sh2bf[static_cast<std::size_t>(s4_begin)];

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (eff_cutoff > 0.0) && (sb == nullptr) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    // Precompute surviving canonical ket pairs `(k_hi >= k_lo)` intersecting
    // `[s3_begin, s3_end) x [s4_begin, s4_end)` once across all `s1` chunks.
    struct KetCand {
        int p_ket = 0;
        int q_ket = 0;
        int pair_idx = 0;
        int l_sum = 0;
        int ncart2 = 0;
        int n_ori = 0;
        int r3[2]{0, 0};
        int r4[2]{0, 0};
        std::uint8_t swap_ket[2]{0, 0};
        double ln_est = 0.0;
    };

    std::vector<KetCand> ket_cands;
    {
        const int k_min = std::min(s3_begin, s4_begin);
        const int k_max = std::max(s3_end, s4_end);
        for (int pk = k_min; pk < k_max; ++pk) {
            for (int qk = k_min; qk <= pk; ++qk) {
                const bool fwd =
                    (pk >= s3_begin && pk < s3_end) && (qk >= s4_begin && qk < s4_end);
                const bool rev = (pk != qk) &&
                    (qk >= s3_begin && qk < s3_end) && (pk >= s4_begin && pk < s4_end);
                if (!fwd && !rev) continue;

                const std::size_t tri =
                    static_cast<std::size_t>(pk) * static_cast<std::size_t>(pk + 1) / 2u +
                    static_cast<std::size_t>(qk);
                const int kp_idx = ket_cache.host_tri_to_pair_idx[tri];
                if (kp_idx < 0) continue;

                double ke = 0.0;
                if (use_ln_scr) {
                    ke = detail::estimate_pair_ln_scr_4c_host(
                        k_shells[static_cast<std::size_t>(pk)],
                        k_shells[static_cast<std::size_t>(qk)],
                        scr_method);
                    if (ke < ln_cut) continue;
                }

                const int lc = k_shells[static_cast<std::size_t>(pk)].contr[0].l;
                const int ld = k_shells[static_cast<std::size_t>(qk)].contr[0].l;

                KetCand kc{};
                kc.p_ket = pk;
                kc.q_ket = qk;
                kc.pair_idx = kp_idx;
                kc.l_sum = lc + ld;
                kc.ncart2 = detail::gpu_ncart(lc) * detail::gpu_ncart(ld);
                kc.ln_est = ke;
                if (fwd) {
                    kc.r3[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(pk)] - bf3_base);
                    kc.r4[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(qk)] - bf4_base);
                    kc.swap_ket[kc.n_ori] = 0u;
                    ++kc.n_ori;
                }
                if (rev) {
                    kc.r3[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(qk)] - bf3_base);
                    kc.r4[kc.n_ori] = static_cast<int>(
                        k_sh2bf[static_cast<std::size_t>(pk)] - bf4_base);
                    kc.swap_ket[kc.n_ori] = 2u;  // bit 1 = swap_ket
                    ++kc.n_ori;
                }
                ket_cands.push_back(kc);
            }
        }
    }

    if (ket_cands.empty()) {
        std::fill_n(out, total_elems, 0.0);
        return;
    }

    const int tier1_limit = (deriv == 0) ? 4 : ((deriv == 1) ? 2 : 1);
    const std::size_t n_kept_sets = (deriv == 0) ? 1u : ((deriv == 1) ? 9u : 45u);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    detail::DeviceBuffer<detail::Eri4cBlockTask> d_block_tasks(ws_impl.device_id);
    std::vector<detail::Eri4cBlockTask> tier1_tasks;
    std::vector<detail::Eri4cBlockTask> tier2_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = cur_s1;
        std::size_t chunk_n1 = 0;
        while (next_s1 < s1_end) {
            const std::size_t sh_sz = bra_basis.shell_size(next_s1);
            const std::size_t cand_n1 = chunk_n1 + sh_sz;
            const std::size_t cand_total = cand_n1 * n234 * nsets;
            if (next_s1 > cur_s1 && cand_total > detail::kMaxEri4cDeviceDoubles) {
                break;
            }
            chunk_n1 = cand_n1;
            ++next_s1;
        }

        const bool single_pass = (cur_s1 == s1_begin && next_s1 == s1_end);
        const std::size_t bf1_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_s1)];
        const std::size_t chunk_vol = chunk_n1 * n234;
        const std::size_t chunk_total = nsets * chunk_vol;

        tier1_tasks.clear();
        tier2_tasks.clear();
        int max_tier2_ncart4 = 0;
        bool need_global_vrr = false;

        const int b_min = std::min(cur_s1, s2_begin);
        const int b_max = std::max(next_s1, s2_end);
        for (int pb = b_min; pb < b_max; ++pb) {
            for (int qb = b_min; qb <= pb; ++qb) {
                const bool fwd_b =
                    (pb >= cur_s1 && pb < next_s1) && (qb >= s2_begin && qb < s2_end);
                const bool rev_b = (pb != qb) &&
                    (qb >= cur_s1 && qb < next_s1) && (pb >= s2_begin && pb < s2_end);
                if (!fwd_b && !rev_b) continue;

                const std::size_t tri =
                    static_cast<std::size_t>(pb) * static_cast<std::size_t>(pb + 1) / 2u +
                    static_cast<std::size_t>(qb);
                const int bp_idx = bra_cache.host_tri_to_pair_idx[tri];
                if (bp_idx < 0) continue;

                double be = 0.0;
                if (use_ln_scr) {
                    be = detail::estimate_pair_ln_scr_4c_host(
                        b_shells[static_cast<std::size_t>(pb)],
                        b_shells[static_cast<std::size_t>(qb)],
                        scr_method);
                    if (be < ln_cut) continue;
                }

                int n_bra_ori = 0;
                int br1[2]{0, 0};
                int br2[2]{0, 0};
                std::uint8_t bswap[2]{0, 0};
                if (fwd_b) {
                    br1[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(pb)] - bf1_chunk_base);
                    br2[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(qb)] - bf2_base);
                    bswap[n_bra_ori] = 0u;
                    ++n_bra_ori;
                }
                if (rev_b) {
                    br1[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(qb)] - bf1_chunk_base);
                    br2[n_bra_ori] = static_cast<int>(
                        b_sh2bf[static_cast<std::size_t>(pb)] - bf2_base);
                    bswap[n_bra_ori] = 1u;  // bit 0 = swap_bra
                    ++n_bra_ori;
                }

                const int la = b_shells[static_cast<std::size_t>(pb)].contr[0].l;
                const int lb = b_shells[static_cast<std::size_t>(qb)].contr[0].l;
                const int l_bra = la + lb;
                const int ncart_bra = detail::gpu_ncart(la) * detail::gpu_ncart(lb);

                for (const KetCand& kc : ket_cands) {
                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr) {
                            bool ok = true;
                            if (deriv == 0) {
                                ok = (sb->quartet_bound_d0(pb, qb, kc.p_ket, kc.q_ket) * abs_ps >=
                                      eff_cutoff);
                            } else if (deriv == 1 && sb->has_deriv1()) {
                                ok = (sb->max_quartet_bound_d1(pb, qb, kc.p_ket, kc.q_ket) *
                                          abs_ps >=
                                      eff_cutoff);
                            } else if (deriv == 2 && sb->has_deriv2()) {
                                ok = (sb->max_quartet_bound_d2(pb, qb, kc.p_ket, kc.q_ket) *
                                          abs_ps >=
                                      eff_cutoff);
                            }
                            if (!ok) continue;
                        } else if (use_ln_scr) {
                            if (!detail::pass_ln_pair_4c_host(be, kc.ln_est, ln_cut)) {
                                continue;
                            }
                        }
                    }

                    detail::Eri4cBlockTask task{};
                    task.bra_pair_idx = bp_idx;
                    task.ket_pair_idx = kc.pair_idx;
                    for (int ob = 0; ob < n_bra_ori; ++ob) {
                        for (int ok_i = 0; ok_i < kc.n_ori; ++ok_i) {
                            const int d_idx = task.n_dests++;
                            task.r1[d_idx] = br1[ob];
                            task.r2[d_idx] = br2[ob];
                            task.r3[d_idx] = kc.r3[ok_i];
                            task.r4[d_idx] = kc.r4[ok_i];
                            task.orient[d_idx] = static_cast<std::uint8_t>(
                                bswap[ob] | kc.swap_ket[ok_i]);
                        }
                    }

                    const int l_tot = l_bra + kc.l_sum;
                    if (l_tot <= tier1_limit) {
                        tier1_tasks.push_back(task);
                    } else {
                        tier2_tasks.push_back(task);
                        max_tier2_ncart4 =
                            std::max(max_tier2_ncart4, ncart_bra * kc.ncart2);
                        const int lc =
                            k_shells[static_cast<std::size_t>(kc.p_ket)].contr[0].l;
                        const int ld =
                            k_shells[static_cast<std::size_t>(kc.q_ket)].contr[0].l;
                        if (deriv == 0) {
                            const int prod_l1 = (la + 1) * (lb + 1) * (lc + 1) * (ld + 1);
                            if (prod_l1 > detail::kEri4cD0SharedVrrMaxAxis) {
                                need_global_vrr = true;
                            }
                        } else if (deriv == 1) {
                            const int prod_ext = (la + 2) * (lb + 2) * (lc + 2) * (ld + 1);
                            if (prod_ext > detail::kEri4cD1SharedVrrMaxAxis) {
                                need_global_vrr = true;
                            }
                        }
                    }
                }
            }
        }

        ws_impl.d_df_out.zero(chunk_total, stream);
        const detail::GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<detail::Eri4cBlockTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            d_block_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128u;
                const unsigned int grid =
                    static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                if (deriv == 0) {
                    detail::eri4c_block_d0_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_block_tasks.data(), static_cast<int>(n_t1),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, ws_impl.d_df_out.data());
                } else if (deriv == 1) {
                    detail::eri4c_block_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_block_tasks.data(), static_cast<int>(n_t1),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol,
                        ws_impl.d_df_out.data());
                } else {
                    detail::eri4c_block_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                        d_block_tasks.data(), static_cast<int>(n_t1),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol,
                        ws_impl.d_df_out.data());
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }

            if (n_t2 > 0) {
                const std::size_t stride =
                    static_cast<std::size_t>(std::max(1, max_tier2_ncart4));
                const std::size_t per_block_doubles = (n_kept_sets + 1u) * stride;
                const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                    std::max<std::size_t>(
                        1u,
                        detail::kMaxEri4cDeviceDoubles /
                            std::max<std::size_t>(1u, per_block_doubles)));
                const unsigned int grid = std::min({
                    static_cast<unsigned int>(n_t2),
                    max_tier2_blocks,
                    mem_cap_blocks});

                ws_impl.d_block_cart_scratch.ensure(
                    static_cast<std::size_t>(grid) * n_kept_sets * stride);
                ws_impl.d_block_xform_scratch.ensure(
                    static_cast<std::size_t>(grid) * stride);
                if (need_global_vrr) {
                    const std::size_t vrr_per_axis = (deriv == 0) ? 2401u : 2058u;
                    ws_impl.d_block_vrr_scratch.ensure(
                        static_cast<std::size_t>(grid) * 3u * vrr_per_axis);
                }

                if (deriv == 0) {
                    detail::eri4c_block_d0_tier2_kernel<<<
                        grid, detail::kEri4cTier2Threads, 0, stream>>>(
                        d_block_tasks.data() + n_t1, static_cast<int>(n_t2),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, stride,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        ws_impl.d_block_vrr_scratch.data(),
                        ws_impl.d_df_out.data());
                } else if (deriv == 1) {
                    detail::eri4c_block_d1_tier2_kernel<<<
                        grid, detail::kEri4cTier2Threads, 0, stream>>>(
                        d_block_tasks.data() + n_t1, static_cast<int>(n_t2),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        ws_impl.d_block_vrr_scratch.data(),
                        ws_impl.d_df_out.data());
                } else {
                    detail::eri4c_block_d2_tier2_kernel<<<
                        grid, detail::kEri4cTier2Threads, 0, stream>>>(
                        d_block_tasks.data() + n_t1, static_cast<int>(n_t2),
                        bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                        bra_cache.d_prim_pairs.data(),
                        ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                        ket_cache.d_prim_pairs.data(),
                        rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                        ws_impl.d_block_cart_scratch.data(),
                        ws_impl.d_block_xform_scratch.data(),
                        ws_impl.d_df_out.data());
                }
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n234;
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
    const char* const caller = "libaoint::gpu::contract_4c_half_transform_bra_shell_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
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
    const std::size_t c_k1_elems = detail::checked_mul_4c(nbf, nmo_ket1, caller);
    const std::size_t c_k2_elems = detail::checked_mul_4c(nbf, nmo_ket2, caller);
    const std::size_t k_rs = detail::checked_mul_4c(nmo_ket1, nmo_ket2, caller);
    const std::size_t bra_ao_elems = detail::checked_mul_4c(nbf_bra_sub, nbf, caller);
    const std::size_t out_elems = detail::checked_mul_4c(bra_ao_elems, k_rs, caller);

    if (c_k1_elems > 0) {
        if (C_ket1_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket1_mo buffer");
        }
        detail::validate_finite_host_buffer_4c(C_ket1_mo, c_k1_elems, "C_ket1_mo", caller);
    }
    if (c_k2_elems > 0) {
        if (C_ket2_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C_ket2_mo buffer");
        }
        if (C_ket2_mo != C_ket1_mo || c_k2_elems != c_k1_elems) {
            detail::validate_finite_host_buffer_4c(C_ket2_mo, c_k2_elems, "C_ket2_mo", caller);
        }
    }
    if (out_elems > 0) {
        if (half_out == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null half_out buffer");
        }
        if (detail::host_buffers_overlap_4c(half_out, out_elems, C_ket1_mo, c_k1_elems) ||
            detail::host_buffers_overlap_4c(half_out, out_elems, C_ket2_mo, c_k2_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": half_out must not alias input MO coefficient buffers");
        }
        std::fill_n(half_out, out_elems, 0.0);
    }
    if (out_elems == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            if (!zero_op) {
                detail::contract_4c_half_transform_cpu_fallback(
                    ev, bra_sh_begin, bra_sh_end,
                    C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
                    half_out, ws_impl.cpu_fallback_ws, cutoff);
            }
            return;
        }
        throw unsupported_operation(
            std::string(caller) + ": only Coulomb-family 4-centre integrals are "
            "supported natively on the GPU (set FallbackPolicy::cpu_fallback to delegate to CPU)");
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = (eff_cutoff > 0.0);
    auto& cache = ws_impl.basis_cache;
    cache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(),
        want_auto_sb,
        rsh_full, rsh_erf, rsh_omega,
        stream, /*required_schwarz_deriv_order=*/0);

    const bool use_schwarz = (eff_cutoff > 0.0) && cache.cached_has_schwarz;
    const auto& sh2bf = basis.shell2bf();
    const std::size_t bf_bra_sub_base = sh2bf[static_cast<std::size_t>(bra_sh_begin)];

    // Collect all canonical bra pairs `(i >= j)` where `i` or `j` falls inside
    // `[bra_sh_begin, bra_sh_end)`.
    struct ActiveBraPair {
        int pair_idx = 0;
        detail::Eri4cBraBatchMeta meta{};
        double schwarz = 0.0;
        int l_sum = 0;
        int ncart2 = 0;
    };

    std::vector<ActiveBraPair> active_bra;
    for (std::size_t idx = 0; idx < cache.host_shell_pairs.size(); ++idx) {
        const detail::GpuShellPairEntry& bp = cache.host_shell_pairs[idx];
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
        abp.ncart2 = detail::gpu_ncart(la) * detail::gpu_ncart(lb);
        active_bra.push_back(abp);
    }
    if (active_bra.empty()) return;

    // Precompute ket pair list with metadata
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
        const detail::GpuShellPairEntry& kp = cache.host_shell_pairs[idx];
        const int lc = basis.shells()[static_cast<std::size_t>(kp.i)].contr[0].l;
        const int ld = basis.shells()[static_cast<std::size_t>(kp.j)].contr[0].l;
        ActiveKetPair akp{};
        akp.pair_idx = static_cast<int>(idx);
        akp.k = kp.i;
        akp.l = kp.j;
        akp.lc = lc;
        akp.ld = ld;
        akp.ncart2 = detail::gpu_ncart(lc) * detail::gpu_ncart(ld);
        akp.schwarz = kp.schwarz_norm;
        all_ket.push_back(akp);
    }
    if (all_ket.empty()) return;

    // Choose sub-window lengths `(r_cap, s_cap)` so `d_half_tile [nbf_bra_sub, nbf, r_len * s_len]`
    // (or `s_cap * M_B * nbf` for `T`) stays bounded.
    const std::size_t max_rs_for_tile = std::max<std::size_t>(
        1u, detail::kMaxMoStageDoubles / std::max<std::size_t>(1u, bra_ao_elems));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket2, 32u), 1u, max_rs_for_tile);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_ket1, 32u), 1u, std::max<std::size_t>(1u, max_rs_for_tile / s_cap));

    detail::DeviceBuffer<double> d_C3_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_C4_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_T(ws_impl.device_id);
    detail::DeviceBuffer<double> d_H_tilde(ws_impl.device_id);
    detail::DeviceBuffer<double> d_half_tile(ws_impl.device_id);
    detail::DeviceBuffer<detail::Eri4cQuarter1Task> d_q1_tasks(ws_impl.device_id);
    detail::DeviceBuffer<detail::Eri4cBraBatchMeta> d_metas(ws_impl.device_id);

    std::vector<double> h_c3_sub;
    std::vector<double> h_c4_sub;
    std::vector<double> h_half_tile;
    std::vector<detail::Eri4cQuarter1Task> t1_tasks;
    std::vector<detail::Eri4cQuarter1Task> t2_tasks;
    std::vector<detail::Eri4cBraBatchMeta> batch_metas;

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_cap) {
        const std::size_t r_len = std::min<std::size_t>(r_cap, nmo_ket1 - r0);
        h_c3_sub.resize(nbf * r_len);
        for (std::size_t ao = 0; ao < nbf; ++ao) {
            std::copy_n(C_ket1_mo + ao * nmo_ket1 + r0, r_len, h_c3_sub.data() + ao * r_len);
        }
        d_C3_sub.upload(h_c3_sub.data(), h_c3_sub.size(), stream);
        const std::vector<double> b_k1 =
            use_schwarz ? detail::compute_shell_col_l1_max_4c(basis, C_ket1_mo, nmo_ket1, r0, r0 + r_len)
                        : std::vector<double>();

        for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_cap) {
            const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_ket2 - s0);
            h_c4_sub.resize(nbf * s_len);
            for (std::size_t ao = 0; ao < nbf; ++ao) {
                std::copy_n(C_ket2_mo + ao * nmo_ket2 + s0, s_len, h_c4_sub.data() + ao * s_len);
            }
            d_C4_sub.upload(h_c4_sub.data(), h_c4_sub.size(), stream);
            const std::vector<double> b_k2 =
                use_schwarz ? detail::compute_shell_col_l1_max_4c(basis, C_ket2_mo, nmo_ket2, s0, s0 + s_len)
                            : std::vector<double>();

            const std::size_t sub_rs = r_len * s_len;
            const std::size_t tile_elems = bra_ao_elems * sub_rs;
            d_half_tile.zero(tile_elems, stream);

            // Max `M_B` so `T [M_B * s_len, nbf]` fits in `kMaxMoStageDoubles` (64 MB).
            const std::size_t max_mb = std::max<std::size_t>(
                784u, detail::kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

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

                    detail::Eri4cBraBatchMeta meta = abp.meta;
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

                        detail::Eri4cQuarter1Task qt{};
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
                                detail::kEri4cD0SharedVrrMaxAxis) {
                                need_vrr = true;
                            }
                        }
                    }

                    m_b += pair_sz;
                    ++b_end;
                }

                const std::size_t n_t1 = t1_tasks.size();
                const std::size_t n_t2 = t2_tasks.size();
                if (m_b > 0 && n_t1 + n_t2 > 0) {
                    const std::size_t m_rows = m_b * s_len;
                    d_T.zero(m_rows * nbf, stream);

                    std::vector<detail::Eri4cQuarter1Task> all_tasks;
                    all_tasks.reserve(n_t1 + n_t2);
                    all_tasks.insert(all_tasks.end(), t1_tasks.begin(), t1_tasks.end());
                    all_tasks.insert(all_tasks.end(), t2_tasks.begin(), t2_tasks.end());
                    d_q1_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

                    if (n_t1 > 0) {
                        constexpr unsigned int kThreads = 128u;
                        const unsigned int grid =
                            static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                        detail::eri4c_quarter1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            d_q1_tasks.data(), static_cast<int>(n_t1),
                            cache.d_shells.data(), cache.d_shell_pairs.data(),
                            cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            d_C4_sub.data(), s_len, nbf, d_T.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    if (n_t2 > 0) {
                        const std::size_t stride =
                            static_cast<std::size_t>(std::max(1, max_t2_ncart4));
                        const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                            std::max<std::size_t>(
                                1u, detail::kMaxEri4cDeviceDoubles / (2u * stride)));
                        const unsigned int grid = std::min({
                            static_cast<unsigned int>(n_t2),
                            max_tier2_blocks,
                            mem_cap_blocks});

                        ws_impl.d_block_cart_scratch.ensure(
                            static_cast<std::size_t>(grid) * stride);
                        ws_impl.d_block_xform_scratch.ensure(
                            static_cast<std::size_t>(grid) * stride);
                        if (need_vrr) {
                            ws_impl.d_block_vrr_scratch.ensure(
                                static_cast<std::size_t>(grid) * 3u * 2401u);
                        }

                        detail::eri4c_quarter1_tier2_kernel<<<
                            grid, detail::kEri4cTier2Threads, 0, stream>>>(
                            d_q1_tasks.data() + n_t1, static_cast<int>(n_t2),
                            cache.d_shells.data(), cache.d_shell_pairs.data(),
                            cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view,
                            d_C4_sub.data(), s_len, nbf, stride,
                            ws_impl.d_block_cart_scratch.data(),
                            ws_impl.d_block_xform_scratch.data(),
                            ws_impl.d_block_vrr_scratch.data(),
                            d_T.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    d_H_tilde.ensure(m_rows * r_len);
                    detail::launch_eri4c_gemm_nn(
                        m_rows, r_len, nbf,
                        d_T.data(), d_C3_sub.data(), d_H_tilde.data(), stream);

                    d_metas.upload(batch_metas.data(), batch_metas.size(), stream);
                    const unsigned int unpack_grid = std::min(
                        static_cast<unsigned int>(batch_metas.size()), max_tier2_blocks);
                    detail::eri4c_half_unpack_kernel<<<unpack_grid, 128u, 0, stream>>>(
                        d_metas.data(), static_cast<int>(batch_metas.size()),
                        d_H_tilde.data(), nbf, r_len, s_len, d_half_tile.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }

                b_cur = b_end;
            }

            if (r_len == nmo_ket1 && s_len == nmo_ket2) {
                d_half_tile.download(half_out, tile_elems, stream);
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                h_half_tile.resize(tile_elems);
                d_half_tile.download(h_half_tile.data(), tile_elems, stream);
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (std::size_t mn = 0; mn < bra_ao_elems; ++mn) {
                    double* dst_mn = half_out + mn * k_rs;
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
    contract_4c_half_transform_bra_shell_range(
        ev, 0, ev.bra_basis().nshells(),
        C_ket1_mo, nmo_ket1, C_ket2_mo, nmo_ket2,
        half_out, ws, cutoff);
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
    const char* const caller = "libaoint::gpu::contract_4c_mo_transform_bra_mo_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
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
    const std::size_t c1_elems = detail::checked_mul_4c(nbf, nmo_1, caller);
    const std::size_t c2_elems = detail::checked_mul_4c(nbf, nmo_2, caller);
    const std::size_t c3_elems = detail::checked_mul_4c(nbf, nmo_3, caller);
    const std::size_t c4_elems = detail::checked_mul_4c(nbf, nmo_4, caller);

    const std::size_t n34 = detail::checked_mul_4c(nmo_3, nmo_4, caller);
    const std::size_t n234 = detail::checked_mul_4c(nmo_2, n34, caller);
    const std::size_t out_elems = detail::checked_mul_4c(p_total, n234, caller);

    if (c1_elems > 0) {
        if (C1_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C1_mo buffer");
        }
        detail::validate_finite_host_buffer_4c(C1_mo, c1_elems, "C1_mo", caller);
    }
    if (c2_elems > 0) {
        if (C2_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C2_mo buffer");
        }
        if (C2_mo != C1_mo || c2_elems != c1_elems) {
            detail::validate_finite_host_buffer_4c(C2_mo, c2_elems, "C2_mo", caller);
        }
    }
    if (c3_elems > 0) {
        if (C3_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C3_mo buffer");
        }
        if ((C3_mo != C1_mo || c3_elems != c1_elems) &&
            (C3_mo != C2_mo || c3_elems != c2_elems)) {
            detail::validate_finite_host_buffer_4c(C3_mo, c3_elems, "C3_mo", caller);
        }
    }
    if (c4_elems > 0) {
        if (C4_mo == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null C4_mo buffer");
        }
        if ((C4_mo != C1_mo || c4_elems != c1_elems) &&
            (C4_mo != C2_mo || c4_elems != c2_elems) &&
            (C4_mo != C3_mo || c4_elems != c3_elems)) {
            detail::validate_finite_host_buffer_4c(C4_mo, c4_elems, "C4_mo", caller);
        }
    }

    if (out_elems > 0) {
        if (eri_mo_out == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null eri_mo_out buffer");
        }
        if (detail::host_buffers_overlap_4c(eri_mo_out, out_elems, C1_mo, c1_elems) ||
            detail::host_buffers_overlap_4c(eri_mo_out, out_elems, C2_mo, c2_elems) ||
            detail::host_buffers_overlap_4c(eri_mo_out, out_elems, C3_mo, c3_elems) ||
            detail::host_buffers_overlap_4c(eri_mo_out, out_elems, C4_mo, c4_elems)) {
            throw std::invalid_argument(
                std::string(caller) + ": eri_mo_out must not alias input MO coefficient buffers");
        }
        std::fill_n(eri_mo_out, out_elems, 0.0);
    }
    if (out_elems == 0 || nbf == 0) return;

    const bool zero_op = ev.is_zero_operator();
    double rsh_full = 0.0;
    double rsh_erf = 0.0;
    double rsh_omega = 0.0;
    const bool native_supported = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);

    if (!native_supported) {
        if (ws_impl.policy == FallbackPolicy::cpu_fallback) {
            if (!zero_op) {
                detail::contract_4c_mo_transform_cpu_fallback(
                    ev, p_begin, p_end,
                    C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
                    eri_mo_out, ws_impl.cpu_fallback_ws, cutoff);
            }
            return;
        }
        throw unsupported_operation(
            std::string(caller) + ": only Coulomb-family 4-centre integrals are "
            "supported natively on the GPU (set FallbackPolicy::cpu_fallback to delegate to CPU)");
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (zero_op || rsh.is_zero() || !(abs_ps > 0.0)) return;

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const bool want_auto_sb = (eff_cutoff > 0.0);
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

    const bool use_schwarz = (eff_cutoff > 0.0) && cache.cached_has_schwarz;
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
        const detail::GpuShellPairEntry& sp = cache.host_shell_pairs[idx];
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
        pi.ncart2 = detail::gpu_ncart(la) * detail::gpu_ncart(lb);
        pi.schwarz = sp.schwarz_norm;
        all_pairs.push_back(pi);
    }

    const std::vector<double> b_c2 =
        use_schwarz ? detail::compute_shell_col_l1_max_4c(basis, C2_mo, nmo_2, 0, nmo_2)
                    : std::vector<double>();

    // Choose sub-window lengths `(p_cap, r_cap, s_cap)` so `V [p_len * r_len * s_len, nbf]`
    // fits within `kMaxMoStageDoubles` (64 MB), while keeping Stage 1/2 ket reuse high.
    const std::size_t max_prs = std::max<std::size_t>(
        1u, detail::kMaxMoStageDoubles / std::max<std::size_t>(1u, nbf));
    const std::size_t s_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_4, 32u), 1u, max_prs);
    const std::size_t r_cap = std::clamp<std::size_t>(
        std::min<std::size_t>(nmo_3, 32u), 1u, std::max<std::size_t>(1u, max_prs / s_cap));
    const std::size_t p_cap = std::clamp<std::size_t>(
        p_total, 1u, std::max<std::size_t>(1u, max_prs / (r_cap * s_cap)));

    detail::DeviceBuffer<double> d_C1_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_C2_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_C3_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_C4_sub(ws_impl.device_id);
    detail::DeviceBuffer<double> d_T(ws_impl.device_id);
    detail::DeviceBuffer<double> d_H_tilde(ws_impl.device_id);
    detail::DeviceBuffer<double> d_V(ws_impl.device_id);
    detail::DeviceBuffer<double> d_W(ws_impl.device_id);
    detail::DeviceBuffer<double> d_out_tile(ws_impl.device_id);
    detail::DeviceBuffer<detail::Eri4cQuarter1Task> d_q1_tasks(ws_impl.device_id);
    detail::DeviceBuffer<detail::Eri4cBraBatchMeta> d_metas(ws_impl.device_id);

    std::vector<double> h_c1_sub;
    std::vector<double> h_c2_sub;
    std::vector<double> h_c3_sub;
    std::vector<double> h_c4_sub;
    std::vector<double> h_out_tile;
    std::vector<double> f_bra(all_pairs.size(), 1.0);
    std::vector<double> f_ket(all_pairs.size(), 1.0);
    std::vector<detail::Eri4cQuarter1Task> t1_tasks;
    std::vector<detail::Eri4cQuarter1Task> t2_tasks;
    std::vector<detail::Eri4cBraBatchMeta> batch_metas;

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    for (std::size_t p0 = p_begin; p0 < p_end; p0 += p_cap) {
        const std::size_t p_len = std::min<std::size_t>(p_cap, p_end - p0);
        h_c1_sub.resize(nbf * p_len);
        for (std::size_t ao = 0; ao < nbf; ++ao) {
            std::copy_n(C1_mo + ao * nmo_1 + p0, p_len, h_c1_sub.data() + ao * p_len);
        }
        d_C1_sub.upload(h_c1_sub.data(), h_c1_sub.size(), stream);

        if (use_schwarz) {
            const std::vector<double> b_c1 =
                detail::compute_shell_col_l1_max_4c(basis, C1_mo, nmo_1, p0, p0 + p_len);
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
            h_c3_sub.resize(nbf * r_len);
            for (std::size_t ao = 0; ao < nbf; ++ao) {
                std::copy_n(C3_mo + ao * nmo_3 + r0, r_len, h_c3_sub.data() + ao * r_len);
            }
            d_C3_sub.upload(h_c3_sub.data(), h_c3_sub.size(), stream);
            const std::vector<double> b_c3 =
                use_schwarz ? detail::compute_shell_col_l1_max_4c(basis, C3_mo, nmo_3, r0, r0 + r_len)
                            : std::vector<double>();

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += s_cap) {
                const std::size_t s_len = std::min<std::size_t>(s_cap, nmo_4 - s0);
                h_c4_sub.resize(nbf * s_len);
                for (std::size_t ao = 0; ao < nbf; ++ao) {
                    std::copy_n(C4_mo + ao * nmo_4 + s0, s_len, h_c4_sub.data() + ao * s_len);
                }
                d_C4_sub.upload(h_c4_sub.data(), h_c4_sub.size(), stream);

                double max_ket_prod = 0.0;
                if (use_schwarz) {
                    const std::vector<double> b_c4 =
                        detail::compute_shell_col_l1_max_4c(basis, C4_mo, nmo_4, s0, s0 + s_len);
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
                d_V.zero(n_prs * nbf, stream);

                const std::size_t max_mb = std::max<std::size_t>(
                    784u, detail::kMaxMoStageDoubles / std::max<std::size_t>(1u, s_len * nbf));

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

                            detail::Eri4cQuarter1Task qt{};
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
                                    detail::kEri4cD0SharedVrrMaxAxis) {
                                    need_vrr = true;
                                }
                            }
                        }

                        if (any_ket) {
                            detail::Eri4cBraBatchMeta meta{};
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

                    const std::size_t n_t1 = t1_tasks.size();
                    const std::size_t n_t2 = t2_tasks.size();
                    if (m_b > 0 && n_t1 + n_t2 > 0) {
                        const std::size_t m_rows = m_b * s_len;
                        d_T.zero(m_rows * nbf, stream);

                        std::vector<detail::Eri4cQuarter1Task> all_tasks;
                        all_tasks.reserve(n_t1 + n_t2);
                        all_tasks.insert(all_tasks.end(), t1_tasks.begin(), t1_tasks.end());
                        all_tasks.insert(all_tasks.end(), t2_tasks.begin(), t2_tasks.end());
                        d_q1_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

                        if (n_t1 > 0) {
                            constexpr unsigned int kThreads = 128u;
                            const unsigned int grid =
                                static_cast<unsigned int>((n_t1 + kThreads - 1u) / kThreads);
                            detail::eri4c_quarter1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                                d_q1_tasks.data(), static_cast<int>(n_t1),
                                cache.d_shells.data(), cache.d_shell_pairs.data(),
                                cache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                d_C4_sub.data(), s_len, nbf, d_T.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (n_t2 > 0) {
                            const std::size_t stride =
                                static_cast<std::size_t>(std::max(1, max_t2_ncart4));
                            const unsigned int mem_cap_blocks = static_cast<unsigned int>(
                                std::max<std::size_t>(
                                    1u, detail::kMaxEri4cDeviceDoubles / (2u * stride)));
                            const unsigned int grid = std::min({
                                static_cast<unsigned int>(n_t2),
                                max_tier2_blocks,
                                mem_cap_blocks});

                            ws_impl.d_block_cart_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride);
                            ws_impl.d_block_xform_scratch.ensure(
                                static_cast<std::size_t>(grid) * stride);
                            if (need_vrr) {
                                ws_impl.d_block_vrr_scratch.ensure(
                                    static_cast<std::size_t>(grid) * 3u * 2401u);
                            }

                            detail::eri4c_quarter1_tier2_kernel<<<
                                grid, detail::kEri4cTier2Threads, 0, stream>>>(
                                d_q1_tasks.data() + n_t1, static_cast<int>(n_t2),
                                cache.d_shells.data(), cache.d_shell_pairs.data(),
                                cache.d_prim_pairs.data(),
                                rsh, prescale, tables_view,
                                d_C4_sub.data(), s_len, nbf, stride,
                                ws_impl.d_block_cart_scratch.data(),
                                ws_impl.d_block_xform_scratch.data(),
                                ws_impl.d_block_vrr_scratch.data(),
                                d_T.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        d_H_tilde.ensure(m_rows * r_len);
                        detail::launch_eri4c_gemm_nn(
                            m_rows, r_len, nbf,
                            d_T.data(), d_C3_sub.data(), d_H_tilde.data(), stream);

                        d_metas.upload(batch_metas.data(), batch_metas.size(), stream);
                        const unsigned int s3_grid = std::min(
                            static_cast<unsigned int>(batch_metas.size()), max_tier2_blocks);
                        detail::eri4c_stage3_bra_accum_kernel<<<s3_grid, 128u, 0, stream>>>(
                            d_metas.data(), static_cast<int>(batch_metas.size()),
                            d_H_tilde.data(), d_C1_sub.data(),
                            p_len, r_len, s_len, nbf, d_V.data());
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    b_cur = b_end;
                }

                // Stage 4: sub-window `q` in `[0, nmo_2)` so `W` and `d_out_tile`
                // stay `<= 64 MB` regardless of `nmo_2`.
                const std::size_t q_cap = std::clamp<std::size_t>(
                    nmo_2, 1u,
                    std::max<std::size_t>(
                        1u, detail::kMaxMoStageDoubles / std::max<std::size_t>(1u, n_prs)));

                for (std::size_t q0 = 0; q0 < nmo_2; q0 += q_cap) {
                    const std::size_t q_len = std::min<std::size_t>(q_cap, nmo_2 - q0);
                    const double* d_c2_ptr = nullptr;
                    if (q0 == 0 && q_len == nmo_2) {
                        d_C2_sub.upload(C2_mo, c2_elems, stream);
                        d_c2_ptr = d_C2_sub.data();
                    } else {
                        h_c2_sub.resize(nbf * q_len);
                        for (std::size_t ao = 0; ao < nbf; ++ao) {
                            std::copy_n(
                                C2_mo + ao * nmo_2 + q0, q_len, h_c2_sub.data() + ao * q_len);
                        }
                        d_C2_sub.upload(h_c2_sub.data(), h_c2_sub.size(), stream);
                        d_c2_ptr = d_C2_sub.data();
                    }

                    const std::size_t tile_elems = n_prs * q_len;
                    d_W.ensure(tile_elems);
                    detail::launch_eri4c_gemm_nn(
                        n_prs, q_len, nbf,
                        d_V.data(), d_c2_ptr, d_W.data(), stream);

                    d_out_tile.ensure(tile_elems);
                    constexpr unsigned int kPermThreads = 256u;
                    const unsigned int perm_grid = static_cast<unsigned int>(
                        (tile_elems + kPermThreads - 1u) / kPermThreads);
                    detail::eri4c_stage4_permute_kernel<<<
                        perm_grid, kPermThreads, 0, stream>>>(
                        d_W.data(), p_len, q_len, k_rs, d_out_tile.data());
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    if (p0 == p_begin && p_len == p_total &&
                        q0 == 0 && q_len == nmo_2 &&
                        r0 == 0 && r_len == nmo_3 &&
                        s0 == 0 && s_len == nmo_4) {
                        d_out_tile.download(eri_mo_out, tile_elems, stream);
                        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    } else {
                        h_out_tile.resize(tile_elems);
                        d_out_tile.download(h_out_tile.data(), tile_elems, stream);
                        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                        for (std::size_t p_rel = 0; p_rel < p_len; ++p_rel) {
                            const std::size_t p_dst = (p0 - p_begin) + p_rel;
                            for (std::size_t q_rel = 0; q_rel < q_len; ++q_rel) {
                                double* dst_pq =
                                    eri_mo_out + (p_dst * nmo_2 + (q0 + q_rel)) * n34;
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
    contract_4c_mo_transform_bra_mo_range(
        ev, 0u, nmo_1,
        C1_mo, nmo_1, C2_mo, nmo_2, C3_mo, nmo_3, C4_mo, nmo_4,
        eri_mo_out, ws, cutoff);
}

}  // namespace libaoint::gpu
