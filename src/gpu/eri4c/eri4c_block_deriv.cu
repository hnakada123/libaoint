// SPDX-License-Identifier: Apache-2.0
//
// 4-center ERI (`BraKet::xx_xx`) first- and second-derivative (`deriv_order` in `{1, 2}`)
// block evaluation GPU kernels and chunked driver.

#include "libaoint/config.h"
#include "libaoint/schwarz.h"
#include "libaoint/shellpair.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "eri4c/eri4c_mo_kernels.cuh"
#include "eri4c/eri4c_drivers.hpp"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kEri4cTier2Threads = 256;
inline constexpr int kEri4cD1SharedVrrMaxAxis = 1365;  // 3 * 1365 * 8 = 32,760 B
inline constexpr int kEri4cD2SharedVrrMaxAxis = 1715;  // 3 * 1715 * 8 = 41,160 B (fits (gg|gg) d2)
inline constexpr std::size_t kMaxEri4cDeviceDoubles = 32u * 1024u * 1024u;  // 256 MB

// ---------------------------------------------------------------------------
// `compute4c_block` `d1` & `d2` Tier-1 kernels (`0 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void eri4c_block_d1_tier1_kernel(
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

__global__ __launch_bounds__(128) void eri4c_block_d2_tier1_kernel(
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
            const double* res = block_transform_4axis_scaled_device(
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
            const double* res = block_transform_4axis_scaled_device(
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

}  // namespace

void launch_eri4c_block_deriv_gpu(
    int deriv,
    const BasisContext& bra_basis,
    const BasisContext& ket_basis,
    bool same_ctx,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    std::size_t n1,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t nsets,
    const SchwarzBounds* sb,
    ScreeningMethod scr_method,
    bool use_ln_scr,
    double eff_cutoff,
    double ln_cut,
    const GpuRshParams& rsh,
    double prescale,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    cudaStream_t stream = ws_impl.stream;
    const auto& bra_cache = ws_impl.basis_cache;
    const auto& ket_cache = same_ctx ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    const auto& b_shells = bra_basis.shells();
    const auto& k_shells = ket_basis.shells();
    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf1_base = b_sh2bf[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = b_sh2bf[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = k_sh2bf[static_cast<std::size_t>(s3_begin)];
    const std::size_t bf4_base = k_sh2bf[static_cast<std::size_t>(s4_begin)];
    const std::size_t n34 = n3 * n4;
    const std::size_t n234 = n2 * n34;
    const std::size_t vol = n1 * n234;
    const std::size_t total_elems = nsets * vol;
    const double abs_ps = std::abs(prescale);

    auto zero_output = [&]() {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
    };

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
                    ke = estimate_pair_ln_scr(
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
                kc.ncart2 = gpu_ncart(lc) * gpu_ncart(ld);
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
        zero_output();
        return;
    }

    const int tier1_limit = (deriv == 1) ? 2 : 1;
    const std::size_t n_kept_sets = (deriv == 1) ? 9u : 45u;
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));

    std::vector<Eri4cBlockTask> tier1_tasks;
    std::vector<Eri4cBlockTask> tier2_tasks;
    std::vector<Eri4cBlockTask> all_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = cur_s1;
        std::size_t chunk_n1 = 0;
        while (next_s1 < s1_end) {
            const std::size_t sh_sz = bra_basis.shell_size(next_s1);
            const std::size_t cand_n1 = chunk_n1 + sh_sz;
            const std::size_t cand_total = cand_n1 * n234 * nsets;
            if (next_s1 > cur_s1 && cand_total > kMaxEri4cDeviceDoubles) {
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
                    be = estimate_pair_ln_scr(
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
                const int ncart_bra = gpu_ncart(la) * gpu_ncart(lb);

                for (const KetCand& kc : ket_cands) {
                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr) {
                            bool ok = true;
                            if (deriv == 1 && sb->has_deriv1()) {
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
                            if (!pass_ln_pair(be, kc.ln_est, ln_cut)) {
                                continue;
                            }
                        }
                    }

                    Eri4cBlockTask task{};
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
                        if (deriv == 1) {
                            const int prod_ext = (la + 2) * (lb + 2) * (lc + 2) * (ld + 1);
                            if (prod_ext > kEri4cD1SharedVrrMaxAxis) {
                                need_global_vrr = true;
                            }
                        }
                    }
                }
            }
        }

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_chunk_dst = nullptr;
        if (out_is_device && single_pass) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, chunk_total * sizeof(double), stream));
            d_chunk_dst = out_or_d_out;
        } else {
            d_chunk_dst = chunk_scope.zero<double>(chunk_total);
        }
        const GpuMathTablesView tables_view = *ws_impl.tables;

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            all_tasks.clear();
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            Eri4cBlockTask* d_block_tasks =
                chunk_scope.alloc<Eri4cBlockTask>(all_tasks.size());
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                d_block_tasks,
                all_tasks.data(),
                all_tasks.size() * sizeof(Eri4cBlockTask),
                cudaMemcpyHostToDevice,
                stream));

            if (n_t1 > 0) {
                constexpr unsigned int kThreads = 128u;
                constexpr std::size_t kMaxTaskLaunch = 16u * 1024u * 1024u;
                for (std::size_t t0 = 0; t0 < n_t1; t0 += kMaxTaskLaunch) {
                    const std::size_t sub = std::min(kMaxTaskLaunch, n_t1 - t0);
                    const unsigned int grid =
                        static_cast<unsigned int>((sub + kThreads - 1u) / kThreads);
                    if (deriv == 1) {
                        eri4c_block_d1_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            d_block_tasks + t0, static_cast<int>(sub),
                            bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                            bra_cache.d_prim_pairs.data(),
                            ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                            ket_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view, n2, n3, n4, chunk_vol, d_chunk_dst);
                    } else {
                        eri4c_block_d2_tier1_kernel<<<grid, kThreads, 0, stream>>>(
                            d_block_tasks + t0, static_cast<int>(sub),
                            bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                            bra_cache.d_prim_pairs.data(),
                            ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                            ket_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view, n2, n3, n4, chunk_vol, d_chunk_dst);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }

            if (n_t2 > 0) {
                const std::size_t stride =
                    static_cast<std::size_t>(std::max(1, max_tier2_ncart4));
                const std::size_t per_block_doubles = (n_kept_sets + 1u) * stride;
                const std::size_t mem_cap_blocks = std::max<std::size_t>(
                    1u,
                    kMaxEri4cDeviceDoubles /
                        std::max<std::size_t>(1u, per_block_doubles));
                const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>({
                    n_t2,
                    static_cast<std::size_t>(max_tier2_blocks),
                    mem_cap_blocks}));

                GpuScratchScope t2_scope(ws_impl.scratch_arena, stream);
                double* d_t2_cart = t2_scope.alloc<double>(
                    static_cast<std::size_t>(grid) * n_kept_sets * stride);
                double* d_t2_xform =
                    t2_scope.alloc<double>(static_cast<std::size_t>(grid) * stride);
                double* d_t2_vrr = need_global_vrr
                    ? t2_scope.alloc<double>(static_cast<std::size_t>(grid) * 3u * 2058u)
                    : nullptr;

                constexpr std::size_t kMaxTaskLaunch = 16u * 1024u * 1024u;
                for (std::size_t t0 = 0; t0 < n_t2; t0 += kMaxTaskLaunch) {
                    const std::size_t sub = std::min(kMaxTaskLaunch, n_t2 - t0);
                    const unsigned int sub_grid = static_cast<unsigned int>(
                        std::min<std::size_t>(sub, static_cast<std::size_t>(grid)));
                    if (deriv == 1) {
                        eri4c_block_d1_tier2_kernel<<<
                            sub_grid, kEri4cTier2Threads, 0, stream>>>(
                            d_block_tasks + n_t1 + t0, static_cast<int>(sub),
                            bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                            bra_cache.d_prim_pairs.data(),
                            ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                            ket_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                            d_t2_cart,
                            d_t2_xform,
                            d_t2_vrr,
                            d_chunk_dst);
                    } else {
                        eri4c_block_d2_tier2_kernel<<<
                            sub_grid, kEri4cTier2Threads, 0, stream>>>(
                            d_block_tasks + n_t1 + t0, static_cast<int>(sub),
                            bra_cache.d_shells.data(), bra_cache.d_shell_pairs.data(),
                            bra_cache.d_prim_pairs.data(),
                            ket_cache.d_shells.data(), ket_cache.d_shell_pairs.data(),
                            ket_cache.d_prim_pairs.data(),
                            rsh, prescale, tables_view, n2, n3, n4, chunk_vol, stride,
                            d_t2_cart,
                            d_t2_xform,
                            d_chunk_dst);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n234;
        if (out_is_device) {
            if (!single_pass) {
                for (std::size_t set = 0; set < nsets; ++set) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out_or_d_out + set * vol + r1_dst_off,
                        d_chunk_dst + set * chunk_vol,
                        chunk_vol * sizeof(double),
                        cudaMemcpyDeviceToDevice,
                        stream));
                }
            }
        } else {
            if (single_pass) {
                chunk_scope.copy_d2h(out_or_d_out, d_chunk_dst, chunk_total);
            } else {
                for (std::size_t set = 0; set < nsets; ++set) {
                    chunk_scope.copy_d2h(
                        out_or_d_out + set * vol + r1_dst_off,
                        d_chunk_dst + set * chunk_vol,
                        chunk_vol);
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        cur_s1 = next_s1;
    }
}

}  // namespace libaoint::gpu::detail
