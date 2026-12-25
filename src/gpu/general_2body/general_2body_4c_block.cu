// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU 4-centre (`BraKet::xx_xx`, `d0..d2`) shell-slice block
// evaluation kernels & driver for general isotropic two-body operators.

#include "general_2body/general_2body_kernels.cuh"
#include "general_2body/schwarz_drivers.hpp"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/fock.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kGen4cBlockThreads = 128;
inline constexpr std::size_t kMaxGen4cChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

struct Gen4cBlockTask {
    int bra_pair_idx = 0;
    int ket_pair_idx = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    int r4 = 0;
    std::uint8_t swap_ab = 0;
    std::uint8_t swap_cd = 0;
    std::uint8_t pad[6]{};
};

// ---------------------------------------------------------------------------
// `compute4c_block` General Kernels (`d0`, `d1`, `d2`)
// Static shared memory <= 42.50 KB < 48 KB!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_block_d0_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_out)
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(12, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int zero4[4] = {0, 0, 0, 0};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < ncart4; k += kGen4cBlockThreads) {
            cart0[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la, lb, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                accumulate_general_4c_single_deriv_cart_block_device(
                    la, lb, lc, ld, zero4, zero4, zero4,
                    bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
            }
        }

        const double* ao = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            static_cast<GpuAxisMode>(sc.axis_mode),
            static_cast<GpuAxisMode>(sd.axis_mode),
            prescale, *tables.fused_xform, cart0, cart1);

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
            const int a3 = idx % dd;
            const int t2 = idx / dd;
            const int a2 = t2 % dc;
            const int t1 = t2 / dc;
            const int a1 = t1 % db;
            const int a0 = t1 / db;

            const std::size_t o1 = static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
            const std::size_t o2 = static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
            const std::size_t o3 = static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
            const std::size_t o4 = static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
            d_out[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = ao[idx];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_block_d1_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ d_out)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(12, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart9 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* ao_d3 = xform_tmp + cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < 9 * ncart4; k += kGen4cBlockThreads) {
            cart9[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld + 1;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 1, lb + 1, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax],
                    s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 1, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                        s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int pos = 0; pos < 3; ++pos) {
                    for (int ax = 0; ax < 3; ++ax) {
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;
                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart9 + (3 * pos + ax) * ncart4);
                    }
                }
            }
        }

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;
        const int out_pos_of_can[4] = {
            task.swap_ab ? 1 : 0,
            task.swap_ab ? 0 : 1,
            task.swap_cd ? 3 : 2,
            task.swap_cd ? 2 : 3,
        };

        auto scatter_ao_set = [&](int out_set, const double* ao_src) {
            double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                const int a3 = idx % dd;
                const int t2 = idx / dd;
                const int a2 = t2 % dc;
                const int t1 = t2 / dc;
                const int a1 = t1 % db;
                const int a0 = t1 / db;

                const std::size_t o1 = static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
                const std::size_t o2 = static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
                const std::size_t o3 = static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
                const std::size_t o4 = static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
                plane[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = ao_src[idx];
            }
        };

        for (int ax = 0; ax < 3; ++ax) {
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                ao_d3[idx] = 0.0;
            }
            __syncthreads();

            for (int pos = 0; pos < 3; ++pos) {
                const double* ao = block_transform_4axis_scaled_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    static_cast<GpuAxisMode>(sc.axis_mode),
                    static_cast<GpuAxisMode>(sd.axis_mode),
                    prescale, *tables.fused_xform,
                    cart9 + (3 * pos + ax) * ncart4, xform_tmp);
                scatter_ao_set(3 * out_pos_of_can[pos] + ax, ao);
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                    ao_d3[idx] -= ao[idx];
                }
                __syncthreads();
            }
            scatter_ao_set(3 * out_pos_of_can[3] + ax, ao_d3);
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_block_d2_kernel(
    const Gen4cBlockTask* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ bra_shells,
    const GpuShellPairEntry* __restrict__ bra_pairs,
    const GpuRysPreparedPair* __restrict__ bra_prims,
    const GpuShellData* __restrict__ ket_shells,
    const GpuShellPairEntry* __restrict__ ket_pairs,
    const GpuRysPreparedPair* __restrict__ ket_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t n4,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 45 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 79 * cart_stride]
    double* __restrict__ d_out)
{
    __shared__ double s_R[1330];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(10, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart45 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (45u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (79u * cart_stride);
    double* ao78 = xform_tmp + cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBlockTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = bra_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = ket_pairs[task.ket_pair_idx];
        const GpuShellData sa = bra_shells[bp_entry.i];
        const GpuShellData sb = bra_shells[bp_entry.j];
        const GpuShellData sc = ket_shells[kp_entry.i];
        const GpuShellData sd = ket_shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int k = static_cast<int>(threadIdx.x); k < 45 * ncart4; k += kGen4cBlockThreads) {
            cart45[k] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld + 2;
        const GpuRysPreparedPair* b_pp = bra_prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = ket_prims + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 2, lb + 2, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax],
                    s_E_bra[ax]);
            }
            __syncthreads();

            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = k_pp[ik];
                const double pq[3] = {
                    bp.center[0] - kp.center[0],
                    bp.center[1] - kp.center[1],
                    bp.center[2] - kp.center[2],
                };
                if (threadIdx.x == 0) {
                    const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                    const double rho = bp.zeta * kp.zeta * ex41;
                    const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
                    const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                    eval_kernel_terms_core_device(
                        d_terms, nterms, rho, T, L, base_pref,
                        /*apply_hermite_rho_powers=*/true, tables, s_G);
                }
                if (threadIdx.x < 3) {
                    const int ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 2, ld, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                        s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                int b45 = 0;
                for (int p = 0; p < 9; ++p) {
                    for (int q = p; q < 9; ++q, ++b45) {
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        const int pos_p = p / 3, ax_p = p % 3;
                        const int pos_q = q / 3, ax_q = q % 3;
                        if (ax_p == 0) ++dx[pos_p];
                        else if (ax_p == 1) ++dy[pos_p];
                        else ++dz[pos_p];
                        if (ax_q == 0) ++dx[pos_q];
                        else if (ax_q == 1) ++dy[pos_q];
                        else ++dz[pos_q];

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart45 + b45 * ncart4);
                    }
                }
            }
        }

        const int da = sa.dim_out, db = sb.dim_out, dc = sc.dim_out, dd = sd.dim_out;
        const int ao_sz = da * db * dc * dd;

        int b45 = 0;
        for (int p = 0; p < 9; ++p) {
            for (int q = p; q < 9; ++q, ++b45) {
                const double* ao = block_transform_4axis_scaled_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    static_cast<GpuAxisMode>(sc.axis_mode),
                    static_cast<GpuAxisMode>(sd.axis_mode),
                    prescale, *tables.fused_xform,
                    cart45 + b45 * ncart4, xform_tmp);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGen4cBlockThreads) {
                    dst[k] = ao[k];
                }
                __syncthreads();
            }
        }

        auto get_ao = [&](int c1, int c2) -> const double* {
            const int lo = (c1 < c2) ? c1 : c2;
            const int hi = (c1 < c2) ? c2 : c1;
            return ao78 + static_cast<std::size_t>(gpu_tri_index(12, lo, hi)) * ao_sz;
        };
        for (int p = 0; p < 9; ++p) {
            for (int ax2 = 0; ax2 < 3; ++ax2) {
                const int q = 9 + ax2;
                const double* s0 = get_ao(p, 0 + ax2);
                const double* s1 = get_ao(p, 3 + ax2);
                const double* s2 = get_ao(p, 6 + ax2);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGen4cBlockThreads) {
                    dst[k] = -(s0[k] + s1[k] + s2[k]);
                }
            }
        }
        __syncthreads();
        for (int ax1 = 0; ax1 < 3; ++ax1) {
            const int p = 9 + ax1;
            for (int ax2 = ax1; ax2 < 3; ++ax2) {
                const int q = 9 + ax2;
                const double* r0 = get_ao(0 + ax1, q);
                const double* r1 = get_ao(3 + ax1, q);
                const double* r2 = get_ao(6 + ax1, q);
                double* dst = ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += kGen4cBlockThreads) {
                    dst[k] = -(r0[k] + r1[k] + r2[k]);
                }
            }
        }
        __syncthreads();

        const int out_pos_of_can[4] = {
            task.swap_ab ? 1 : 0,
            task.swap_ab ? 0 : 1,
            task.swap_cd ? 3 : 2,
            task.swap_cd ? 2 : 3,
        };
        for (int p = 0; p < 12; ++p) {
            const int out_p = 3 * out_pos_of_can[p / 3] + (p % 3);
            for (int q = p; q < 12; ++q) {
                const int out_q = 3 * out_pos_of_can[q / 3] + (q % 3);
                const int lo = (out_p < out_q) ? out_p : out_q;
                const int hi = (out_p < out_q) ? out_q : out_p;
                const int out_set = gpu_tri_index(12, lo, hi);
                const double* src =
                    ao78 + static_cast<std::size_t>(gpu_tri_index(12, p, q)) * ao_sz;
                double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;

                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                    const int a3 = idx % dd;
                    const int t2 = idx / dd;
                    const int a2 = t2 % dc;
                    const int t1 = t2 / dc;
                    const int a1 = t1 % db;
                    const int a0 = t1 / db;

                    const std::size_t o1 =
                        static_cast<std::size_t>(task.r1 + (task.swap_ab ? a1 : a0));
                    const std::size_t o2 =
                        static_cast<std::size_t>(task.r2 + (task.swap_ab ? a0 : a1));
                    const std::size_t o3 =
                        static_cast<std::size_t>(task.r3 + (task.swap_cd ? a3 : a2));
                    const std::size_t o4 =
                        static_cast<std::size_t>(task.r4 + (task.swap_cd ? a2 : a3));
                    plane[((o1 * n2 + o2) * n3 + o3) * n4 + o4] = src[idx];
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

void general_compute4c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    int s4_begin,
    int s4_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const caller =
        out_is_device ? "libaoint::gpu::compute4c_block_device" : "libaoint::gpu::compute4c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (s1_begin < 0 || s1_end < s1_begin || s1_end > bra_basis.nshells() ||
        s2_begin < 0 || s2_end < s2_begin || s2_end > bra_basis.nshells() ||
        s3_begin < 0 || s3_end < s3_begin || s3_end > ket_basis.nshells() ||
        s4_begin < 0 || s4_end < s4_begin || s4_end > ket_basis.nshells()) {
        throw std::out_of_range(std::string(caller) + ": shell slice out of range");
    }

    const int lim = max_am(d_ord);
    const int req_l = std::max(bra_basis.max_l(), ket_basis.max_l());
    if (req_l > lim) {
        const std::string task = (d_ord == 0) ? "eri" : ("eri" + std::to_string(d_ord));
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(lim + 1),
            static_cast<std::size_t>(req_l));
    }

    const std::size_t nsets = ev.nshellsets();
    const std::size_t n1 = bra_basis.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = bra_basis.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ket_basis.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n4 = ket_basis.shell_range_nbf(s4_begin, s4_end);
    const std::size_t n234 =
        checked_mul_size(n2, checked_mul_size(n3, n4, caller), caller);
    const std::size_t set_vol = checked_mul_size(n1, n234, caller);
    const std::size_t total_elems = checked_mul_size(nsets, set_vol, caller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    const bool same_bk =
        bra_basis.same_shells(ket_basis) && (bra_basis.shell2atom() == ket_basis.shell2atom());
    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();

    const bool want_auto_schwarz = same_bk && (eff_cutoff > 0.0) && definite_sign;
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        bra_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        same_bk ? ext_sb : nullptr,
        want_auto_schwarz ? &eval_auto_pair_schwarz : nullptr,
        0.0, 0.0, 0.0, stream, d_ord, &ev);

    auto& kcache = same_bk ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_bk) {
        kcache.prepare(
            ket_basis, (d_ord == 0) ? ev.precision() : 0.0,
            ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
            /*ext_sb=*/nullptr, /*auto_schwarz=*/nullptr,
            0.0, 0.0, 0.0, stream, d_ord, &ev);
    }

    const bool have_schwarz =
        (eff_cutoff > 0.0) && bcache.cached_has_schwarz && kcache.cached_has_schwarz &&
        (d_ord == 0 ||
         (d_ord == 1 && bcache.cached_has_deriv1_schwarz && kcache.cached_has_deriv1_schwarz) ||
         (d_ord == 2 && bcache.cached_has_deriv2_schwarz && kcache.cached_has_deriv2_schwarz));

    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln_scr =
        (ext_sb == nullptr) && !have_schwarz && (eff_cutoff > 0.0) &&
        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln_scr ? std::log(eff_cutoff) : 0.0;

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf2_0 = (s2_begin < s2_end) ? b_sh2bf[static_cast<std::size_t>(s2_begin)] : 0u;
    const std::size_t bf3_0 = (s3_begin < s3_end) ? k_sh2bf[static_cast<std::size_t>(s3_begin)] : 0u;
    const std::size_t bf4_0 = (s4_begin < s4_end) ? k_sh2bf[static_cast<std::size_t>(s4_begin)] : 0u;

    const int max_nc_b = gpu_ncart(std::max(0, bcache.max_l));
    const int max_nc_k = gpu_ncart(std::max(0, kcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc_b) * max_nc_b * max_nc_k * max_nc_k;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + d_ord)) *
        static_cast<std::size_t>(max_nc_k * max_nc_k);

    std::vector<Gen4cBlockTask> tasks;
    auto run_s1_chunk = [&](int a0, int a1, double* d_target, std::size_t sub_n1) {
        const std::size_t sub_vol = sub_n1 * n234;
        const std::size_t sub_tot = nsets * sub_vol;
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_target, 0, sub_tot * sizeof(double), stream));

        const std::size_t bf1_0 = b_sh2bf[static_cast<std::size_t>(a0)];
        tasks.clear();

        for (int s1 = a0; s1 < a1; ++s1) {
            for (int s2 = s2_begin; s2 < s2_end; ++s2) {
                const int hb = (s1 >= s2) ? s1 : s2;
                const int lb = (s1 >= s2) ? s2 : s1;
                const std::size_t tri_b =
                    static_cast<std::size_t>(hb) * (static_cast<std::size_t>(hb) + 1u) / 2u +
                    static_cast<std::size_t>(lb);
                const int bp_idx = bcache.host_tri_to_pair_idx[tri_b];
                if (bp_idx < 0) continue;
                const GpuShellPairEntry& bp =
                    bcache.host_shell_pairs[static_cast<std::size_t>(bp_idx)];
                const double bra_ln = use_ln_scr
                    ? estimate_pair_ln_scr(
                          bra_basis.shells()[static_cast<std::size_t>(s1)],
                          bra_basis.shells()[static_cast<std::size_t>(s2)],
                          scr_method)
                    : 0.0;
                if (use_ln_scr && bra_ln < ln_cut) continue;

                for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                    for (int s4 = s4_begin; s4 < s4_end; ++s4) {
                        const int hk = (s3 >= s4) ? s3 : s4;
                        const int lk = (s3 >= s4) ? s4 : s3;
                        const std::size_t tri_k =
                            static_cast<std::size_t>(hk) * (static_cast<std::size_t>(hk) + 1u) / 2u +
                            static_cast<std::size_t>(lk);
                        const int kp_idx = kcache.host_tri_to_pair_idx[tri_k];
                        if (kp_idx < 0) continue;
                        const GpuShellPairEntry& kp =
                            kcache.host_shell_pairs[static_cast<std::size_t>(kp_idx)];

                        if (ext_sb != nullptr && same_bk && eff_cutoff > 0.0) {
                            double bnd = 0.0;
                            if (d_ord == 0) {
                                bnd = ext_sb->quartet_bound_d0(s1, s2, s3, s4);
                            } else if (d_ord == 1 && ext_sb->has_deriv1()) {
                                bnd = ext_sb->max_quartet_bound_d1(s1, s2, s3, s4);
                            } else if (d_ord == 2 && ext_sb->has_deriv2()) {
                                bnd = ext_sb->max_quartet_bound_d2(s1, s2, s3, s4);
                            } else {
                                bnd = std::numeric_limits<double>::infinity();
                            }
                            if (bnd * abs_ps < eff_cutoff) continue;
                        } else if (have_schwarz) {
                            double bnd = 0.0;
                            if (d_ord == 0) {
                                bnd = bp.schwarz_norm * kp.schwarz_norm;
                            } else if (d_ord == 1) {
                                bnd = std::max(
                                    bp.max_d1_norm * kp.schwarz_norm,
                                    bp.schwarz_norm * kp.max_d1_norm);
                            } else {
                                bnd = std::max(
                                    {bp.max_d2_norm * kp.schwarz_norm,
                                     bp.max_d1_norm * kp.max_d1_norm,
                                     bp.schwarz_norm * kp.max_d2_norm});
                            }
                            if (bnd * abs_ps < eff_cutoff) continue;
                        } else if (use_ln_scr) {
                            const double ket_ln = estimate_pair_ln_scr(
                                ket_basis.shells()[static_cast<std::size_t>(s3)],
                                ket_basis.shells()[static_cast<std::size_t>(s4)],
                                scr_method);
                            if (!pass_ln_pair(bra_ln, ket_ln, ln_cut)) continue;
                        }

                        Gen4cBlockTask t{};
                        t.bra_pair_idx = bp_idx;
                        t.ket_pair_idx = kp_idx;
                        t.r1 = static_cast<int>(b_sh2bf[static_cast<std::size_t>(s1)] - bf1_0);
                        t.r2 = static_cast<int>(b_sh2bf[static_cast<std::size_t>(s2)] - bf2_0);
                        t.r3 = static_cast<int>(k_sh2bf[static_cast<std::size_t>(s3)] - bf3_0);
                        t.r4 = static_cast<int>(k_sh2bf[static_cast<std::size_t>(s4)] - bf4_0);
                        t.swap_ab = (s1 < s2) ? 1u : 0u;
                        t.swap_cd = (s3 < s4) ? 1u : 0u;
                        tasks.push_back(t);
                    }
                }
            }
        }
        if (tasks.empty()) return;

        GpuScratchScope scope(ws_impl.scratch_arena, stream);
        Gen4cBlockTask* d_t = scope.alloc<Gen4cBlockTask>(tasks.size());
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_t,
            tasks.data(),
            tasks.size() * sizeof(Gen4cBlockTask),
            cudaMemcpyHostToDevice,
            stream));

        if (d_ord == 0) {
            const std::size_t per_blk = max_y_stride + 2u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart = scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);
            double* d_xform = scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);

            gen_4c_block_d0_kernel<<<blocks, kGen4cBlockThreads, 0, stream>>>(
                d_t, static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4,
                d_vrr, max_y_stride,
                d_cart, max_ncart4,
                d_xform,
                d_target);
        } else if (d_ord == 1) {
            const std::size_t per_blk = max_y_stride + 11u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                scope.alloc<double>(static_cast<std::size_t>(blocks) * 9u * max_ncart4);
            double* d_xform =
                scope.alloc<double>(static_cast<std::size_t>(blocks) * 2u * max_ncart4);

            gen_4c_block_d1_kernel<<<blocks, kGen4cBlockThreads, 0, stream>>>(
                d_t, static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4, sub_vol,
                d_vrr, max_y_stride,
                d_cart, max_ncart4,
                d_xform,
                d_target);
        } else {
            const std::size_t per_blk = max_y_stride + 124u * max_ncart4;
            const unsigned int blocks =
                choose_bounded_blocks(tasks.size(), ws_impl.multi_processor_count, per_blk);
            double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
            double* d_cart =
                scope.alloc<double>(static_cast<std::size_t>(blocks) * 45u * max_ncart4);
            double* d_xform =
                scope.alloc<double>(static_cast<std::size_t>(blocks) * 79u * max_ncart4);

            gen_4c_block_d2_kernel<<<blocks, kGen4cBlockThreads, 0, stream>>>(
                d_t, static_cast<int>(tasks.size()),
                bcache.d_shells.data(), bcache.d_shell_pairs.data(), bcache.d_prim_pairs.data(),
                kcache.d_shells.data(), kcache.d_shell_pairs.data(), kcache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                n2, n3, n4, sub_vol,
                d_vrr, max_y_stride,
                d_cart, max_ncart4,
                d_xform,
                d_target);
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    };

    if (out_is_device) {
        run_s1_chunk(s1_begin, s1_end, out_or_d_out, n1);
        return;
    }

    if (total_elems <= kMaxGen4cChunkDoubles) {
        GpuScratchScope out_scope(ws_impl.scratch_arena, stream);
        double* d_out = out_scope.alloc<double>(total_elems);
        run_s1_chunk(s1_begin, s1_end, d_out, n1);
        out_scope.copy_d2h(out_or_d_out, d_out, total_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    int a0 = s1_begin;
    std::size_t n1_cursor = 0;
    while (a0 < s1_end) {
        int a1 = a0;
        std::size_t sub_n1 = 0;
        while (a1 < s1_end) {
            const std::size_t sz = bra_basis.shell_size(a1);
            if (a1 > a0 && nsets * (sub_n1 + sz) * n234 > kMaxGen4cChunkDoubles) break;
            sub_n1 += sz;
            ++a1;
        }
        const std::size_t sub_vol = sub_n1 * n234;
        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_out = chunk_scope.alloc<double>(nsets * sub_vol);
        run_s1_chunk(a0, a1, d_out, sub_n1);
        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * set_vol + n1_cursor * n234,
                d_out + s * sub_vol,
                sub_vol * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n1_cursor += sub_n1;
        a0 = a1;
    }
}

}  // namespace libaoint::gpu::detail
