// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU evaluators, Fock & nuclear derivative contractions, skeleton
// Fock response builders, and 2-/4-index AO->MO transforms for 4-centre
// (`BraKet::xx_xx`) general isotropic two-body operators.

#include "general_2body_kernels.cuh"

#include "ao_transform.cuh"
#include "deriv_driver_common.hpp"
#include "driver_common.hpp"
#include "libaoint/config.h"
#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"
#include "libaoint/schwarz.h"
#include "linalg.cuh"
#include "workspace_gpu.hpp"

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

struct Gen4cBraBatchMeta {
    int sh_i = 0;
    int sh_j = 0;
    int off_i = 0;
    int off_j = 0;
    int dim_i = 0;
    int dim_j = 0;
    int ab_base = 0;
};

struct Gen4cMoStage1Task {
    int bra_pair_idx = 0;
    int ket_pair_idx = 0;
    int ab_base = 0;
    int pad = 0;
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

// ---------------------------------------------------------------------------
// 4c `contract_fock*` / `contract_fock_batch*` Screening & Evaluation Kernels
// ---------------------------------------------------------------------------
__global__ void gen_fock_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double host_global_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    bool want_j,
    bool want_k,
    bool use_schwarz,
    bool is_deriv1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    if (use_schwarz && !is_deriv1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * bra_d_max < eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz && eff_cutoff > 0.0) {
        if (!is_deriv1) {
            if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * dfac < eff_cutoff) return;
        } else {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            const double q_bnd = (c1 > c2) ? c1 : c2;
            if (q_bnd * abs_ps * dfac < (eff_cutoff / 3.0)) return;
        }
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_batch_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ J_batch,
    double* __restrict__ K_batch)
{
    __shared__ double s_R[2925];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld;
    const int zero4[4] = {0, 0, 0, 0};
    const std::size_t mat_elems = nbf * nbf;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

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

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double* eri_ao = block_transform_4axis_scaled_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            deg * prescale, *tables.fused_xform, cart0, cart1);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym = (d_sym_flags[dm] != 0u);
            double* J = (J_batch != nullptr) ? (J_batch + dm * mat_elems) : nullptr;
            double* K = (K_batch != nullptr) ? (K_batch + dm * mat_elems) : nullptr;

            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                const int d_c = idx % dd;
                const int t2 = idx / dd;
                const int c_c = t2 % dc;
                const int t1 = t2 / dc;
                const int b_c = t1 % db;
                const int a_c = t1 / db;

                scatter_fock_element_atomic_device(
                    nbf,
                    off_i + static_cast<std::size_t>(a_c),
                    off_j + static_cast<std::size_t>(b_c),
                    off_k + static_cast<std::size_t>(c_c),
                    off_l + static_cast<std::size_t>(d_c),
                    eri_ao[idx], D, d_is_sym, J, K, nullptr);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_2body_deriv1*` & `contract_2body_deriv2*` (RHF / UHF) Kernels
// ---------------------------------------------------------------------------
__global__ void gen_energy_deriv_screen_bucket_window_kernel(
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    int nshells,
    const double* __restrict__ pair_l1,
    double abs_j_scale,
    double abs_k_scale,
    bool use_schwarz_deriv,
    int deriv_order,
    double half_eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    if (bp.tri_idx < bra_pair_begin || bp.tri_idx >= bra_pair_end) return;

    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    if (ai >= 0 &&
        ai == shells[bp.j].atom &&
        ai == shells[kp.i].atom &&
        ai == shells[kp.j].atom) {
        return;
    }

    const double l1_bnd = gpu_energy_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, abs_j_scale, abs_k_scale);
    if (!(l1_bnd > 0.0)) return;

    if (use_schwarz_deriv && half_eff_cutoff > 0.0) {
        double q_bnd = 0.0;
        if (deriv_order == 1) {
            const double c1 = bp.max_d1_norm * kp.schwarz_norm;
            const double c2 = bp.schwarz_norm * kp.max_d1_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
        } else {
            const double c1 = bp.max_d2_norm * kp.schwarz_norm;
            const double c2 = bp.max_d1_norm * kp.max_d1_norm;
            const double c3 = bp.schwarz_norm * kp.max_d2_norm;
            q_bnd = (c1 > c2) ? c1 : c2;
            if (c3 > q_bnd) q_bnd = c3;
        }
        if (q_bnd * abs_ps * l1_bnd < half_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_deriv1_uhf_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_grad)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen4cBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = block_transform_4axis_transpose_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double slot_grad[3][3]{};
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int e_ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 1, lb + 1,
                    bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                    s_E_bra[e_ax]);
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
                    const int e_ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 1, ld + 1,
                        kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                        s_E_ket[e_ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int u = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        for (int idx = static_cast<int>(threadIdx.x);
                             idx < ncart4;
                             idx += kGen4cBlockThreads) {
                            deriv_cart[idx] = 0.0;
                        }
                        __syncthreads();

                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);

                        double partial = 0.0;
                        for (int idx = static_cast<int>(threadIdx.x);
                             idx < ncart4;
                             idx += kGen4cBlockThreads) {
                            partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
                        }
                        s_red[threadIdx.x] = partial;
                        __syncthreads();
                        for (int stride = kGen4cBlockThreads >> 1; stride > 0; stride >>= 1) {
                            if (static_cast<int>(threadIdx.x) < stride) {
                                s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                            }
                            __syncthreads();
                        }
                        if (threadIdx.x == 0) {
                            slot_grad[u][ax] += s_red[0];
                        }
                        __syncthreads();
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            double skip_g[3]{0.0, 0.0, 0.0};
            for (int g = 0; g < plan.group_count; ++g) {
                const int slot = plan.compact_slot_of_group[g];
                if (slot < 0) continue;
                const int atom = plan.atom_of_group[g];
                for (int ax = 0; ax < 3; ++ax) {
                    const double val = slot_grad[slot][ax];
                    skip_g[ax] -= val;
                    if (atom >= 0 && atom < natoms) {
                        gpu_atomic_add_f64(d_grad + 3 * atom + ax, val);
                    }
                }
            }
            if (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count) {
                const int skip_atom = plan.atom_of_group[plan.skipped_group];
                if (skip_atom >= 0 && skip_atom < natoms) {
                    for (int ax = 0; ax < 3; ++ax) {
                        gpu_atomic_add_f64(d_grad + 3 * skip_atom + ax, skip_g[ax]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_deriv2_uhf_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ D_alpha,
    const double* __restrict__ D_beta,
    const std::uint8_t* __restrict__ d_sym_flags,
    double j_scale,
    double k_scale,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 2 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * cart_stride]
    double* __restrict__ d_hess)
{
    __shared__ double s_R[1330];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen4cBlockThreads];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 2, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* w_buf0 =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* w_buf1 = w_buf0 + cart_stride;
    double* deriv_cart =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 2;
    const bool da_sym = (d_sym_flags[0] != 0u);
    const bool db_sym = (D_beta != nullptr) ? (d_sym_flags[1] != 0u) : true;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv2Plan plan = make_quartet_deriv2_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const double mult = gpu_canonical_multiplicity(i, j, k, l);
        const double c_j = 0.5 * mult * j_scale;
        const double c_k_sym = -0.25 * mult * k_scale;
        const double c_k_gen = -0.125 * mult * k_scale;
        const bool has_j = (c_j != 0.0);
        const bool has_k = (k_scale != 0.0);

        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
            const int d_c = idx % dd;
            const int t2 = idx / dd;
            const int c_c = t2 % dc;
            const int t1 = t2 / dc;
            const int b_c = t1 % db;
            const int a_c = t1 / db;

            w_buf0[idx] = compute_uhf_quartet_energy_weight_elem_device(
                nbf,
                static_cast<std::size_t>(si.bf_offset + a_c),
                static_cast<std::size_t>(sj.bf_offset + b_c),
                static_cast<std::size_t>(sk.bf_offset + c_c),
                static_cast<std::size_t>(sl.bf_offset + d_c),
                D_alpha, da_sym, D_beta, db_sym,
                c_j, c_k_sym, c_k_gen, has_j, has_k);
        }
        __syncthreads();

        const double* W_cart = block_transform_4axis_transpose_device(
            la, lb, lc, ld,
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
            prescale, *tables.fused_xform, w_buf0, w_buf1);

        double h_kept_3x3[3][3][3][3]{};  // [u][v][ax1][ax2]
        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int e_ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + 2, lb + 2,
                    bp.half_inv, bp.minus_first[e_ax], bp.minus_second[e_ax],
                    s_E_bra[e_ax]);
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
                    const int e_ax = static_cast<int>(threadIdx.x);
                    build_gen_hermite_e_axis_device(
                        lc + 2, ld + 2,
                        kp.half_inv, kp.minus_first[e_ax], kp.minus_second[e_ax],
                        s_E_ket[e_ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m1 = 0; m1 < plan.n_act_pos; ++m1) {
                    const int pos1 = plan.act_pos[m1];
                    const int u1 = plan.act_slot[m1];
                    for (int m2 = m1; m2 < plan.n_act_pos; ++m2) {
                        const int pos2 = plan.act_pos[m2];
                        const int u2 = plan.act_slot[m2];
                        for (int ax1 = 0; ax1 < 3; ++ax1) {
                            const int ax2_start = (m1 == m2) ? ax1 : 0;
                            for (int ax2 = ax2_start; ax2 < 3; ++ax2) {
                                for (int idx = static_cast<int>(threadIdx.x);
                                     idx < ncart4;
                                     idx += kGen4cBlockThreads) {
                                    deriv_cart[idx] = 0.0;
                                }
                                __syncthreads();

                                int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                                if (ax1 == 0) ++dx[pos1];
                                else if (ax1 == 1) ++dy[pos1];
                                else ++dz[pos1];
                                if (ax2 == 0) ++dx[pos2];
                                else if (ax2 == 1) ++dy[pos2];
                                else ++dz[pos2];

                                accumulate_general_4c_single_deriv_cart_block_device(
                                    la, lb, lc, ld, dx, dy, dz,
                                    bp.two_alpha_a, bp.two_alpha_b,
                                    kp.two_alpha_a, kp.two_alpha_b,
                                    s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, deriv_cart);

                                double partial = 0.0;
                                for (int idx = static_cast<int>(threadIdx.x);
                                     idx < ncart4;
                                     idx += kGen4cBlockThreads) {
                                    partial = std::fma(W_cart[idx], deriv_cart[idx], partial);
                                }
                                s_red[threadIdx.x] = partial;
                                __syncthreads();
                                for (int stride = kGen4cBlockThreads >> 1;
                                     stride > 0;
                                     stride >>= 1) {
                                    if (static_cast<int>(threadIdx.x) < stride) {
                                        s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                                    }
                                    __syncthreads();
                                }
                                if (threadIdx.x == 0) {
                                    const double val = s_red[0];
                                    if (m1 == m2) {
                                        h_kept_3x3[u1][u1][ax1][ax2] += val;
                                        if (ax1 != ax2) h_kept_3x3[u1][u1][ax2][ax1] += val;
                                    } else if (u1 == u2) {
                                        h_kept_3x3[u1][u1][ax1][ax2] += val;
                                        h_kept_3x3[u1][u1][ax2][ax1] += val;
                                    } else if (u1 < u2) {
                                        h_kept_3x3[u1][u2][ax1][ax2] += val;
                                    } else {
                                        h_kept_3x3[u2][u1][ax2][ax1] += val;
                                    }
                                }
                                __syncthreads();
                            }
                        }
                    }
                }
            }
        }

        if (threadIdx.x == 0) {
            double kept_hess[kMaxDeriv2KeptTri]{};
            int out = 0;
            for (int u = 0; u < plan.kept_group_count; ++u) {
                kept_hess[out + 0] = h_kept_3x3[u][u][0][0];
                kept_hess[out + 1] = h_kept_3x3[u][u][0][1];
                kept_hess[out + 2] = h_kept_3x3[u][u][0][2];
                kept_hess[out + 3] = h_kept_3x3[u][u][1][1];
                kept_hess[out + 4] = h_kept_3x3[u][u][1][2];
                kept_hess[out + 5] = h_kept_3x3[u][u][2][2];
                out += 6;
                for (int v = u + 1; v < plan.kept_group_count; ++v) {
                    for (int ax1 = 0; ax1 < 3; ++ax1) {
                        for (int ax2 = 0; ax2 < 3; ++ax2) {
                            kept_hess[out + 3 * ax1 + ax2] = h_kept_3x3[u][v][ax1][ax2];
                        }
                    }
                    out += 9;
                }
            }
            finalize_and_scatter_quartet_deriv2_device(plan, kept_hess, natoms, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_fock_deriv1*` & `contract_fock_deriv1_batch*` General Kernel
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_deriv1_batch_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ndens,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const double* __restrict__ D_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ J_sub_batch,            // [ndens, sub_nc, nbf, nbf]
    double* __restrict__ K_sub_batch)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart_kept =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* ao_skip = xform_tmp + cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const std::size_t sub_nc = sub_c1 - sub_c0;
    const std::size_t mat_elems = nbf * nbf;
    const std::size_t dens_out_stride = sub_nc * mat_elems;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
            atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
            continue;
        }
        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool need_skip[3]{false, false, false};
        bool scatter_kept[3][3]{};
        bool need_ao_kept[3][3]{};
        bool any_needed = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (skip_atom >= 0) {
                const auto xs = static_cast<std::size_t>(3 * skip_atom + ax);
                need_skip[ax] = (xs >= sub_c0 && xs < sub_c1);
            }
            for (int s = 0; s < n_kept; ++s) {
                if (atom_of_slot[s] >= 0) {
                    const auto xk = static_cast<std::size_t>(3 * atom_of_slot[s] + ax);
                    scatter_kept[s][ax] = (xk >= sub_c0 && xk < sub_c1);
                }
                need_ao_kept[s][ax] = scatter_kept[s][ax] || need_skip[ax];
                if (need_ao_kept[s][ax]) any_needed = true;
            }
        }
        if (!any_needed) continue;

        for (int idx = static_cast<int>(threadIdx.x);
             idx < 3 * n_kept * ncart4;
             idx += kGen4cBlockThreads) {
            cart_kept[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + static_cast<int>(plan.ext_pos[0]),
                    lb + static_cast<int>(plan.ext_pos[1]),
                    bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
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
                        lc + static_cast<int>(plan.ext_pos[2]),
                        ld + static_cast<int>(plan.ext_pos[3]),
                        kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int s = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        if (!need_ao_kept[s][ax]) continue;
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart_kept + (3 * s + ax) * ncart4);
                    }
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        auto scatter_plane_all_dens = [&](std::size_t rel_x, const double* eri_ao) {
            for (std::size_t dm = 0; dm < ndens; ++dm) {
                const double* D = D_batch + dm * mat_elems;
                const bool d_is_sym = (d_sym_flags[dm] != 0u);
                double* J = (J_sub_batch != nullptr)
                                ? (J_sub_batch + dm * dens_out_stride + rel_x * mat_elems)
                                : nullptr;
                double* K = (K_sub_batch != nullptr)
                                ? (K_sub_batch + dm * dens_out_stride + rel_x * mat_elems)
                                : nullptr;

                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                    const int d_c = idx % dd;
                    const int t2 = idx / dd;
                    const int c_c = t2 % dc;
                    const int t1 = t2 / dc;
                    const int b_c = t1 % db;
                    const int a_c = t1 / db;

                    scatter_fock_element_atomic_device(
                        nbf,
                        off_i + static_cast<std::size_t>(a_c),
                        off_j + static_cast<std::size_t>(b_c),
                        off_k + static_cast<std::size_t>(c_c),
                        off_l + static_cast<std::size_t>(d_c),
                        eri_ao[idx], D, d_is_sym, J, K, nullptr);
                }
            }
        };

        for (int ax = 0; ax < 3; ++ax) {
            if (need_skip[ax]) {
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                    ao_skip[idx] = 0.0;
                }
                __syncthreads();
            }
            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;
                const double* ao = block_transform_4axis_scaled_device(
                    la, lb, lc, ld,
                    static_cast<GpuAxisMode>(si.axis_mode),
                    static_cast<GpuAxisMode>(sj.axis_mode),
                    static_cast<GpuAxisMode>(sk.axis_mode),
                    static_cast<GpuAxisMode>(sl.axis_mode),
                    deg * prescale, *tables.fused_xform,
                    cart_kept + (3 * s + ax) * ncart4, xform_tmp);
                if (scatter_kept[s][ax]) {
                    scatter_plane_all_dens(
                        static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0, ao);
                }
                if (need_skip[ax]) {
                    for (int idx = static_cast<int>(threadIdx.x);
                         idx < ao_sz;
                         idx += kGen4cBlockThreads) {
                        ao_skip[idx] -= ao[idx];
                    }
                    __syncthreads();
                }
            }
            if (need_skip[ax]) {
                scatter_plane_all_dens(
                    static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0, ao_skip);
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_fock_deriv1_vjp*` General Non-RSH Screening & Evaluation Kernels
// Static shared memory <= 35,288 B (34.46 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ void gen_build_vjp_coord_envelope_kernel(
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ d_v_batch,
    double* __restrict__ d_v_env,
    double* __restrict__ d_v_max)
{
    __shared__ double s_max[256];
    const int tid = static_cast<int>(threadIdx.x);
    double local_max = 0.0;
    for (std::size_t x = static_cast<std::size_t>(tid); x < ncoords; x += 256u) {
        double m = 0.0;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double val = std::abs(d_v_batch[dm * ncoords + x]);
            if (!std::isfinite(val) || val > m) m = val;
        }
        d_v_env[x] = m;
        if (!std::isfinite(m) || m > local_max) local_max = m;
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double a = s_max[tid];
            const double b = s_max[tid + stride];
            if (!std::isfinite(b) || b > a) s_max[tid] = b;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_v_max = s_max[0];
    }
}

__global__ void gen_fock_deriv1_vjp_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double host_global_l1_max,
    const double* __restrict__ d_global_l1_max_opt,
    const double* __restrict__ d_v_env,
    const double* __restrict__ d_v_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double eff_cutoff,
    double abs_ps,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const double global_l1_max =
        (d_global_l1_max_opt != nullptr) ? (*d_global_l1_max_opt) : host_global_l1_max;
    if (!(global_l1_max > 0.0)) return;
    const double v_max = *d_v_max;
    if (v_max == 0.0) return;

    const int bp_idx = bra_bucket_off + bra_win_begin + (idx / ket_win_count);
    const int kp_idx = ket_bucket_off + ket_win_begin + (idx % ket_win_count);

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai == aj && aj == ak && ak == al) return;
    if (ai < 0 && aj < 0 && ak < 0 && al < 0) return;

    const int atoms[4] = {ai, aj, ak, al};
    double v_quartet_l1 = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto base = static_cast<std::size_t>(3 * a);
            v_quartet_l1 += d_v_env[base + 0u] + d_v_env[base + 1u] + d_v_env[base + 2u];
        }
    }
    if (v_quartet_l1 == 0.0) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz_d1 && eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bnd = (c1 > c2) ? c1 : c2;
        if (q_bnd * v_quartet_l1 * abs_ps * dfac < eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_fock_deriv1_vjp_batch_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    int la, int lb, int lc, int ld,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t ncoords,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    const double* __restrict__ v_coords_batch,
    const std::uint8_t* __restrict__ d_sym_flags,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,    // [gridDim.x * 9 * cart_stride]
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,   // [gridDim.x * 2 * cart_stride]
    double* __restrict__ J_vjp_batch,            // [ndens, nbf, nbf]
    double* __restrict__ K_vjp_batch)
{
    __shared__ double s_R[2024];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0u) return;

    const auto& H = *tables.hermite24;
    init_hermite_tuv_lookup_block_device(la + lb + 1, H, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart_kept =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * (9u * cart_stride);
    double* xform_tmp =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * (2u * cart_stride);
    double* dir_cart = xform_tmp + cart_stride;

    const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
    const int L = la + lb + lc + ld + 1;
    const std::size_t mat_elems = nbf * nbf;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i, j = bp_entry.j;
        const int k = kp_entry.i, l = kp_entry.j;
        const GpuShellData si = shells[i];
        const GpuShellData sj = shells[j];
        const GpuShellData sk = shells[k];
        const GpuShellData sl = shells[l];

        const int atoms[4] = {si.atom, sj.atom, sk.atom, sl.atom};
        if (atoms[0] == atoms[1] && atoms[1] == atoms[2] && atoms[2] == atoms[3]) continue;
        if (atoms[0] < 0 && atoms[1] < 0 && atoms[2] < 0 && atoms[3] < 0) continue;

        const int l_arr[4] = {la, lb, lc, ld};
        const GpuQuartetDeriv1Plan plan = make_quartet_deriv1_plan_device(atoms, l_arr);
        if (plan.group_count <= 1 || plan.n_act_pos <= 0) continue;

        const int n_kept = plan.group_count - 1;
        int atom_of_slot[3]{-1, -1, -1};
        for (int g = 0; g < plan.group_count; ++g) {
            const int slot = plan.compact_slot_of_group[g];
            if (slot >= 0 && slot < 3) atom_of_slot[slot] = plan.atom_of_group[g];
        }
        const int skip_atom =
            (plan.skipped_group >= 0 && plan.skipped_group < plan.group_count)
                ? plan.atom_of_group[plan.skipped_group]
                : -1;

        bool need_cart_kept[3][3]{};
        bool any_needed = false;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    if (vs != vskip) {
                        need_cart_kept[s][ax] = true;
                        any_needed = true;
                    }
                }
            }
        }
        if (!any_needed) continue;

        for (int idx = static_cast<int>(threadIdx.x);
             idx < 3 * n_kept * ncart4;
             idx += kGen4cBlockThreads) {
            cart_kept[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* b_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = b_pp[ib];
            if (threadIdx.x < 3) {
                const int ax = static_cast<int>(threadIdx.x);
                build_gen_hermite_e_axis_device(
                    la + static_cast<int>(plan.ext_pos[0]),
                    lb + static_cast<int>(plan.ext_pos[1]),
                    bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], s_E_bra[ax]);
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
                        lc + static_cast<int>(plan.ext_pos[2]),
                        ld + static_cast<int>(plan.ext_pos[3]),
                        kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
                }
                __syncthreads();

                eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

                for (int m = 0; m < plan.n_act_pos; ++m) {
                    const int pos = plan.act_pos[m];
                    const int s = plan.act_slot[m];
                    for (int ax = 0; ax < 3; ++ax) {
                        if (!need_cart_kept[s][ax]) continue;
                        int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                        if (ax == 0) dx[pos] = 1;
                        else if (ax == 1) dy[pos] = 1;
                        else dz[pos] = 1;

                        accumulate_general_4c_single_deriv_cart_block_device(
                            la, lb, lc, ld, dx, dy, dz,
                            bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                            s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                            cart_kept + (3 * s + ax) * ncart4);
                    }
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const int da = si.dim_out, db = sj.dim_out, dc = sk.dim_out, dd = sl.dim_out;
        const int ao_sz = da * db * dc * dd;
        const auto off_i = static_cast<std::size_t>(si.bf_offset);
        const auto off_j = static_cast<std::size_t>(sj.bf_offset);
        const auto off_k = static_cast<std::size_t>(sk.bf_offset);
        const auto off_l = static_cast<std::size_t>(sl.bf_offset);

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double* v_dm = v_coords_batch + dm * ncoords;
            double w[3][3]{};
            bool dm_active = false;
            for (int s = 0; s < n_kept; ++s) {
                for (int ax = 0; ax < 3; ++ax) {
                    const double vs =
                        (atom_of_slot[s] >= 0) ? gpu_ldg(v_dm + 3 * atom_of_slot[s] + ax) : 0.0;
                    const double vskip =
                        (skip_atom >= 0) ? gpu_ldg(v_dm + 3 * skip_atom + ax) : 0.0;
                    w[s][ax] = vs - vskip;
                    if (w[s][ax] != 0.0) dm_active = true;
                }
            }
            if (!dm_active) continue;

            for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
                double acc = 0.0;
                for (int s = 0; s < n_kept; ++s) {
                    for (int ax = 0; ax < 3; ++ax) {
                        const double ws = w[s][ax];
                        if (ws != 0.0) {
                            acc = std::fma(ws, cart_kept[(3 * s + ax) * ncart4 + idx], acc);
                        }
                    }
                }
                dir_cart[idx] = acc;
            }
            __syncthreads();

            const double* ao = block_transform_4axis_scaled_device(
                la, lb, lc, ld,
                static_cast<GpuAxisMode>(si.axis_mode),
                static_cast<GpuAxisMode>(sj.axis_mode),
                static_cast<GpuAxisMode>(sk.axis_mode),
                static_cast<GpuAxisMode>(sl.axis_mode),
                deg * prescale, *tables.fused_xform,
                dir_cart, xform_tmp);

            const double* D = D_batch + dm * mat_elems;
            const bool d_is_sym = (d_sym_flags[dm] != 0u);
            double* J = (J_vjp_batch != nullptr) ? (J_vjp_batch + dm * mat_elems) : nullptr;
            double* K = (K_vjp_batch != nullptr) ? (K_vjp_batch + dm * mat_elems) : nullptr;

            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen4cBlockThreads) {
                const int d_c = idx % dd;
                const int t2 = idx / dd;
                const int c_c = t2 % dc;
                const int t1 = t2 / dc;
                const int b_c = t1 % db;
                const int a_c = t1 / db;

                scatter_fock_element_atomic_device(
                    nbf,
                    off_i + static_cast<std::size_t>(a_c),
                    off_j + static_cast<std::size_t>(b_c),
                    off_k + static_cast<std::size_t>(c_c),
                    off_l + static_cast<std::size_t>(d_c),
                    ao[idx], D, d_is_sym, J, K, nullptr);
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 4c `contract_4c_half_transform*` & `contract_4c_mo_transform*` Stage Kernels
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen4cBlockThreads) void gen_4c_mo_stage1_kernel(
    const Gen4cMoStage1Task* __restrict__ tasks,
    int num_tasks,
    const GpuShellData* __restrict__ shells,
    const GpuShellPairEntry* __restrict__ pairs,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    const double* __restrict__ C3_sub,
    std::size_t r_len,
    std::size_t nbf,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_Q1)  // [batch_ab_nbf, r_len, nbf]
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
        const Gen4cMoStage1Task task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = pairs[task.ket_pair_idx];

        const GpuShellData sa = shells[bp_entry.i];
        const GpuShellData sb = shells[bp_entry.j];
        const GpuShellData sc = shells[kp_entry.i];
        const GpuShellData sd = shells[kp_entry.j];

        const int la = sa.l, lb = sb.l, lc = sc.l, ld = sd.l;
        const int ncart4 = gpu_ncart(la) * gpu_ncart(lb) * gpu_ncart(lc) * gpu_ncart(ld);
        for (int idx = static_cast<int>(threadIdx.x); idx < ncart4; idx += kGen4cBlockThreads) {
            cart0[idx] = 0.0;
        }
        __syncthreads();

        const int L = la + lb + lc + ld;
        const GpuRysPreparedPair* b_pp = prims + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* k_pp = prims + kp_entry.prim_pair_offset;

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

        const int dab = sa.dim_out * sb.dim_out;
        const int dc = sc.dim_out;
        const int dd = sd.dim_out;
        const auto off_k = static_cast<std::size_t>(sc.bf_offset);
        const auto off_l = static_cast<std::size_t>(sd.bf_offset);
        const bool same_kl = (kp_entry.i == kp_entry.j);
        const std::size_t rn_stride = r_len * nbf;

        const std::size_t work1 = static_cast<std::size_t>(dab) * r_len * static_cast<std::size_t>(dd);
        for (std::size_t w = threadIdx.x; w < work1; w += kGen4cBlockThreads) {
            const int d_c = static_cast<int>(w % static_cast<std::size_t>(dd));
            const std::size_t tmp = w / static_cast<std::size_t>(dd);
            const std::size_t r = tmp % r_len;
            const int ab = static_cast<int>(tmp / r_len);

            double acc = 0.0;
            const double* ao_ab = ao + ab * (dc * dd);
            for (int c_c = 0; c_c < dc; ++c_c) {
                acc = std::fma(
                    ao_ab[c_c * dd + d_c],
                    C3_sub[(off_k + static_cast<std::size_t>(c_c)) * r_len + r],
                    acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    d_Q1 + static_cast<std::size_t>(task.ab_base + ab) * rn_stride +
                        r * nbf + (off_l + static_cast<std::size_t>(d_c)),
                    acc);
            }
        }
        if (!same_kl) {
            const std::size_t work2 =
                static_cast<std::size_t>(dab) * r_len * static_cast<std::size_t>(dc);
            for (std::size_t w = threadIdx.x; w < work2; w += kGen4cBlockThreads) {
                const int c_c = static_cast<int>(w % static_cast<std::size_t>(dc));
                const std::size_t tmp = w / static_cast<std::size_t>(dc);
                const std::size_t r = tmp % r_len;
                const int ab = static_cast<int>(tmp / r_len);

                double acc2 = 0.0;
                const double* ao_ab = ao + ab * (dc * dd);
                for (int d_c = 0; d_c < dd; ++d_c) {
                    acc2 = std::fma(
                        ao_ab[c_c * dd + d_c],
                        C3_sub[(off_l + static_cast<std::size_t>(d_c)) * r_len + r],
                        acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(
                        d_Q1 + static_cast<std::size_t>(task.ab_base + ab) * rn_stride +
                            r * nbf + (off_k + static_cast<std::size_t>(c_c)),
                        acc2);
                }
            }
        }
        __syncthreads();
    }
}

// Unpacks `d_H_tilde [batch_ab_nbf, r_len, s_len]` (produced by `launch_gpu_dgemm`)
// directly into `d_half_out [bra_sub_nbf, nbf, nmo_ket1, nmo_ket2]`.
__global__ void gen_4c_half_unpack_kernel(
    const Gen4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ d_H_tilde,  // [batch_ab_nbf, r_len, s_len]
    std::size_t nbf,
    std::size_t bra_bf0,
    std::size_t bra_bf_end,
    std::size_t nmo_ket1,
    std::size_t nmo_ket2,
    std::size_t r0,
    std::size_t r_len,
    std::size_t s0,
    std::size_t s_len,
    double* __restrict__ d_half_out)       // [bra_sub_nbf, nbf, nmo_ket1, nmo_ket2]
{
    const std::size_t rs_len = r_len * s_len;
    const std::size_t ket_stride = nmo_ket1 * nmo_ket2;

    for (int m_idx = static_cast<int>(blockIdx.x);
         m_idx < n_metas;
         m_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBraBatchMeta meta = metas[m_idx];
        const int dab = meta.dim_i * meta.dim_j;
        const std::size_t total = static_cast<std::size_t>(dab) * rs_len;

        for (std::size_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const std::size_t s = idx % s_len;
            const std::size_t tmp = idx / s_len;
            const std::size_t r = tmp % r_len;
            const int ab = static_cast<int>(tmp / r_len);
            const int a_ao = ab / meta.dim_j;
            const int b_ao = ab % meta.dim_j;

            const double val =
                d_H_tilde[(static_cast<std::size_t>(meta.ab_base + ab) * r_len + r) * s_len + s];
            const std::size_t mu = static_cast<std::size_t>(meta.off_i + a_ao);
            const std::size_t nu = static_cast<std::size_t>(meta.off_j + b_ao);
            const std::size_t rs_out = (r0 + r) * nmo_ket2 + (s0 + s);

            if (mu >= bra_bf0 && mu < bra_bf_end) {
                d_half_out[((mu - bra_bf0) * nbf + nu) * ket_stride + rs_out] = val;
            }
            if (meta.sh_i != meta.sh_j && nu >= bra_bf0 && nu < bra_bf_end) {
                d_half_out[((nu - bra_bf0) * nbf + mu) * ket_stride + rs_out] = val;
            }
        }
    }
}

__global__ void gen_4c_mo_stage3_kernel(
    const Gen4cBraBatchMeta* __restrict__ metas,
    int n_metas,
    const double* __restrict__ d_H_tilde,  // [batch_ab_nbf, r_len * s_len]
    const double* __restrict__ d_C1_sub,   // [nbf, p_len]
    std::size_t nbf,
    std::size_t p_len,
    std::size_t rs_len,
    double* __restrict__ d_V)              // [p_len * rs_len, nbf]
{
    const std::size_t prs_len = p_len * rs_len;
    for (int m_idx = static_cast<int>(blockIdx.x);
         m_idx < n_metas;
         m_idx += static_cast<int>(gridDim.x)) {
        const Gen4cBraBatchMeta meta = metas[m_idx];

        const std::size_t tot1 = prs_len * static_cast<std::size_t>(meta.dim_j);
        for (std::size_t idx = threadIdx.x; idx < tot1; idx += blockDim.x) {
            const int b_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_j));
            const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_j);
            const std::size_t p = prs / rs_len;
            const std::size_t rs = prs % rs_len;

            double acc = 0.0;
            for (int a_ao = 0; a_ao < meta.dim_i; ++a_ao) {
                const auto ab = static_cast<std::size_t>(meta.ab_base + a_ao * meta.dim_j + b_ao);
                acc = std::fma(
                    d_C1_sub[static_cast<std::size_t>(meta.off_i + a_ao) * p_len + p],
                    d_H_tilde[ab * rs_len + rs],
                    acc);
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    d_V + prs * nbf + static_cast<std::size_t>(meta.off_j + b_ao), acc);
            }
        }

        if (meta.sh_i != meta.sh_j) {
            const std::size_t tot2 = prs_len * static_cast<std::size_t>(meta.dim_i);
            for (std::size_t idx = threadIdx.x; idx < tot2; idx += blockDim.x) {
                const int a_ao = static_cast<int>(idx % static_cast<std::size_t>(meta.dim_i));
                const std::size_t prs = idx / static_cast<std::size_t>(meta.dim_i);
                const std::size_t p = prs / rs_len;
                const std::size_t rs = prs % rs_len;

                double acc2 = 0.0;
                for (int b_ao = 0; b_ao < meta.dim_j; ++b_ao) {
                    const auto ab =
                        static_cast<std::size_t>(meta.ab_base + a_ao * meta.dim_j + b_ao);
                    acc2 = std::fma(
                        d_C1_sub[static_cast<std::size_t>(meta.off_j + b_ao) * p_len + p],
                        d_H_tilde[ab * rs_len + rs],
                        acc2);
                }
                if (acc2 != 0.0) {
                    gpu_atomic_add_f64(
                        d_V + prs * nbf + static_cast<std::size_t>(meta.off_i + a_ao), acc2);
                }
            }
        }
    }
}

// Scatters Stage-4 GEMM output `d_W [(p * rs_len + rs) * q_len + q]` into
// `d_eri_sub [((p * nmo_2 + (q0 + q)) * nmo_3 + (r0 + r)) * nmo_4 + (s0 + s)]`.
__global__ void gen_4c_mo_permute_kernel(
    const double* __restrict__ d_W,
    std::size_t p_len,
    std::size_t q0,
    std::size_t q_len,
    std::size_t r0,
    std::size_t r_len,
    std::size_t s0,
    std::size_t s_len,
    std::size_t nmo_2,
    std::size_t nmo_3,
    std::size_t nmo_4,
    double* __restrict__ d_eri_sub)
{
    const std::size_t rs_len = r_len * s_len;
    const std::size_t total = p_len * q_len * rs_len;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t rs = gid % rs_len;
    const std::size_t pq = gid / rs_len;
    const std::size_t q = pq % q_len;
    const std::size_t p = pq / q_len;
    const std::size_t r = rs / s_len;
    const std::size_t s = rs % s_len;

    d_eri_sub[((p * nmo_2 + (q0 + q)) * nmo_3 + (r0 + r)) * nmo_4 + (s0 + s)] =
        d_W[(p * rs_len + rs) * q_len + q];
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

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        bra_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        same_bk ? ext_sb : nullptr,
        same_bk && (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, d_ord, &ev);

    auto& kcache = same_bk ? ws_impl.basis_cache : ws_impl.basis_cache_b;
    if (!same_bk) {
        kcache.prepare(
            ket_basis, (d_ord == 0) ? ev.precision() : 0.0,
            ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
            nullptr, /*want_auto_schwarz=*/false,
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

void general_contract_fock_batch_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    std::size_t ndens,
    const double* D_or_d_D,
    double* J_or_d_J,
    double* K_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const caller = "libaoint::gpu::contract_fock";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range(std::string(caller) + ": bra_pair range out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t batch_elems = checked_mul_size(ndens, mat_elems, caller);
    const bool want_j = (J_or_d_J != nullptr);
    const bool want_k = (K_or_d_K != nullptr);
    if (ndens == 0) return;
    if (batch_elems > 0 && (want_j || want_k) && D_or_d_D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (want_j && want_k && buffers_overlap(J_or_d_J, batch_elems, K_or_d_K, batch_elems)) {
        throw std::invalid_argument(std::string(caller) + ": J and K buffers overlap");
    }
    if ((want_j && buffers_overlap(D_or_d_D, batch_elems, J_or_d_J, batch_elems)) ||
        (want_k && buffers_overlap(D_or_d_D, batch_elems, K_or_d_K, batch_elems))) {
        throw std::invalid_argument(std::string(caller) + ": D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_host_finite(D_or_d_D, batch_elems, "D", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (batch_elems > 0) {
        if (io_is_device) {
            if (want_j) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_or_d_J, 0, batch_elems * sizeof(double), stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_or_d_K, 0, batch_elems * sizeof(double), stream));
            }
        } else {
            if (want_j) std::fill_n(J_or_d_J, batch_elems, 0.0);
            if (want_k) std::fill_n(K_or_d_K, batch_elems, 0.0);
        }
    }
    if (batch_elems == 0 || (!want_j && !want_k) || bra_pair_begin >= bra_pair_end) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);

    const double* d_D_ptr = D_or_d_D;
    double* d_J_ptr = J_or_d_J;
    double* d_K_ptr = K_or_d_K;
    std::uint8_t* d_sym_flags = nullptr;

    if (!io_is_device) {
        std::vector<std::uint8_t> h_sym_flags(ndens, 1u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym_flags[dm] =
                is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
        d_sym_flags = scope.upload(h_sym_flags.data(), ndens);
        d_D_ptr = scope.upload(D_or_d_D, batch_elems);
        if (want_j) d_J_ptr = scope.zero<double>(batch_elems);
        if (want_k) d_K_ptr = scope.zero<double>(batch_elems);
    } else {
        d_sym_flags = scope.alloc<std::uint8_t>(ndens);
        launch_detect_device_sym_flags(ndens, nbf, d_D_ptr, d_sym_flags, stream);
    }

    double host_global_l1_max = 0.0;
    const double* d_global_l1_max_opt = nullptr;
    bool have_host_global_l1 = true;
    const double* d_pair_max = nullptr;
    const double* d_row_max = nullptr;

    if (dnorms_envelope != nullptr) {
        host_global_l1_max = dnorms_envelope->global_l1_max;
        if (!(host_global_l1_max > 0.0)) return;
        d_pair_max = scope.upload(
            dnorms_envelope->pair_l1.data(), dnorms_envelope->pair_l1.size());
        d_row_max = scope.upload(
            dnorms_envelope->row_l1_max.data(), dnorms_envelope->row_l1_max.size());
    } else if (!io_is_device) {
        const ShellBlockNorms env = compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        host_global_l1_max = env.global_l1_max;
        if (!(host_global_l1_max > 0.0)) return;
        d_pair_max = scope.upload(env.pair_l1.data(), env.pair_l1.size());
        d_row_max = scope.upload(env.row_l1_max.data(), env.row_l1_max.size());
    } else {
        // Pure device-resident shell L1 norm reduction (zero host sync!)
        have_host_global_l1 = false;
        const int nsh = basis.nshells();
        const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
        if (n2 == 0) return;
        double* d_pm = scope.alloc<double>(n2);
        double* d_rm = scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
        d_pair_max = d_pm;
        d_row_max = d_rm;
        d_global_l1_max_opt = d_rm + nsh;
        launch_compute_device_shell_l1_norms(
            nsh, nbf, ndens, bcache.d_shells.data(), d_D_ptr, nullptr,
            d_pm, d_rm, d_rm + nsh, stream);
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);
    double* d_xform = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz = bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);
        const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
            if (use_schwarz && have_host_global_l1 &&
                bra_s0 * ket_s0 * abs_ps * (4.0 * host_global_l1_max) < eff_cutoff) {
                continue;
            }
            const int lc = b_ket / (kGpuMaxL + 1);
            const int ld = b_ket % (kGpuMaxL + 1);
            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int bw = 0; bw < n_bra; bw += bra_step) {
                const int bw_cnt = std::min(bra_step, n_bra - bw);
                for (int kw = 0; kw < n_ket; kw += ket_step) {
                    const int kw_cnt = std::min(ket_step, n_ket - kw);
                    scope.memset_zero(d_task_count, 1u);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        d_pair_max,
                        d_row_max,
                        host_global_l1_max,
                        d_global_l1_max_opt,
                        want_j, want_k,
                        use_schwarz, /*is_deriv1=*/false, eff_cutoff, abs_ps,
                        d_tasks,
                        d_task_count);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    gen_4c_fock_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                        d_tasks,
                        d_task_count,
                        la, lb, lc, ld,
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bcache.d_prim_pairs.data(),
                        ws_impl.d_kernel_terms.data(),
                        nterms,
                        ev.prescaled_by(),
                        *ws_impl.tables,
                        nbf, ndens,
                        d_D_ptr,
                        d_sym_flags,
                        d_vrr, max_y_stride,
                        d_cart, max_ncart4,
                        d_xform,
                        d_J_ptr, d_K_ptr);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    if (want_j) {
        launch_symmetrize_folded_fock_batch(ndens, nbf, d_J_ptr, nullptr, stream);
    }
    if (want_k) {
        launch_symmetrize_folded_fock_batch(ndens, nbf, d_K_ptr, d_sym_flags, stream);
    }

    if (!io_is_device) {
        if (want_j) scope.copy_d2h(J_or_d_J, d_J_ptr, batch_elems);
        if (want_k) scope.copy_d2h(K_or_d_K, d_K_ptr, batch_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

namespace {

void run_general_4c_energy_deriv_uhf_range(
    int deriv_order,
    const char* caller,
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* out_or_d_out,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(caller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff) || !std::isfinite(j_scale) || !std::isfinite(k_scale)) {
        throw std::invalid_argument(std::string(caller) + ": scales and cutoff must be finite");
    }
    const std::size_t num_pairs = ev.num_bra_pairs();
    if (bra_pair_begin > bra_pair_end || bra_pair_end > num_pairs) {
        throw std::out_of_range(std::string(caller) + ": bra_pair range out of bounds");
    }
    const int lim = max_am(deriv_order);
    if (basis.max_l() > lim) {
        const std::string task = "eri" + std::to_string(deriv_order);
        throw lmax_exceeded(
            task.c_str(),
            static_cast<std::size_t>(lim + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_size(ncoords, ncoords, caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const bool has_beta = (Db_or_d_Db != nullptr);

    if (out_elems > 0 && out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (mat_elems > 0 && Da_or_d_Da == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (buffers_overlap(Da_or_d_Da, mat_elems, out_or_d_out, out_elems) ||
        (has_beta && buffers_overlap(Db_or_d_Db, mat_elems, out_or_d_out, out_elems))) {
        throw std::invalid_argument(std::string(caller) + ": D overlaps output buffer");
    }
    if (!io_is_device) {
        validate_host_finite(Da_or_d_Da, mat_elems, "D", caller);
        if (has_beta) validate_host_finite(Db_or_d_Db, mat_elems, "D_beta", caller);
    }
    if (dnorms_alpha != nullptr) validate_shell_block_norms(*dnorms_alpha, basis, caller);
    if (has_beta && dnorms_beta != nullptr) {
        validate_shell_block_norms(*dnorms_beta, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || mat_elems == 0 || bra_pair_begin >= bra_pair_end ||
        (j_scale == 0.0 && k_scale == 0.0)) {
        return;
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? deriv_order : 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    Deriv4cEnergyInputs inputs{};
    if (!prepare_deriv4c_energy_inputs(
            basis, bcache, nbf, mat_elems,
            Da_or_d_Da, Db_or_d_Db, io_is_device,
            dnorms_alpha, dnorms_beta, caller, scope, inputs)) {
        return;
    }

    const std::uint8_t* d_sym_flags = inputs.d_sym_flags;
    if (d_sym_flags == nullptr) {
        const std::uint8_t sym2[2] = {
            static_cast<std::uint8_t>(inputs.host_da_sym ? 1u : 0u),
            static_cast<std::uint8_t>(inputs.host_db_sym ? 1u : 0u),
        };
        d_sym_flags = scope.upload(sym2, 2u);
    }
    double* d_out_ptr = io_is_device ? out_or_d_out : scope.zero<double>(out_elems);

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + deriv_order)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 3u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);
    double* d_xform = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_ncart4);

    const bool use_schwarz_deriv =
        bcache.cached_has_schwarz && (eff_cutoff > 0.0) &&
        ((deriv_order == 1) ? bcache.cached_has_deriv1_schwarz : bcache.cached_has_deriv2_schwarz);
    // Match `deriv1.cu` (`0.5 * eff_cutoff`) and `deriv2.cu` (`eff_cutoff / 16.0`)
    const double half_eff = (deriv_order == 1) ? (0.5 * eff_cutoff) : (eff_cutoff / 16.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const double abs_j = std::abs(j_scale);
    const double abs_k = std::abs(k_scale);

    for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
        const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
        if (n_bra <= 0) continue;
        const int la = b_bra / (kGpuMaxL + 1);
        const int lb = b_bra % (kGpuMaxL + 1);

        for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
            const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
            if (n_ket <= 0) continue;
            const int lc = b_ket / (kGpuMaxL + 1);
            const int ld = b_ket % (kGpuMaxL + 1);

            const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
            const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];
            const int ket_step = std::min(n_ket, 4096);
            const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

            for (int bw = 0; bw < n_bra; bw += bra_step) {
                const int bw_cnt = std::min(bra_step, n_bra - bw);
                for (int kw = 0; kw < n_ket; kw += ket_step) {
                    const int kw_cnt = std::min(ket_step, n_ket - kw);
                    scope.memset_zero(d_task_count, 1u);
                    const int win_tot = bw_cnt * kw_cnt;
                    const unsigned int scr_blks =
                        static_cast<unsigned int>((win_tot + 255) / 256);

                    gen_energy_deriv_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                        bcache.d_shells.data(),
                        bcache.d_shell_pairs.data(),
                        bra_off, bw, bw_cnt,
                        ket_off, kw, kw_cnt,
                        bra_pair_begin, bra_pair_end,
                        bcache.nshells,
                        inputs.d_pair_max,
                        abs_j, abs_k,
                        use_schwarz_deriv, deriv_order, half_eff, abs_ps,
                        d_tasks,
                        d_task_count);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());

                    if (deriv_order == 1) {
                        gen_4c_deriv1_uhf_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            d_sym_flags,
                            j_scale, k_scale,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_out_ptr);
                    } else {
                        gen_4c_deriv2_uhf_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, natoms,
                            inputs.d_Da, inputs.d_Db,
                            d_sym_flags,
                            j_scale, k_scale,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_out_ptr);
                    }
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            }
        }
    }

    if (!io_is_device) {
        scope.copy_d2h(out_or_d_out, d_out_ptr, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace

void general_contract_2body_deriv1_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* grad_or_d_grad,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        1, "libaoint::gpu::contract_2body_deriv1",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, grad_or_d_grad, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void general_contract_2body_deriv2_uhf_range_gpu(
    const Evaluator& ev,
    std::size_t bra_pair_begin,
    std::size_t bra_pair_end,
    const double* Da_or_d_Da,
    const double* Db_or_d_Db,
    double* hess_or_d_hess,
    bool io_is_device,
    Workspace& ws,
    double j_scale,
    double k_scale,
    double cutoff,
    const ShellBlockNorms* dnorms_alpha,
    const ShellBlockNorms* dnorms_beta)
{
    run_general_4c_energy_deriv_uhf_range(
        2, "libaoint::gpu::contract_2body_deriv2",
        ev, bra_pair_begin, bra_pair_end,
        Da_or_d_Da, Db_or_d_Db, hess_or_d_hess, io_is_device,
        ws, j_scale, k_scale, cutoff, dnorms_alpha, dnorms_beta);
}

void general_contract_fock_deriv1_batch_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    std::size_t ndens,
    const double* D_batch,
    double* J_deriv_batch_out,
    double* K_deriv_batch_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const kCaller = "libaoint::gpu::contract_fock_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) || basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (basis.max_l() > max_am(1)) {
        throw lmax_exceeded(
            "eri1",
            static_cast<std::size_t>(max_am(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t d_elems = checked_mul_size(ndens, mat_elems, kCaller);
    const std::size_t per_dens_out = checked_mul_size(sub_nc, mat_elems, kCaller);
    const std::size_t out_elems = checked_mul_size(ndens, per_dens_out, kCaller);
    const bool want_j = (J_deriv_batch_out != nullptr);
    const bool want_k = (K_deriv_batch_out != nullptr);

    if (ndens == 0) return;
    if (out_elems > 0 && !want_j && !want_k) {
        throw std::invalid_argument(
            std::string(kCaller) + ": at least one of J_deriv_out or K_deriv_out must be non-null");
    }
    if (d_elems > 0 && D_batch == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (want_j && want_k &&
        buffers_overlap(J_deriv_batch_out, out_elems, K_deriv_batch_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": J and K output buffers overlap");
    }
    if ((want_j && buffers_overlap(D_batch, d_elems, J_deriv_batch_out, out_elems)) ||
        (want_k && buffers_overlap(D_batch, d_elems, K_deriv_batch_out, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": D overlaps output buffer");
    }
    validate_host_finite(D_batch, d_elems, "D", kCaller);
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, kCaller);
    }

    if (out_elems > 0) {
        if (want_j) std::fill_n(J_deriv_batch_out, out_elems, 0.0);
        if (want_k) std::fill_n(K_deriv_batch_out, out_elems, 0.0);
    }
    if (out_elems == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms& env =
        (dnorms_envelope != nullptr)
            ? *dnorms_envelope
            : (local_env = compute_batch_shell_block_norms(basis, ndens, D_batch));
    if (!(env.global_l1_max > 0.0)) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? 1 : 0, &ev);

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    std::vector<std::uint8_t> h_sym(ndens, 1u);
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        h_sym[dm] = is_exact_symmetric_host_matrix(D_batch + dm * mat_elems, nbf) ? 1u : 0u;
    }
    const std::uint8_t* d_sym_flags = scope.upload(h_sym.data(), ndens);
    const double* d_D = scope.upload(D_batch, d_elems);
    const double* d_pair_max = scope.upload(env.pair_l1.data(), env.pair_l1.size());
    const double* d_row_max = scope.upload(env.row_l1_max.data(), env.row_l1_max.size());

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks = scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + 1)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 11u * max_ncart4);
    double* d_vrr = scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 9u * max_ncart4);
    double* d_xform =
        scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const std::size_t num_pairs = ev.num_bra_pairs();

    const std::size_t max_coords_per_win = std::max<std::size_t>(
        1u, kMaxGen4cChunkDoubles / std::max<std::size_t>(1u, ndens * mat_elems));
    const std::size_t max_win_tot = ndens * std::min(sub_nc, max_coords_per_win) * mat_elems;
    double* d_J = want_j ? scope.alloc<double>(max_win_tot) : nullptr;
    double* d_K = want_k ? scope.alloc<double>(max_win_tot) : nullptr;

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += max_coords_per_win) {
        const std::size_t c1 = std::min(coord_end, c0 + max_coords_per_win);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_tot = ndens * win_nc * mat_elems;
        if (want_j) scope.memset_zero(d_J, win_tot);
        if (want_k) scope.memset_zero(d_K, win_tot);

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];
                const int ket_step = std::min(n_ket, 4096);
                const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                for (int bw = 0; bw < n_bra; bw += bra_step) {
                    const int bw_cnt = std::min(bra_step, n_bra - bw);
                    for (int kw = 0; kw < n_ket; kw += ket_step) {
                        const int kw_cnt = std::min(ket_step, n_ket - kw);
                        scope.memset_zero(d_task_count, 1u);
                        const int win_pairs = bw_cnt * kw_cnt;
                        const unsigned int scr_blks =
                            static_cast<unsigned int>((win_pairs + 255) / 256);

                        gen_fock_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bra_off, bw, bw_cnt,
                            ket_off, kw, kw_cnt,
                            0u, num_pairs,
                            bcache.nshells,
                            d_pair_max,
                            d_row_max,
                            env.global_l1_max,
                            nullptr,
                            want_j, want_k,
                            use_schwarz_d1, /*is_deriv1=*/true,
                            eff_cutoff, abs_ps,
                            d_tasks,
                            d_task_count);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        gen_4c_fock_deriv1_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, ndens, c0, c1,
                            d_D,
                            d_sym_flags,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_J,
                            d_K);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (want_j) {
            launch_symmetrize_folded_fock_batch(
                ndens * win_nc, nbf, d_J, nullptr, stream);
        }
        if (want_k) {
            for (std::size_t dm = 0; dm < ndens; ++dm) {
                if (h_sym[dm] != 0u) {
                    launch_symmetrize_folded_fock_batch(
                        win_nc, nbf, d_K + dm * win_nc * mat_elems, nullptr, stream);
                }
            }
        }

        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const std::size_t dst_off = dm * per_dens_out + (c0 - coord_begin) * mat_elems;
            const std::size_t src_off = dm * win_nc * mat_elems;
            const std::size_t copy_len = win_nc * mat_elems;
            if (want_j) {
                scope.copy_d2h(J_deriv_batch_out + dst_off, d_J + src_off, copy_len);
            }
            if (want_k) {
                scope.copy_d2h(K_deriv_batch_out + dst_off, d_K + src_off, copy_len);
            }
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_fock_deriv1_vjp_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_or_d_D,
    const double* v_coords_or_d_v,
    double* J_vjp_or_d_J,
    double* K_vjp_or_d_K,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(caller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(caller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (basis.max_l() > max_am(1)) {
        throw lmax_exceeded(
            "eri1",
            static_cast<std::size_t>(max_am(1) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const int natoms = std::max(0, basis.natoms());
    const std::size_t ncoords = checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_size(ndens, mat_elems, caller);
    const std::size_t v_elems = checked_mul_size(ndens, ncoords, caller);
    const bool want_j = (J_vjp_or_d_J != nullptr);
    const bool want_k = (K_vjp_or_d_K != nullptr);

    if (d_elems > 0) {
        if (!want_j && !want_k) {
            throw std::invalid_argument(
                std::string(caller) + ": at least one of J_vjp_out or K_vjp_out must be non-null");
        }
        if (D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null density matrix D");
        }
    }
    if (v_elems > 0 && v_coords_or_d_v == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null v_coords buffer");
    }
    if (d_elems > 0) {
        if ((want_j && buffers_overlap(D_or_d_D, d_elems, J_vjp_or_d_J, d_elems)) ||
            (want_k && buffers_overlap(D_or_d_D, d_elems, K_vjp_or_d_K, d_elems)) ||
            (want_j && want_k && buffers_overlap(J_vjp_or_d_J, d_elems, K_vjp_or_d_K, d_elems)) ||
            (v_elems > 0 && want_j && buffers_overlap(v_coords_or_d_v, v_elems, J_vjp_or_d_J, d_elems)) ||
            (v_elems > 0 && want_k && buffers_overlap(v_coords_or_d_v, v_elems, K_vjp_or_d_K, d_elems))) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    }
    if (!io_is_device) {
        if (d_elems > 0) validate_host_finite(D_or_d_D, d_elems, "D", caller);
        if (v_elems > 0) validate_host_finite(v_coords_or_d_v, v_elems, "v_coords", caller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, basis, caller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (d_elems > 0) {
        if (io_is_device) {
            if (want_j) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(J_vjp_or_d_J, 0, d_elems * sizeof(double), stream));
            }
            if (want_k) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(K_vjp_or_d_K, 0, d_elems * sizeof(double), stream));
            }
        } else {
            if (want_j) std::fill_n(J_vjp_or_d_J, d_elems, 0.0);
            if (want_k) std::fill_n(K_vjp_or_d_K, d_elems, 0.0);
        }
    }
    if (d_elems == 0 || v_elems == 0) return;

    const double abs_ps = std::abs(ev.prescaled_by());
    if (!(abs_ps > 0.0)) return;

    if (!io_is_device) {
        double host_v_max = 0.0;
        for (std::size_t i = 0; i < v_elems; ++i) {
            host_v_max = std::max(host_v_max, std::abs(v_coords_or_d_v[i]));
        }
        if (!(host_v_max > 0.0)) return;
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* env_ptr = dnorms_envelope;
    if (env_ptr == nullptr && !io_is_device) {
        local_env = compute_batch_shell_block_norms(basis, ndens, D_or_d_D);
        env_ptr = &local_env;
    }
    if (env_ptr != nullptr && !(env_ptr->global_l1_max > 0.0)) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, (eff_cutoff > 0.0) ? 1 : 0, &ev);
    if (bcache.nshells == 0) return;

    std::vector<std::uint8_t> h_sym;
    if (!io_is_device) {
        h_sym.assign(ndens, 1u);
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            h_sym[dm] = is_exact_symmetric_host_matrix(D_or_d_D + dm * mat_elems, nbf) ? 1u : 0u;
        }
    }

    GpuScratchScope driver_scope(ws_impl.scratch_arena, stream);

    const double* d_pair_max_all = nullptr;
    const double* d_row_max_all = nullptr;
    double host_global_l1_max = 0.0;
    const bool have_host_norms = (env_ptr != nullptr);
    if (have_host_norms) {
        host_global_l1_max = env_ptr->global_l1_max;
        d_pair_max_all = driver_scope.upload(env_ptr->pair_l1.data(), env_ptr->pair_l1.size());
        d_row_max_all = driver_scope.upload(env_ptr->row_l1_max.data(), env_ptr->row_l1_max.size());
    }

    constexpr int kMaxTaskChunk = 262144;
    QuartetTask* d_tasks =
        driver_scope.alloc<QuartetTask>(static_cast<std::size_t>(kMaxTaskChunk));
    unsigned int* d_task_count = driver_scope.alloc<unsigned int>(1u);

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l) + 1)) *
        static_cast<std::size_t>(max_nc * max_nc);
    const unsigned int eval_blocks = choose_bounded_blocks(
        static_cast<std::size_t>(kMaxTaskChunk),
        ws_impl.multi_processor_count,
        max_y_stride + 11u * max_ncart4);
    double* d_vrr = driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * max_y_stride);
    double* d_cart =
        driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 9u * max_ncart4);
    double* d_xform =
        driver_scope.alloc<double>(static_cast<std::size_t>(eval_blocks) * 2u * max_ncart4);

    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);

    const std::size_t dens_step =
        std::max<std::size_t>(1u, std::min<std::size_t>(16u, kMaxGen4cChunkDoubles / mat_elems));

    for (std::size_t d0 = 0; d0 < ndens; d0 += dens_step) {
        const std::size_t cur_nd = std::min(dens_step, ndens - d0);
        const std::size_t chunk_mat_elems = cur_nd * mat_elems;
        const std::size_t chunk_v_elems = cur_nd * ncoords;

        GpuScratchScope dens_scope(ws_impl.scratch_arena, stream);

        const double* d_D_sub = nullptr;
        const double* d_v_sub = nullptr;
        double* d_J_sub = nullptr;
        double* d_K_sub = nullptr;
        std::uint8_t* d_sym_flags = nullptr;

        if (io_is_device) {
            d_D_sub = D_or_d_D + d0 * mat_elems;
            d_v_sub = v_coords_or_d_v + d0 * ncoords;
            d_J_sub = want_j ? (J_vjp_or_d_J + d0 * mat_elems) : nullptr;
            d_K_sub = want_k ? (K_vjp_or_d_K + d0 * mat_elems) : nullptr;
            d_sym_flags = dens_scope.alloc<std::uint8_t>(cur_nd);
            launch_detect_device_sym_flags(cur_nd, nbf, d_D_sub, d_sym_flags, stream);
        } else {
            d_D_sub = dens_scope.upload(D_or_d_D + d0 * mat_elems, chunk_mat_elems);
            d_v_sub = dens_scope.upload(v_coords_or_d_v + d0 * ncoords, chunk_v_elems);
            d_J_sub = want_j ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_K_sub = want_k ? dens_scope.zero<double>(chunk_mat_elems) : nullptr;
            d_sym_flags = dens_scope.upload(h_sym.data() + d0, cur_nd);
        }

        const double* d_pair_max = d_pair_max_all;
        const double* d_row_max = d_row_max_all;
        const double* d_global_l1_max_opt = nullptr;
        if (!have_host_norms) {
            const int nsh = bcache.nshells;
            const std::size_t n2 = static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh);
            double* d_pm = dens_scope.alloc<double>(n2);
            double* d_rm = dens_scope.alloc<double>(static_cast<std::size_t>(nsh) + 1u);
            d_pair_max = d_pm;
            d_row_max = d_rm;
            d_global_l1_max_opt = d_rm + nsh;
            launch_compute_device_shell_l1_norms(
                nsh, nbf, cur_nd, bcache.d_shells.data(), d_D_sub, nullptr,
                d_pm, d_rm, d_rm + nsh, stream);
        }

        double* d_v_env = dens_scope.alloc<double>(ncoords);
        double* d_v_max = dens_scope.alloc<double>(1u);
        gen_build_vjp_coord_envelope_kernel<<<1u, 256u, 0, stream>>>(
            cur_nd, ncoords, d_v_sub, d_v_env, d_v_max);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());

        for (int b_bra = 0; b_bra < kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (kGpuMaxL + 1);
            const int lb = b_bra % (kGpuMaxL + 1);

            for (int b_ket = 0; b_ket < kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                const int lc = b_ket / (kGpuMaxL + 1);
                const int ld = b_ket % (kGpuMaxL + 1);

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];
                const int ket_step = std::min(n_ket, 4096);
                const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                for (int bw = 0; bw < n_bra; bw += bra_step) {
                    const int bw_cnt = std::min(bra_step, n_bra - bw);
                    for (int kw = 0; kw < n_ket; kw += ket_step) {
                        const int kw_cnt = std::min(ket_step, n_ket - kw);
                        dens_scope.memset_zero(d_task_count, 1u);
                        const int win_pairs = bw_cnt * kw_cnt;
                        const unsigned int scr_blks =
                            static_cast<unsigned int>((win_pairs + 255) / 256);

                        gen_fock_deriv1_vjp_screen_bucket_window_kernel<<<scr_blks, 256u, 0, stream>>>(
                            bcache.d_shell_pairs.data(),
                            bcache.d_shells.data(),
                            bra_off, bw, bw_cnt,
                            ket_off, kw, kw_cnt,
                            bcache.nshells,
                            d_pair_max,
                            d_row_max,
                            host_global_l1_max,
                            d_global_l1_max_opt,
                            d_v_env,
                            d_v_max,
                            want_j, want_k,
                            use_schwarz_d1,
                            eff_cutoff,
                            abs_ps,
                            d_tasks,
                            d_task_count);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());

                        gen_4c_fock_deriv1_vjp_batch_kernel<<<eval_blocks, kGen4cBlockThreads, 0, stream>>>(
                            d_tasks,
                            d_task_count,
                            la, lb, lc, ld,
                            bcache.d_shells.data(),
                            bcache.d_shell_pairs.data(),
                            bcache.d_prim_pairs.data(),
                            ws_impl.d_kernel_terms.data(),
                            nterms,
                            ev.prescaled_by(),
                            *ws_impl.tables,
                            nbf, ncoords, cur_nd,
                            d_D_sub,
                            d_v_sub,
                            d_sym_flags,
                            d_vrr, max_y_stride,
                            d_cart, max_ncart4,
                            d_xform,
                            d_J_sub,
                            d_K_sub);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (want_j) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_J_sub, nullptr, stream);
        }
        if (want_k) {
            launch_symmetrize_folded_fock_batch(cur_nd, nbf, d_K_sub, d_sym_flags, stream);
        }
        if (!io_is_device) {
            if (want_j) dens_scope.copy_d2h(J_vjp_or_d_J + d0 * mat_elems, d_J_sub, chunk_mat_elems);
            if (want_k) dens_scope.copy_d2h(K_vjp_or_d_K + d0 * mat_elems, d_K_sub, chunk_mat_elems);
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

namespace {

void launch_gen_4c_mo_stage1_batch(
    GpuScratchScope& batch_scope,
    const DeviceBasisCache& bcache,
    const GpuWorkspaceImpl& ws_impl,
    int nterms,
    double prescale,
    const double* d_c3_ptr,
    std::size_t r_len,
    std::size_t nbf,
    std::size_t max_y_stride,
    std::size_t max_ncart4,
    const std::vector<Gen4cBraBatchMeta>& metas,
    const std::vector<Gen4cMoStage1Task>& s1_tasks,
    std::size_t m_rows,
    Gen4cBraBatchMeta*& d_metas_out,
    double*& d_Q1_out)
{
    cudaStream_t stream = batch_scope.stream();
    d_Q1_out = batch_scope.zero<double>(m_rows * nbf);
    d_metas_out = batch_scope.upload(metas.data(), metas.size());
    if (s1_tasks.empty()) return;

    const Gen4cMoStage1Task* d_s1_tasks =
        batch_scope.upload(s1_tasks.data(), s1_tasks.size());
    const unsigned int blocks = choose_bounded_blocks(
        s1_tasks.size(), ws_impl.multi_processor_count, max_y_stride + 2u * max_ncart4);
    double* d_vrr =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_y_stride);
    double* d_cart =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);
    double* d_xform =
        batch_scope.alloc<double>(static_cast<std::size_t>(blocks) * max_ncart4);

    gen_4c_mo_stage1_kernel<<<blocks, kGen4cBlockThreads, 0, stream>>>(
        d_s1_tasks, static_cast<int>(s1_tasks.size()),
        bcache.d_shells.data(), bcache.d_shell_pairs.data(),
        bcache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        prescale, *ws_impl.tables,
        d_c3_ptr, r_len, nbf,
        d_vrr, max_y_stride,
        d_cart, max_ncart4,
        d_xform,
        d_Q1_out);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void general_contract_4c_half_transform_bra_shell_range_gpu(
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
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_4c_half_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (bra_sh_begin < 0 || bra_sh_end < bra_sh_begin || bra_sh_end > basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": bra_sh range out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t nbf_bra_sub = basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_ket1, kCaller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_ket2, kCaller);
    const std::size_t ket_mo_prod = checked_mul_size(nmo_ket1, nmo_ket2, kCaller);
    const std::size_t out_elems = checked_mul_size(
        checked_mul_size(nbf_bra_sub, nbf, kCaller), ket_mo_prod, kCaller);

    if (out_elems == 0) return;
    if (half_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null half_out buffer");
    }
    if ((c1_elems > 0 && C_ket1_or_d == nullptr) || (c2_elems > 0 && C_ket2_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (buffers_overlap(C_ket1_or_d, c1_elems, half_out_or_d, out_elems) ||
        buffers_overlap(C_ket2_or_d, c2_elems, half_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps half_out");
    }
    if (!io_is_device) {
        validate_host_finite(C_ket1_or_d, c1_elems, "C_ket1_mo", kCaller);
        validate_host_finite(C_ket2_or_d, c2_elems, "C_ket2_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(half_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(half_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), !io_is_device && (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);

    const bool use_schwarz = !io_is_device && bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());

    std::vector<int> active_bra_pairs;
    for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
        const auto& bp = bcache.host_shell_pairs[idx];
        const bool i_in = (bp.i >= bra_sh_begin && bp.i < bra_sh_end);
        const bool j_in = (bp.j >= bra_sh_begin && bp.j < bra_sh_end);
        if (i_in || j_in) active_bra_pairs.push_back(static_cast<int>(idx));
    }
    if (active_bra_pairs.empty()) return;

    const auto& sh2bf = basis.shell2bf();
    const std::size_t bra_bf0 = sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bra_bf_end = bra_bf0 + nbf_bra_sub;

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);

    const std::vector<double> b_k2_all =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket2_or_d, nmo_ket2, 0, nmo_ket2)
                    : std::vector<double>();
    double b_k2_all_max = 1.0;
    if (use_schwarz) {
        b_k2_all_max = 0.0;
        for (const double v : b_k2_all) b_k2_all_max = std::max(b_k2_all_max, v);
        if (!(b_k2_all_max > 0.0)) return;
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_ket1, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_ket2, 64u);
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * nbf));

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    double* d_out_target = half_out_or_d;
    if (!io_is_device && out_elems <= kMaxGen4cChunkDoubles) {
        d_out_target = outer_scope.zero<double>(out_elems);
    }
    double* d_c3_sub_buf = outer_scope.alloc<double>(nbf * r_tile);
    double* d_c4_sub_buf = io_is_device ? nullptr : outer_scope.alloc<double>(nbf * s_tile);

    std::vector<Gen4cBraBatchMeta> metas;
    std::vector<Gen4cMoStage1Task> s1_tasks;
    std::vector<double> h_ht;

    for (std::size_t r0 = 0; r0 < nmo_ket1; r0 += r_tile) {
        const std::size_t r_len = std::min(r_tile, nmo_ket1 - r0);
        const double* d_c3_ptr = nullptr;
        if (io_is_device && r0 == 0 && r_len == nmo_ket1) {
            d_c3_ptr = C_ket1_or_d;
        } else {
            slice_matrix_cols_to_device_ptr(
                C_ket1_or_d, io_is_device, nbf, nmo_ket1, r0, r_len, d_c3_sub_buf, stream);
            d_c3_ptr = d_c3_sub_buf;
        }
        const std::vector<double> b_k1 =
            use_schwarz ? compute_shell_mo_col_l1_max(basis, C_ket1_or_d, nmo_ket1, r0, r0 + r_len)
                        : std::vector<double>();

        std::size_t bp_cur = 0;
        while (bp_cur < active_bra_pairs.size()) {
            metas.clear();
            s1_tasks.clear();
            int batch_ab_nbf = 0;

            while (bp_cur < active_bra_pairs.size()) {
                const int bp_idx = active_bra_pairs[bp_cur];
                const auto& bp = bcache.host_shell_pairs[static_cast<std::size_t>(bp_idx)];
                const int di = static_cast<int>(basis.shell_size(bp.i));
                const int dj = static_cast<int>(basis.shell_size(bp.j));
                const int dab = di * dj;
                if (!metas.empty() &&
                    static_cast<std::size_t>(batch_ab_nbf + dab) > max_ab_batch) {
                    break;
                }

                Gen4cBraBatchMeta m{};
                m.sh_i = bp.i;
                m.sh_j = bp.j;
                m.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
                m.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
                m.dim_i = di;
                m.dim_j = dj;
                m.ab_base = batch_ab_nbf;
                metas.push_back(m);

                for (std::size_t kp_idx = 0; kp_idx < bcache.host_shell_pairs.size(); ++kp_idx) {
                    const auto& kp = bcache.host_shell_pairs[kp_idx];
                    if (use_schwarz) {
                        const double fk =
                            b_k1[static_cast<std::size_t>(kp.i)] *
                                b_k2_all[static_cast<std::size_t>(kp.j)] +
                            ((kp.i != kp.j)
                                 ? (b_k1[static_cast<std::size_t>(kp.j)] *
                                    b_k2_all[static_cast<std::size_t>(kp.i)])
                                 : 0.0);
                        if (bp.schwarz_norm * kp.schwarz_norm * abs_ps * fk < eff_cutoff) {
                            continue;
                        }
                    }
                    s1_tasks.push_back({bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                }
                batch_ab_nbf += dab;
                ++bp_cur;
            }
            if (metas.empty()) break;

            GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
            const std::size_t m_rows = static_cast<std::size_t>(batch_ab_nbf) * r_len;
            Gen4cBraBatchMeta* d_metas = nullptr;
            double* d_Q1 = nullptr;
            launch_gen_4c_mo_stage1_batch(
                batch_scope, bcache, ws_impl, nterms, ev.prescaled_by(),
                d_c3_ptr, r_len, nbf, max_y_stride, max_ncart4,
                metas, s1_tasks, m_rows, d_metas, d_Q1);

            for (std::size_t s0 = 0; s0 < nmo_ket2; s0 += s_tile) {
                GpuScratchScope s_scope(ws_impl.scratch_arena, stream);
                const std::size_t s_len = std::min(s_tile, nmo_ket2 - s0);
                const double* d_c4_ptr = nullptr;
                std::size_t c4_ldb = s_len;
                if (io_is_device) {
                    d_c4_ptr = C_ket2_or_d + s0;
                    c4_ldb = nmo_ket2;
                } else {
                    slice_matrix_cols_to_device_ptr(
                        C_ket2_or_d, false, nbf, nmo_ket2, s0, s_len, d_c4_sub_buf, stream);
                    d_c4_ptr = d_c4_sub_buf;
                }

                const std::size_t m_rows = static_cast<std::size_t>(batch_ab_nbf) * r_len;
                const std::size_t ht_elems = m_rows * s_len;
                double* d_H_tilde = s_scope.alloc<double>(ht_elems);
                launch_gpu_dgemm(
                    false, false, m_rows, s_len, nbf,
                    1.0, d_Q1, nbf, d_c4_ptr, c4_ldb,
                    0.0, d_H_tilde, s_len, stream);

                if (io_is_device || out_elems <= kMaxGen4cChunkDoubles) {
                    const unsigned int blks = static_cast<unsigned int>(metas.size());
                    gen_4c_half_unpack_kernel<<<blks, 256u, 0, stream>>>(
                        d_metas, static_cast<int>(metas.size()),
                        d_H_tilde,
                        nbf, bra_bf0, bra_bf_end,
                        nmo_ket1, nmo_ket2,
                        r0, r_len, s0, s_len,
                        d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                } else {
                    h_ht.resize(ht_elems);
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        h_ht.data(), d_H_tilde, ht_elems * sizeof(double),
                        cudaMemcpyDeviceToHost, stream));
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

                    for (const auto& meta : metas) {
                        for (int a = 0; a < meta.dim_i; ++a) {
                            for (int b = 0; b < meta.dim_j; ++b) {
                                const int ab = meta.ab_base + a * meta.dim_j + b;
                                const std::size_t mu = static_cast<std::size_t>(meta.off_i + a);
                                const std::size_t nu = static_cast<std::size_t>(meta.off_j + b);
                                const double* src =
                                    h_ht.data() + static_cast<std::size_t>(ab) * r_len * s_len;
                                if (mu >= bra_bf0 && mu < bra_bf_end) {
                                    double* dst =
                                        half_out_or_d +
                                        ((mu - bra_bf0) * nbf + nu) * ket_mo_prod;
                                    for (std::size_t r = 0; r < r_len; ++r) {
                                        std::memcpy(
                                            dst + (r0 + r) * nmo_ket2 + s0,
                                            src + r * s_len,
                                            s_len * sizeof(double));
                                    }
                                }
                                if (meta.sh_i != meta.sh_j && nu >= bra_bf0 && nu < bra_bf_end) {
                                    double* dst =
                                        half_out_or_d +
                                        ((nu - bra_bf0) * nbf + mu) * ket_mo_prod;
                                    for (std::size_t r = 0; r < r_len; ++r) {
                                        std::memcpy(
                                            dst + (r0 + r) * nmo_ket2 + s0,
                                            src + r * s_len,
                                            s_len * sizeof(double));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (!io_is_device && out_elems <= kMaxGen4cChunkDoubles) {
        outer_scope.copy_d2h(half_out_or_d, d_out_target, out_elems);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_4c_mo_transform_bra_mo_range_gpu(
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
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_4c_mo_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::xx_xx) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::xx_xx");
    }
    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis())) {
        throw std::invalid_argument(std::string(kCaller) + ": bra and ket basis must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (p_begin > p_end || p_end > nmo_1) {
        throw std::out_of_range(std::string(kCaller) + ": MO range [p_begin, p_end) out of bounds");
    }
    if (basis.max_l() > max_am(0)) {
        throw lmax_exceeded(
            "eri",
            static_cast<std::size_t>(max_am(0) + 1),
            static_cast<std::size_t>(basis.max_l()));
    }

    const std::size_t nbf = basis.nbf();
    const std::size_t p_tot = p_end - p_begin;
    const std::size_t c1_elems = checked_mul_size(nbf, nmo_1, kCaller);
    const std::size_t c2_elems = checked_mul_size(nbf, nmo_2, kCaller);
    const std::size_t c3_elems = checked_mul_size(nbf, nmo_3, kCaller);
    const std::size_t c4_elems = checked_mul_size(nbf, nmo_4, kCaller);
    const std::size_t qrs_stride = checked_mul_size(
        nmo_2, checked_mul_size(nmo_3, nmo_4, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_size(p_tot, qrs_stride, kCaller);

    if ((c1_elems > 0 && C1_or_d == nullptr) ||
        (c2_elems > 0 && C2_or_d == nullptr) ||
        (c3_elems > 0 && C3_or_d == nullptr) ||
        (c4_elems > 0 && C4_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems == 0) return;
    if (eri_mo_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null eri_mo_out buffer");
    }
    if (buffers_overlap(C1_or_d, c1_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C2_or_d, c2_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C3_or_d, c3_elems, eri_mo_out_or_d, out_elems) ||
        buffers_overlap(C4_or_d, c4_elems, eri_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps eri_mo_out");
    }
    if (!io_is_device) {
        validate_host_finite(C1_or_d, c1_elems, "C1_mo", kCaller);
        validate_host_finite(C2_or_d, c2_elems, "C2_mo", kCaller);
        validate_host_finite(C3_or_d, c3_elems, "C3_mo", kCaller);
        validate_host_finite(C4_or_d, c4_elems, "C4_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(eri_mo_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(eri_mo_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0 || nbf == 0) return;

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        ev.schwarz_bounds(), !io_is_device && (eff_cutoff > 0.0) && definite_sign,
        0.0, 0.0, 0.0, stream, 0, &ev);
    if (bcache.host_shell_pairs.empty()) return;

    const bool use_schwarz = !io_is_device && bcache.cached_has_schwarz && (eff_cutoff > 0.0);
    const double abs_ps = std::abs(ev.prescaled_by());
    const auto& sh2bf = basis.shell2bf();

    const int max_nc = gpu_ncart(std::max(0, bcache.max_l));
    const std::size_t max_ncart4 =
        static_cast<std::size_t>(max_nc) * max_nc * max_nc * max_nc;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(2 * std::max(0, bcache.max_l))) *
        static_cast<std::size_t>(max_nc * max_nc);

    const std::vector<double> b_c2 =
        use_schwarz ? compute_shell_mo_col_l1_max(basis, C2_or_d, nmo_2, 0, nmo_2)
                    : std::vector<double>();

    GpuScratchScope outer_scope(ws_impl.scratch_arena, stream);
    const double* d_C2_ptr = C2_or_d;
    if (!io_is_device) {
        double* d_c2_buf = outer_scope.alloc<double>(c2_elems);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_c2_buf, C2_or_d, c2_elems * sizeof(double), cudaMemcpyHostToDevice, stream));
        d_C2_ptr = d_c2_buf;
    }

    const std::size_t r_tile = std::min<std::size_t>(nmo_3, 32u);
    const std::size_t s_tile = std::min<std::size_t>(nmo_4, 32u);
    const std::size_t p_win_cap = io_is_device
        ? p_tot
        : std::max<std::size_t>(
              1u, std::min(p_tot, kMaxGen4cChunkDoubles / std::max<std::size_t>(1u, qrs_stride)));
    const std::size_t max_ab_batch = std::max<std::size_t>(
        static_cast<std::size_t>(basis.max_shell_size() * basis.max_shell_size()),
        (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_tile * std::max(nbf, s_tile)));

    double* d_c1_sub_buf = outer_scope.alloc<double>(nbf * p_win_cap);
    double* d_c3_sub_buf = outer_scope.alloc<double>(nbf * r_tile);
    double* d_eri_sub_buf =
        io_is_device ? nullptr : outer_scope.alloc<double>(p_win_cap * qrs_stride);

    std::vector<double> f_bra(bcache.host_shell_pairs.size(), 1.0);
    std::vector<double> f_ket(bcache.host_shell_pairs.size(), 1.0);
    std::vector<Gen4cBraBatchMeta> metas;
    std::vector<Gen4cMoStage1Task> s1_tasks;

    for (std::size_t p_sub0 = p_begin; p_sub0 < p_end; p_sub0 += p_win_cap) {
        const std::size_t p_len = std::min(p_win_cap, p_end - p_sub0);
        slice_matrix_cols_to_device_ptr(
            C1_or_d, io_is_device, nbf, nmo_1, p_sub0, p_len, d_c1_sub_buf, stream);

        double* d_eri_sub = io_is_device
            ? (eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride)
            : d_eri_sub_buf;
        if (!io_is_device) {
            outer_scope.memset_zero(d_eri_sub_buf, p_len * qrs_stride);
        }

        for (std::size_t r0 = 0; r0 < nmo_3; r0 += r_tile) {
            const std::size_t r_len = std::min(r_tile, nmo_3 - r0);
            const double* d_c3_ptr = nullptr;
            if (io_is_device && r0 == 0 && r_len == nmo_3) {
                d_c3_ptr = C3_or_d;
            } else {
                slice_matrix_cols_to_device_ptr(
                    C3_or_d, io_is_device, nbf, nmo_3, r0, r_len, d_c3_sub_buf, stream);
                d_c3_ptr = d_c3_sub_buf;
            }
            const std::vector<double> b_c3 =
                use_schwarz ? compute_shell_mo_col_l1_max(basis, C3_or_d, nmo_3, r0, r0 + r_len)
                            : std::vector<double>();

            const std::size_t eff_s_tile = std::min<std::size_t>(
                nmo_4,
                std::max<std::size_t>(
                    32u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_len * nbf)));
            const std::size_t p_inner_cap = std::max<std::size_t>(
                1u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, r_len * eff_s_tile * nbf));

            for (std::size_t s0 = 0; s0 < nmo_4; s0 += eff_s_tile) {
                GpuScratchScope s_scope(ws_impl.scratch_arena, stream);
                const std::size_t s_len = std::min(eff_s_tile, nmo_4 - s0);
                const std::size_t rs_len = r_len * s_len;

                const double* d_c4_ptr = nullptr;
                std::size_t c4_ldb = s_len;
                if (io_is_device) {
                    d_c4_ptr = C4_or_d + s0;
                    c4_ldb = nmo_4;
                } else {
                    double* d_c4_sub = s_scope.alloc<double>(nbf * s_len);
                    slice_matrix_cols_to_device_ptr(
                        C4_or_d, false, nbf, nmo_4, s0, s_len, d_c4_sub, stream);
                    d_c4_ptr = d_c4_sub;
                }

                double max_ket_prod = 0.0;
                if (use_schwarz) {
                    const std::vector<double> b_c4 =
                        compute_shell_mo_col_l1_max(basis, C4_or_d, nmo_4, s0, s0 + s_len);
                    for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
                        const auto& kp = bcache.host_shell_pairs[idx];
                        const auto sk = static_cast<std::size_t>(kp.i);
                        const auto sl = static_cast<std::size_t>(kp.j);
                        f_ket[idx] = b_c3[sk] * b_c4[sl] +
                                     ((kp.i != kp.j) ? (b_c3[sl] * b_c4[sk]) : 0.0);
                        max_ket_prod = std::max(max_ket_prod, kp.schwarz_norm * f_ket[idx]);
                    }
                    if (!(max_ket_prod > 0.0)) continue;
                }

                for (std::size_t pi0 = 0; pi0 < p_len; pi0 += p_inner_cap) {
                    GpuScratchScope pi_scope(ws_impl.scratch_arena, stream);
                    const std::size_t pi_len = std::min(p_inner_cap, p_len - pi0);
                    const double* d_c1_inner_ptr = nullptr;
                    if (pi0 == 0 && pi_len == p_len) {
                        d_c1_inner_ptr = d_c1_sub_buf;
                    } else {
                        double* d_c1_inner = pi_scope.alloc<double>(nbf * pi_len);
                        slice_matrix_cols_to_device_ptr(
                            d_c1_sub_buf, /*src_is_device=*/true,
                            nbf, p_len, pi0, pi_len, d_c1_inner, stream);
                        d_c1_inner_ptr = d_c1_inner;
                    }

                    if (use_schwarz) {
                        const std::vector<double> b_c1 = compute_shell_mo_col_l1_max(
                            basis, C1_or_d, nmo_1, p_sub0 + pi0, p_sub0 + pi0 + pi_len);
                        for (std::size_t idx = 0; idx < bcache.host_shell_pairs.size(); ++idx) {
                            const auto& bp = bcache.host_shell_pairs[idx];
                            const auto si = static_cast<std::size_t>(bp.i);
                            const auto sj = static_cast<std::size_t>(bp.j);
                            f_bra[idx] = b_c1[si] * b_c2[sj] +
                                         ((bp.i != bp.j) ? (b_c1[sj] * b_c2[si]) : 0.0);
                        }
                    }

                    const std::size_t n_prs = pi_len * rs_len;
                    double* d_V = pi_scope.alloc<double>(n_prs * nbf);
                    LIBAOINT_CUDA_CHECK(
                        cudaMemsetAsync(d_V, 0, n_prs * nbf * sizeof(double), stream));

                    std::size_t bp_cur = 0;
                    while (bp_cur < bcache.host_shell_pairs.size()) {
                        metas.clear();
                        s1_tasks.clear();
                        int batch_ab_nbf = 0;

                        while (bp_cur < bcache.host_shell_pairs.size()) {
                            const int bp_idx = static_cast<int>(bp_cur);
                            const auto& bp = bcache.host_shell_pairs[bp_cur];
                            if (use_schwarz &&
                                bp.schwarz_norm * f_bra[bp_cur] * max_ket_prod * abs_ps <
                                    eff_cutoff) {
                                ++bp_cur;
                                continue;
                            }
                            const int di = static_cast<int>(basis.shell_size(bp.i));
                            const int dj = static_cast<int>(basis.shell_size(bp.j));
                            const int dab = di * dj;
                            if (!metas.empty() &&
                                static_cast<std::size_t>(batch_ab_nbf + dab) > max_ab_batch) {
                                break;
                            }

                            bool any_ket = false;
                            for (std::size_t kp_idx = 0;
                                 kp_idx < bcache.host_shell_pairs.size();
                                 ++kp_idx) {
                                const auto& kp = bcache.host_shell_pairs[kp_idx];
                                if (use_schwarz &&
                                    bp.schwarz_norm * kp.schwarz_norm * abs_ps *
                                            f_bra[bp_cur] * f_ket[kp_idx] <
                                        eff_cutoff) {
                                    continue;
                                }
                                any_ket = true;
                                s1_tasks.push_back(
                                    {bp_idx, static_cast<int>(kp_idx), batch_ab_nbf, 0});
                            }

                            if (any_ket) {
                                Gen4cBraBatchMeta m{};
                                m.sh_i = bp.i;
                                m.sh_j = bp.j;
                                m.off_i = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.i)]);
                                m.off_j = static_cast<int>(sh2bf[static_cast<std::size_t>(bp.j)]);
                                m.dim_i = di;
                                m.dim_j = dj;
                                m.ab_base = batch_ab_nbf;
                                metas.push_back(m);
                                batch_ab_nbf += dab;
                            }
                            ++bp_cur;
                        }
                        if (metas.empty()) continue;

                        GpuScratchScope batch_scope(ws_impl.scratch_arena, stream);
                        const std::size_t m_rows =
                            static_cast<std::size_t>(batch_ab_nbf) * r_len;
                        Gen4cBraBatchMeta* d_metas = nullptr;
                        double* d_Q1 = nullptr;
                        launch_gen_4c_mo_stage1_batch(
                            batch_scope, bcache, ws_impl, nterms, ev.prescaled_by(),
                            d_c3_ptr, r_len, nbf, max_y_stride, max_ncart4,
                            metas, s1_tasks, m_rows, d_metas, d_Q1);

                        double* d_H_tilde = batch_scope.alloc<double>(m_rows * s_len);
                        launch_gpu_dgemm(
                            false, false, m_rows, s_len, nbf,
                            1.0, d_Q1, nbf, d_c4_ptr, c4_ldb,
                            0.0, d_H_tilde, s_len, stream);

                        const unsigned int blks = static_cast<unsigned int>(metas.size());
                        gen_4c_mo_stage3_kernel<<<blks, 256u, 0, stream>>>(
                            d_metas, static_cast<int>(metas.size()),
                            d_H_tilde, d_c1_inner_ptr,
                            nbf, pi_len, rs_len, d_V);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }

                    // Stage 4: sub-window `q` so `d_W` fits in <= 64 MB, using 64x64 DGEMM!
                    const std::size_t q_cap = std::clamp<std::size_t>(
                        nmo_2, 1u,
                        std::max<std::size_t>(
                            1u, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, n_prs)));
                    for (std::size_t q0 = 0; q0 < nmo_2; q0 += q_cap) {
                        GpuScratchScope q_scope(ws_impl.scratch_arena, stream);
                        const std::size_t q_len = std::min<std::size_t>(q_cap, nmo_2 - q0);
                        const std::size_t w_elems = n_prs * q_len;
                        double* d_W = q_scope.alloc<double>(w_elems);
                        launch_gpu_dgemm(
                            false, false, n_prs, q_len, nbf,
                            1.0, d_V, nbf, d_C2_ptr + q0, nmo_2,
                            0.0, d_W, q_len, stream);

                        const unsigned int s4_blks =
                            static_cast<unsigned int>((w_elems + 255u) / 256u);
                        gen_4c_mo_permute_kernel<<<s4_blks, 256u, 0, stream>>>(
                            d_W, pi_len, q0, q_len, r0, r_len, s0, s_len,
                            nmo_2, nmo_3, nmo_4,
                            d_eri_sub + pi0 * qrs_stride);
                        LIBAOINT_CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
        }

        if (!io_is_device) {
            outer_scope.copy_d2h(
                eri_mo_out_or_d + (p_sub0 - p_begin) * qrs_stride,
                d_eri_sub_buf,
                p_len * qrs_stride);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace libaoint::gpu::detail
