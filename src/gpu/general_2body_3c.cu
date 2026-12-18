// SPDX-License-Identifier: Apache-2.0
//
// Native CUDA GPU evaluators, DF/RI-J/RI-K contractions, nuclear derivative
// contractions, skeleton response builders, and AO->MO transforms for 3-centre
// (`BraKet::xs_xx` & `BraKet::xx_xs`) general isotropic two-body operators.

#include "general_2body_kernels.cuh"

#include "ao_transform.cuh"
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
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu::detail {

namespace {

inline constexpr int kGen3cBlockThreads = 128;
inline constexpr std::size_t kMaxGen3cChunkDoubles = 16u * 1024u * 1024u;  // 128 MB cap

struct Gen3cBlockTask {
    int aux_sh = 0;
    int obs_pair_idx = 0;
    int r1 = 0;
    int r2 = 0;
    int r3 = 0;
    std::uint8_t swapped_obs = 0;
    std::uint8_t pad[3]{};
};

struct Gen2cPairTask {
    int p = 0;
    int q = 0;
};

// Reusable block-cooperative canonical 3c `d0` AO evaluator `[dim_P, dim_hi, dim_lo]`.
__device__ const double* eval_gen_3c_d0_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart0,
    double* __restrict__ cart1) noexcept
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < ncart3; k += static_cast<int>(blockDim.x)) {
        cart0[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2;
    const int zero4[4] = {0, 0, 0, 0};
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1, l2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            accumulate_general_4c_single_deriv_cart_block_device(
                lp, 0, l1, l2, zero4, zero4, zero4,
                bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf, cart0);
        }
    }

    return block_transform_3axis_scaled_device(
        lp, l1, l2,
        static_cast<GpuAxisMode>(sp.axis_mode),
        static_cast<GpuAxisMode>(s_hi.axis_mode),
        static_cast<GpuAxisMode>(s_lo.axis_mode),
        prescale, *tables.fused_xform, cart0, cart1);
}

// Reusable block-cooperative canonical 3c `d1` AO evaluator `[9, dim_P, dim_hi, dim_lo]`
// (`(P_xyz, hi_xyz, lo_xyz)`).
__device__ void eval_gen_3c_d1_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart6,      // [6 * ncart3]
    double* __restrict__ xform_tmp,  // [ncart3]
    double* __restrict__ ao9_out) noexcept  // [9 * ao_sz]
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < 6 * ncart3; k += static_cast<int>(blockDim.x)) {
        cart6[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2 + 1;
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1 + 1, l2 + 1, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                    s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            for (int kpos = 0; kpos < 2; ++kpos) {
                for (int ax = 0; ax < 3; ++ax) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    if (ax == 0) dx[2 + kpos] = 1;
                    else if (ax == 1) dy[2 + kpos] = 1;
                    else dz[2 + kpos] = 1;

                    accumulate_general_4c_single_deriv_cart_block_device(
                        lp, 0, l1, l2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                        cart6 + (3 * kpos + ax) * ncart3);
                }
            }
        }
    }

    const int ao_sz = sp.dim_out * s_hi.dim_out * s_lo.dim_out;
    for (int s = 0; s < 6; ++s) {
        const double* ao = block_transform_3axis_scaled_device(
            lp, l1, l2,
            static_cast<GpuAxisMode>(sp.axis_mode),
            static_cast<GpuAxisMode>(s_hi.axis_mode),
            static_cast<GpuAxisMode>(s_lo.axis_mode),
            prescale, *tables.fused_xform,
            cart6 + s * ncart3, xform_tmp);
        double* dst = ao9_out + (3 + s) * ao_sz;
        for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
            dst[k] = ao[k];
        }
        __syncthreads();
    }
    for (int ax = 0; ax < 3; ++ax) {
        const double* d_o1 = ao9_out + (3 + ax) * ao_sz;
        const double* d_o2 = ao9_out + (6 + ax) * ao_sz;
        double* d_p = ao9_out + ax * ao_sz;
        for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
            d_p[k] = -(d_o1[k] + d_o2[k]);
        }
    }
    __syncthreads();
}

// Reusable block-cooperative canonical 3c `d2` AO evaluator `[45, dim_P, dim_hi, dim_lo]`.
__device__ void eval_gen_3c_d2_canonical_block_device(
    const GpuAuxShellEntry& sp,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellPairEntry& op_entry,
    const GpuShellData& s_hi,
    const GpuShellData& s_lo,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    const GpuMathTablesView& tables,
    double* __restrict__ s_R,
    double s_E_bra[3][kGenHermiteEAxisSize],
    double s_E_ket[3][kGenHermiteEAxisSize],
    double* __restrict__ s_G,
    const std::uint8_t s_tuv[680][3],
    double* __restrict__ y_buf,
    double* __restrict__ cart21,     // [21 * ncart3]
    double* __restrict__ xform_tmp,  // [ncart3]
    double* __restrict__ ao45_out) noexcept  // [45 * ao_sz]
{
    const int lp = sp.l, l1 = s_hi.l, l2 = s_lo.l;
    const int ncart3 = gpu_ncart(lp) * gpu_ncart(l1) * gpu_ncart(l2);
    for (int k = static_cast<int>(threadIdx.x); k < 21 * ncart3; k += static_cast<int>(blockDim.x)) {
        cart21[k] = 0.0;
    }
    __syncthreads();

    const int L = lp + l1 + l2 + 2;
    const auto& H = *tables.hermite24;
    const GpuRysPreparedPair* a_pp = aux_prims + sp.prim_pair_offset;
    const GpuRysPreparedPair* o_pp = obs_prims + op_entry.prim_pair_offset;

    for (int ip = 0; ip < sp.nprim_pairs; ++ip) {
        const GpuRysPreparedPair bp = a_pp[ip];
        if (threadIdx.x < 3) {
            build_gen_hermite_e_axis_device(lp, 0, bp.half_inv, 0.0, 0.0, s_E_bra[threadIdx.x]);
        }
        __syncthreads();

        for (int ik = 0; ik < op_entry.nprim_pairs; ++ik) {
            const GpuRysPreparedPair kp = o_pp[ik];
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
                    l1 + 2, l2 + 2, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax],
                    s_E_ket[ax]);
            }
            __syncthreads();

            eval_tetrahedral_hermite_r_inplace_block_device(L, H, s_G, pq, s_R);

            int b21 = 0;
            for (int p = 0; p < 6; ++p) {
                for (int q = p; q < 6; ++q, ++b21) {
                    int dx[4]{0, 0, 0, 0}, dy[4]{0, 0, 0, 0}, dz[4]{0, 0, 0, 0};
                    const int pos_p = 2 + (p / 3), ax_p = p % 3;
                    const int pos_q = 2 + (q / 3), ax_q = q % 3;
                    if (ax_p == 0) ++dx[pos_p];
                    else if (ax_p == 1) ++dy[pos_p];
                    else ++dz[pos_p];
                    if (ax_q == 0) ++dx[pos_q];
                    else if (ax_q == 1) ++dy[pos_q];
                    else ++dz[pos_q];

                    accumulate_general_4c_single_deriv_cart_block_device(
                        lp, 0, l1, l2, dx, dy, dz,
                        bp.two_alpha_a, 0.0, kp.two_alpha_a, kp.two_alpha_b,
                        s_E_bra, s_E_ket, s_R, s_tuv, H, y_buf,
                        cart21 + b21 * ncart3);
                }
            }
        }
    }

    const int ao_sz = sp.dim_out * s_hi.dim_out * s_lo.dim_out;
    int b21 = 0;
    for (int p = 0; p < 6; ++p) {
        for (int q = p; q < 6; ++q, ++b21) {
            const double* ao = block_transform_3axis_scaled_device(
                lp, l1, l2,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(s_hi.axis_mode),
                static_cast<GpuAxisMode>(s_lo.axis_mode),
                prescale, *tables.fused_xform,
                cart21 + b21 * ncart3, xform_tmp);
            double* dst = ao45_out + gpu_tri_index(9, 3 + p, 3 + q) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = ao[k];
            }
            __syncthreads();
        }
    }

    auto get_obs = [&](int c1, int c2) -> const double* {
        const int lo = (c1 < c2) ? c1 : c2;
        const int hi = (c1 < c2) ? c2 : c1;
        return ao45_out + gpu_tri_index(9, lo, hi) * ao_sz;
    };
    for (int ax = 0; ax < 3; ++ax) {
        for (int q = 3; q < 9; ++q) {
            const double* s1 = get_obs(3 + ax, q);
            const double* s2 = get_obs(6 + ax, q);
            double* dst = ao45_out + gpu_tri_index(9, ax, q) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = -(s1[k] + s2[k]);
            }
        }
    }
    __syncthreads();
    for (int ax1 = 0; ax1 < 3; ++ax1) {
        for (int ax2 = ax1; ax2 < 3; ++ax2) {
            const double* r1 = get_obs(ax1, 3 + ax2);
            const double* r2 = get_obs(ax1, 6 + ax2);
            double* dst = ao45_out + gpu_tri_index(9, ax1, ax2) * ao_sz;
            for (int k = static_cast<int>(threadIdx.x); k < ao_sz; k += static_cast<int>(blockDim.x)) {
                dst[k] = -(r1[k] + r2[k]);
            }
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// 3c CUDA Kernels (`<= 30.7 KB < 48 KB` static shared memory)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_block_kernel(
    const Gen3cBlockTask* __restrict__ tasks,
    int num_tasks,
    bool p_on_bra,
    int deriv_order,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen3cBlockTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;

        // Canonical center `0` is `P`, `1` is `hi`, `2` is `lo`.
        int out_center_of_can[3];
        if (p_on_bra) {
            out_center_of_can[0] = 0;
            out_center_of_can[1] = task.swapped_obs ? 2 : 1;
            out_center_of_can[2] = task.swapped_obs ? 1 : 2;
        } else {
            out_center_of_can[0] = 2;
            out_center_of_can[1] = task.swapped_obs ? 1 : 0;
            out_center_of_can[2] = task.swapped_obs ? 0 : 1;
        }

        auto scatter_3c_set = [&](int out_set, const double* ao_src) {
            double* plane = d_out + static_cast<std::size_t>(out_set) * set_vol;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                const int a_lo = idx % d2;
                const int tmp = idx / d2;
                const int a_hi = tmp % d1;
                const int a_p = tmp / d1;

                const int a_o1 = task.swapped_obs ? a_lo : a_hi;
                const int a_o2 = task.swapped_obs ? a_hi : a_lo;
                std::size_t o1 = 0, o2 = 0, o3 = 0;
                if (p_on_bra) {
                    o1 = static_cast<std::size_t>(task.r1 + a_p);
                    o2 = static_cast<std::size_t>(task.r2 + a_o1);
                    o3 = static_cast<std::size_t>(task.r3 + a_o2);
                } else {
                    o1 = static_cast<std::size_t>(task.r1 + a_o1);
                    o2 = static_cast<std::size_t>(task.r2 + a_o2);
                    o3 = static_cast<std::size_t>(task.r3 + a_p);
                }
                plane[(o1 * n2 + o2) * n3 + o3] = ao_src[idx];
            }
        };

        if (deriv_order == 0) {
            const double* ao = eval_gen_3c_d0_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, x_buf);
            scatter_3c_set(0, ao);
        } else if (deriv_order == 1) {
            const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
            double* xform_tmp = x_buf;
            double* ao9 = x_buf + ncart3;
            eval_gen_3c_d1_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, xform_tmp, ao9);
            for (int c_can = 0; c_can < 3; ++c_can) {
                const int c_out = out_center_of_can[c_can];
                for (int ax = 0; ax < 3; ++ax) {
                    scatter_3c_set(3 * c_out + ax, ao9 + (3 * c_can + ax) * ao_sz);
                }
            }
        } else {
            const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
            double* xform_tmp = x_buf;
            double* ao45 = x_buf + ncart3;
            eval_gen_3c_d2_canonical_block_device(
                sp, aux_prims, op, s_hi, s_lo, obs_prims,
                d_terms, nterms, prescale, tables,
                s_R, s_E_bra, s_E_ket, s_G, s_tuv,
                y_buf, c_buf, xform_tmp, ao45);
            for (int p = 0; p < 9; ++p) {
                const int out_p = 3 * out_center_of_can[p / 3] + (p % 3);
                for (int q = p; q < 9; ++q) {
                    const int out_q = 3 * out_center_of_can[q / 3] + (q % 3);
                    const int lo = (out_p < out_q) ? out_p : out_q;
                    const int hi = (out_p < out_q) ? out_q : out_p;
                    scatter_3c_set(gpu_tri_index(9, lo, hi), ao45 + gpu_tri_index(9, p, q) * ao_sz);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_to_aux_batch_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t naux,
    std::size_t ndens,
    const double* __restrict__ D_batch,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ v_aux_batch)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const double* ao = eval_gen_3c_d0_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, cart0, cart1);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;

        const std::size_t total_work = ndens * static_cast<std::size_t>(dp);
        for (std::size_t w = threadIdx.x; w < total_work; w += kGen3cBlockThreads) {
            const std::size_t dm = w / static_cast<std::size_t>(dp);
            const int ap = static_cast<int>(w % static_cast<std::size_t>(dp));
            const double* D = D_batch + dm * mat_elems;
            const double* ao_p = ao + ap * d12;

            double acc = 0.0;
            for (int a1 = 0; a1 < d1; ++a1) {
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                for (int a2 = 0; a2 < d2; ++a2) {
                    const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                    const double d_val =
                        same_ij ? D[mu * nbf + nu] : (D[mu * nbf + nu] + D[nu * nbf + mu]);
                    acc = std::fma(ao_p[a1 * d2 + a2], d_val, acc);
                }
            }
            if (acc != 0.0) {
                gpu_atomic_add_f64(
                    v_aux_batch + dm * naux + off_p + static_cast<std::size_t>(ap), acc);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_from_aux_batch_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t naux,
    std::size_t nvecs,
    const double* __restrict__ c_aux_batch,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ J_batch)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const double* ao = eval_gen_3c_d0_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, cart0, cart1);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;

        const std::size_t total_work = nvecs * static_cast<std::size_t>(d12);
        for (std::size_t w = threadIdx.x; w < total_work; w += kGen3cBlockThreads) {
            const std::size_t v = w / static_cast<std::size_t>(d12);
            const int ij = static_cast<int>(w % static_cast<std::size_t>(d12));
            const int a1 = ij / d2;
            const int a2 = ij % d2;
            const double* cv = c_aux_batch + v * naux + off_p;

            double acc = 0.0;
            for (int ap = 0; ap < dp; ++ap) {
                acc = std::fma(cv[ap], ao[ap * d12 + ij], acc);
            }
            if (acc != 0.0) {
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                double* J = J_batch + v * mat_elems;
                gpu_atomic_add_f64(J + mu * nbf + nu, acc);
                if (!same_ij) {
                    gpu_atomic_add_f64(J + nu * nbf + mu, acc);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv1_contract_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    int aux_sh_base,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ d_c_aux,      // non-null for `contract_3c_deriv1`, nullptr for `mo_deriv1`
    const double* __restrict__ d_D_or_Deff,  // `[nbf, nbf]` if `d_c_aux != nullptr`, else `[chunk_naux, nbf, nbf]`
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_grad)
{
    __shared__ double s_R[1140];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen3cBlockThreads];

    init_hermite_tuv_lookup_block_device(6, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const int aux_sh = aux_sh_base + task.aux_sh;
        const GpuAuxShellEntry sp = aux_shells[aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        if (sp.atom >= 0 && sp.atom == s_hi.atom && sp.atom == s_lo.atom) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao9 = x_buf + ncart3;
        eval_gen_3c_d1_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao9);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;
        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const double* blk = ao9 + s * ao_sz;

            double partial = 0.0;
            for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                const int a2 = idx % d2;
                const int tmp = idx / d2;
                const int a1 = tmp % d1;
                const int ap = tmp / d1;

                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                double w = 0.0;
                if (d_c_aux != nullptr) {
                    const double d_val = same_ij
                        ? d_D_or_Deff[mu * nbf + nu]
                        : (d_D_or_Deff[mu * nbf + nu] + d_D_or_Deff[nu * nbf + mu]);
                    w = d_c_aux[off_p + static_cast<std::size_t>(ap)] * d_val;
                } else {
                    const std::size_t p_rel =
                        (off_p - aux_bf_base) + static_cast<std::size_t>(ap);
                    const double* Dp = d_D_or_Deff + p_rel * mat_elems;
                    w = same_ij ? Dp[mu * nbf + nu] : (Dp[mu * nbf + nu] + Dp[nu * nbf + mu]);
                }
                partial = std::fma(w, blk[idx], partial);
            }
            s_red[threadIdx.x] = partial;
            __syncthreads();
            for (int stride = kGen3cBlockThreads >> 1; stride > 0; stride >>= 1) {
                if (static_cast<int>(threadIdx.x) < stride) {
                    s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && s_red[0] != 0.0) {
                gpu_atomic_add_f64(d_grad + 3 * atom + (s % 3), s_red[0]);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv2_contract_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    int aux_sh_base,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    int natoms,
    const double* __restrict__ d_c_aux,
    const double* __restrict__ d_D_or_Deff,
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_hess)
{
    __shared__ double s_R[816];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];
    __shared__ double s_red[kGen3cBlockThreads];

    init_hermite_tuv_lookup_block_device(5, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const int aux_sh = aux_sh_base + task.aux_sh;
        const GpuAuxShellEntry sp = aux_shells[aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        if (sp.atom >= 0 && sp.atom == s_hi.atom && sp.atom == s_lo.atom) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao45 = x_buf + ncart3;
        eval_gen_3c_d2_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao45);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int ao_sz = dp * d1 * d2;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);
        const std::size_t mat_elems = nbf * nbf;
        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};

        for (int p = 0; p < 9; ++p) {
            const int a_p = atoms[p / 3];
            if (a_p < 0 || a_p >= natoms) continue;
            for (int q = p; q < 9; ++q) {
                const int a_q = atoms[q / 3];
                if (a_q < 0 || a_q >= natoms) continue;
                const double* blk = ao45 + gpu_tri_index(9, p, q) * ao_sz;

                double partial = 0.0;
                for (int idx = static_cast<int>(threadIdx.x); idx < ao_sz; idx += kGen3cBlockThreads) {
                    const int i2 = idx % d2;
                    const int tmp = idx / d2;
                    const int i1 = tmp % d1;
                    const int ip = tmp / d1;

                    const std::size_t mu = off_1 + static_cast<std::size_t>(i1);
                    const std::size_t nu = off_2 + static_cast<std::size_t>(i2);
                    double w = 0.0;
                    if (d_c_aux != nullptr) {
                        const double d_val = same_ij
                            ? d_D_or_Deff[mu * nbf + nu]
                            : (d_D_or_Deff[mu * nbf + nu] + d_D_or_Deff[nu * nbf + mu]);
                        w = d_c_aux[off_p + static_cast<std::size_t>(ip)] * d_val;
                    } else {
                        const std::size_t p_rel =
                            (off_p - aux_bf_base) + static_cast<std::size_t>(ip);
                        const double* Dp = d_D_or_Deff + p_rel * mat_elems;
                        w = same_ij ? Dp[mu * nbf + nu] : (Dp[mu * nbf + nu] + Dp[nu * nbf + mu]);
                    }
                    partial = std::fma(w, blk[idx], partial);
                }
                s_red[threadIdx.x] = partial;
                __syncthreads();
                for (int stride = kGen3cBlockThreads >> 1; stride > 0; stride >>= 1) {
                    if (static_cast<int>(threadIdx.x) < stride) {
                        s_red[threadIdx.x] += s_red[threadIdx.x + stride];
                    }
                    __syncthreads();
                }
                if (threadIdx.x == 0 && s_red[0] != 0.0) {
                    const std::size_t xp =
                        3u * static_cast<std::size_t>(a_p) + static_cast<std::size_t>(p % 3);
                    const std::size_t xq =
                        3u * static_cast<std::size_t>(a_q) + static_cast<std::size_t>(q % 3);
                    gpu_atomic_add_f64(d_hess + xp * ncoords + xq, s_red[0]);
                    if (p != q) {
                        gpu_atomic_add_f64(d_hess + xq * ncoords + xp, s_red[0]);
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_deriv1_to_from_aux_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    bool mode_to_aux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t naux,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_in,   // `D [nbf,nbf]` if `mode_to_aux`, else `c_aux [naux]`
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_out)        // `[sub_nc, naux]` or `[sub_nc, nbf, nbf]`
{
    __shared__ double s_R[1140];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(6, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms[0] >= 0 && atoms[0] == atoms[1] && atoms[0] == atoms[2]) continue;

        bool any_active = false;
        for (int c = 0; c < 3; ++c) {
            if (atoms[c] >= 0 && atoms[c] < natoms) {
                for (int ax = 0; ax < 3; ++ax) {
                    const auto x = static_cast<std::size_t>(3 * atoms[c] + ax);
                    if (x >= sub_c0 && x < sub_c1) any_active = true;
                }
            }
        }
        if (!any_active) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao9 = x_buf + ncart3;
        eval_gen_3c_d1_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao9);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const int ao_sz = dp * d12;
        const bool same_ij = (op.i == op.j);
        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const auto x = static_cast<std::size_t>(3 * atom + (s % 3));
            if (x < sub_c0 || x >= sub_c1) continue;
            const std::size_t rel_x = x - sub_c0;
            const double* blk = ao9 + s * ao_sz;

            if (mode_to_aux) {
                double* dst = d_out + rel_x * naux;
                for (int ap = static_cast<int>(threadIdx.x); ap < dp; ap += kGen3cBlockThreads) {
                    const double* ao_p = blk + ap * d12;
                    double acc = 0.0;
                    for (int a1 = 0; a1 < d1; ++a1) {
                        const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                        for (int a2 = 0; a2 < d2; ++a2) {
                            const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                            const double d_val = same_ij
                                ? d_in[mu * nbf + nu]
                                : (d_in[mu * nbf + nu] + d_in[nu * nbf + mu]);
                            acc = std::fma(ao_p[a1 * d2 + a2], d_val, acc);
                        }
                    }
                    if (acc != 0.0) {
                        gpu_atomic_add_f64(dst + off_p + static_cast<std::size_t>(ap), acc);
                    }
                }
            } else {
                double* J = d_out + rel_x * (nbf * nbf);
                for (int ij = static_cast<int>(threadIdx.x); ij < d12; ij += kGen3cBlockThreads) {
                    const int a1 = ij / d2;
                    const int a2 = ij % d2;
                    double acc = 0.0;
                    for (int ap = 0; ap < dp; ++ap) {
                        acc = std::fma(
                            d_in[off_p + static_cast<std::size_t>(ap)], blk[ap * d12 + ij], acc);
                    }
                    if (acc != 0.0) {
                        const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                        const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                        gpu_atomic_add_f64(J + mu * nbf + nu, acc);
                        if (!same_ij) {
                            gpu_atomic_add_f64(J + nu * nbf + mu, acc);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_half_transform_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_nmo,
    const double* __restrict__ d_C_sub,   // [nbf, sub_nmo]
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ d_B_out,         // [sub_naux, nbf, nmo_out_ld]
    std::size_t mo_col_off,
    std::size_t nmo_out_ld)
{
    __shared__ double s_R[1540];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(7, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* cart0 = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* cart1 = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const double* ao = eval_gen_3c_d0_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, cart0, cart1);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const bool same_ij = (op.i == op.j);
        const std::size_t p_rel0 = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        // `B[P_rel, mu, m] += sum_nu (P | mu nu) C[nu, m]`
        const std::size_t work1 = static_cast<std::size_t>(dp * d1) * sub_nmo;
        for (std::size_t w = threadIdx.x; w < work1; w += kGen3cBlockThreads) {
            const std::size_t m = w % sub_nmo;
            const int pa1 = static_cast<int>(w / sub_nmo);
            const int ap = pa1 / d1;
            const int a1 = pa1 % d1;

            double acc = 0.0;
            const double* row = ao + ap * d12 + a1 * d2;
            for (int a2 = 0; a2 < d2; ++a2) {
                acc = std::fma(
                    row[a2], d_C_sub[(off_2 + static_cast<std::size_t>(a2)) * sub_nmo + m], acc);
            }
            if (acc != 0.0) {
                const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                gpu_atomic_add_f64(
                    d_B_out + (P_rel * nbf + mu) * nmo_out_ld + mo_col_off + m, acc);
            }
        }
        if (!same_ij) {
            const std::size_t work2 = static_cast<std::size_t>(dp * d2) * sub_nmo;
            for (std::size_t w = threadIdx.x; w < work2; w += kGen3cBlockThreads) {
                const std::size_t m = w % sub_nmo;
                const int pa2 = static_cast<int>(w / sub_nmo);
                const int ap = pa2 / d2;
                const int a2 = pa2 % d2;

                double acc2 = 0.0;
                const double* ao_p = ao + ap * d12 + a2;
                for (int a1 = 0; a1 < d1; ++a1) {
                    acc2 = std::fma(
                        ao_p[a1 * d2],
                        d_C_sub[(off_1 + static_cast<std::size_t>(a1)) * sub_nmo + m],
                        acc2);
                }
                if (acc2 != 0.0) {
                    const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                    const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                    gpu_atomic_add_f64(
                        d_B_out + (P_rel * nbf + nu) * nmo_out_ld + mo_col_off + m, acc2);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kGen3cBlockThreads) void gen_3c_half_transform_deriv1_kernel(
    const Df3cContractTask* __restrict__ tasks,
    int num_tasks,
    std::size_t aux_bf_base,
    std::size_t sub_naux,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    const GpuRysPreparedPair* __restrict__ aux_prims,
    const GpuShellData* __restrict__ obs_shells,
    const GpuShellPairEntry* __restrict__ obs_pairs,
    const GpuRysPreparedPair* __restrict__ obs_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_C_sub,   // [nbf, sub_nmo]
    double* __restrict__ global_y_scratch,
    std::size_t y_stride,
    double* __restrict__ global_cart_scratch,
    std::size_t cart_stride,
    double* __restrict__ global_xform_scratch,
    std::size_t xform_stride,
    double* __restrict__ d_B_deriv_out)   // [sub_nc, sub_naux, nbf, sub_nmo]
{
    __shared__ double s_R[1140];
    __shared__ double s_E_bra[3][kGenHermiteEAxisSize];
    __shared__ double s_E_ket[3][kGenHermiteEAxisSize];
    __shared__ double s_G[26];
    __shared__ std::uint8_t s_tuv[680][3];

    init_hermite_tuv_lookup_block_device(6, *tables.hermite24, s_tuv);

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * y_stride;
    double* c_buf = global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * cart_stride;
    double* x_buf = global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * xform_stride;

    const std::size_t coord_stride = sub_naux * nbf * sub_nmo;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Df3cContractTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = aux_shells[task.aux_sh];
        const GpuShellPairEntry op = obs_pairs[task.obs_pair_idx];
        const GpuShellData s_hi = obs_shells[op.i];
        const GpuShellData s_lo = obs_shells[op.j];

        const int atoms[3] = {sp.atom, s_hi.atom, s_lo.atom};
        if (atoms[0] >= 0 && atoms[0] == atoms[1] && atoms[0] == atoms[2]) continue;

        bool any_active = false;
        for (int c = 0; c < 3; ++c) {
            if (atoms[c] >= 0 && atoms[c] < natoms) {
                for (int ax = 0; ax < 3; ++ax) {
                    const auto x = static_cast<std::size_t>(3 * atoms[c] + ax);
                    if (x >= sub_c0 && x < sub_c1) any_active = true;
                }
            }
        }
        if (!any_active) continue;

        const int ncart3 = gpu_ncart(sp.l) * gpu_ncart(s_hi.l) * gpu_ncart(s_lo.l);
        double* xform_tmp = x_buf;
        double* ao9 = x_buf + ncart3;
        eval_gen_3c_d1_canonical_block_device(
            sp, aux_prims, op, s_hi, s_lo, obs_prims,
            d_terms, nterms, prescale, tables,
            s_R, s_E_bra, s_E_ket, s_G, s_tuv,
            y_buf, c_buf, xform_tmp, ao9);

        const int dp = sp.dim_out, d1 = s_hi.dim_out, d2 = s_lo.dim_out;
        const int d12 = d1 * d2;
        const int ao_sz = dp * d12;
        const bool same_ij = (op.i == op.j);
        const std::size_t p_rel0 = static_cast<std::size_t>(sp.bf_offset) - aux_bf_base;
        const auto off_1 = static_cast<std::size_t>(s_hi.bf_offset);
        const auto off_2 = static_cast<std::size_t>(s_lo.bf_offset);

        for (int s = 0; s < 9; ++s) {
            const int atom = atoms[s / 3];
            if (atom < 0 || atom >= natoms) continue;
            const auto x = static_cast<std::size_t>(3 * atom + (s % 3));
            if (x < sub_c0 || x >= sub_c1) continue;
            double* B_x = d_B_deriv_out + (x - sub_c0) * coord_stride;
            const double* blk = ao9 + s * ao_sz;

            const std::size_t work1 = static_cast<std::size_t>(dp * d1) * sub_nmo;
            for (std::size_t w = threadIdx.x; w < work1; w += kGen3cBlockThreads) {
                const std::size_t m = w % sub_nmo;
                const int pa1 = static_cast<int>(w / sub_nmo);
                const int ap = pa1 / d1;
                const int a1 = pa1 % d1;
                const double* row = blk + ap * d12 + a1 * d2;
                double acc = 0.0;
                for (int a2 = 0; a2 < d2; ++a2) {
                    acc = std::fma(
                        row[a2], d_C_sub[(off_2 + static_cast<std::size_t>(a2)) * sub_nmo + m], acc);
                }
                if (acc != 0.0) {
                    const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                    const std::size_t mu = off_1 + static_cast<std::size_t>(a1);
                    gpu_atomic_add_f64(B_x + (P_rel * nbf + mu) * sub_nmo + m, acc);
                }
            }
            if (!same_ij) {
                const std::size_t work2 = static_cast<std::size_t>(dp * d2) * sub_nmo;
                for (std::size_t w = threadIdx.x; w < work2; w += kGen3cBlockThreads) {
                    const std::size_t m = w % sub_nmo;
                    const int pa2 = static_cast<int>(w / sub_nmo);
                    const int ap = pa2 / d2;
                    const int a2 = pa2 % d2;
                    const double* ao_p = blk + ap * d12 + a2;
                    double acc2 = 0.0;
                    for (int a1 = 0; a1 < d1; ++a1) {
                        acc2 = std::fma(
                            ao_p[a1 * d2],
                            d_C_sub[(off_1 + static_cast<std::size_t>(a1)) * sub_nmo + m],
                            acc2);
                    }
                    if (acc2 != 0.0) {
                        const std::size_t P_rel = p_rel0 + static_cast<std::size_t>(ap);
                        const std::size_t nu = off_2 + static_cast<std::size_t>(a2);
                        gpu_atomic_add_f64(B_x + (P_rel * nbf + nu) * sub_nmo + m, acc2);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 2c metric derivative contraction for `contract_3c_ri_exchange_deriv1`:
// `- sum_{R,S,m} B_tilde_L[R, mu, m] * V^{(x)}[R, S] * B_tilde_R[S, nu, m]`
// When `d_U_L == nullptr` (symmetric metric: `B_tilde_L == B_tilde_R`), only `d_U_R` is
// accumulated, cutting atomic traffic and temporary device memory in half.
__global__ void gen_rik_2c_deriv1_build_u_kernel(
    const Gen2cPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuAuxShellEntry* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ d_terms,
    int nterms,
    double prescale,
    GpuMathTablesView tables,
    std::size_t naux,
    std::size_t cols,                    // nbf * sub_nmo
    const double* __restrict__ d_Bt_L,   // [naux, cols]
    const double* __restrict__ d_Bt_R,   // [naux, cols]
    double* __restrict__ global_y_scratch,
    double* __restrict__ global_ao_scratch,
    double* __restrict__ d_U_L,          // [3, naux, cols] or nullptr when symmetric
    double* __restrict__ d_U_R)          // [3, naux, cols]
{
    __shared__ double s_R[680];
    __shared__ double s_cart0[784];
    __shared__ double s_cart1[784];

    double* y_buf = global_y_scratch + static_cast<std::size_t>(blockIdx.x) * 3360u;
    double* ao_buf = global_ao_scratch + static_cast<std::size_t>(blockIdx.x) * (3u * 784u);
    const std::size_t u_plane = naux * cols;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Gen2cPairTask task = tasks[t_idx];
        const GpuAuxShellEntry sp = shells[task.p];
        const GpuAuxShellEntry sq = shells[task.q];
        if (sp.atom == sq.atom) continue;

        const int dp = sp.dim_out;
        const int dq = sq.dim_out;
        const std::size_t ao_sz = static_cast<std::size_t>(dp) * dq;

        if (threadIdx.x == 0) {
            eval_general_2c_pair_blocks_serial_device(
                sp.l, sq.l,
                static_cast<GpuAxisMode>(sp.axis_mode),
                static_cast<GpuAxisMode>(sq.axis_mode),
                prims + sp.prim_pair_offset, sp.nprim_pairs,
                prims + sq.prim_pair_offset, sq.nprim_pairs,
                d_terms, nterms, /*deriv_order=*/1, prescale, tables,
                s_R, y_buf, s_cart0, s_cart1, ao_buf, ao_sz);
        }
        __syncthreads();

        const auto off_p = static_cast<std::size_t>(sp.bf_offset);
        const auto off_q = static_cast<std::size_t>(sq.bf_offset);

        for (int ax = 0; ax < 3; ++ax) {
            const double* blk = ao_buf + static_cast<std::size_t>(ax) * ao_sz;
            double* ul_ax =
                (d_U_L != nullptr) ? (d_U_L + static_cast<std::size_t>(ax) * u_plane) : nullptr;
            double* ur_ax = d_U_R + static_cast<std::size_t>(ax) * u_plane;

            for (std::size_t c = threadIdx.x; c < cols; c += blockDim.x) {
                for (int a = 0; a < dp; ++a) {
                    const std::size_t P = off_p + static_cast<std::size_t>(a);
                    double acc_r_p = 0.0;
                    double acc_l_p = 0.0;
                    for (int b = 0; b < dq; ++b) {
                        const std::size_t Q = off_q + static_cast<std::size_t>(b);
                        const double v = blk[a * dq + b];
                        acc_r_p = std::fma(v, d_Bt_R[Q * cols + c], acc_r_p);
                        if (ul_ax != nullptr) {
                            acc_l_p = std::fma(v, d_Bt_L[Q * cols + c], acc_l_p);
                        }
                    }
                    if (acc_r_p != 0.0) gpu_atomic_add_f64(ur_ax + P * cols + c, acc_r_p);
                    if (ul_ax != nullptr && acc_l_p != 0.0) {
                        gpu_atomic_add_f64(ul_ax + P * cols + c, acc_l_p);
                    }
                }
                if (task.p != task.q) {
                    for (int b = 0; b < dq; ++b) {
                        const std::size_t Q = off_q + static_cast<std::size_t>(b);
                        double acc_r_q = 0.0;
                        double acc_l_q = 0.0;
                        for (int a = 0; a < dp; ++a) {
                            const std::size_t P = off_p + static_cast<std::size_t>(a);
                            const double v = -blk[a * dq + b];
                            acc_r_q = std::fma(v, d_Bt_R[P * cols + c], acc_r_q);
                            if (ul_ax != nullptr) {
                                acc_l_q = std::fma(v, d_Bt_L[P * cols + c], acc_l_q);
                            }
                        }
                        if (acc_r_q != 0.0) gpu_atomic_add_f64(ur_ax + Q * cols + c, acc_r_q);
                        if (ul_ax != nullptr && acc_l_q != 0.0) {
                            gpu_atomic_add_f64(ul_ax + Q * cols + c, acc_l_q);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__global__ void gen_rik_2c_deriv1_accum_k_kernel(
    int naux_shells,
    const GpuAuxShellEntry* __restrict__ aux_shells,
    std::size_t naux,
    std::size_t nbf,
    std::size_t sub_nmo,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int natoms,
    const double* __restrict__ d_Bt_L,  // [naux, nbf, sub_nmo]
    const double* __restrict__ d_Bt_R,  // [naux, nbf, sub_nmo]
    const double* __restrict__ d_U_L,   // [3, naux, nbf, sub_nmo]
    const double* __restrict__ d_U_R,   // [3, naux, nbf, sub_nmo]
    double* __restrict__ d_K_win)       // [win_nc, nbf, nbf]
{
    const std::size_t nbf2 = nbf * nbf;
    const std::size_t win_nc = sub_c1 - sub_c0;
    const std::size_t total = win_nc * nbf2;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= total) return;

    const std::size_t rc = gid / nbf2;
    const std::size_t mn = gid % nbf2;
    const std::size_t mu = mn / nbf;
    const std::size_t nu = mn % nbf;

    const std::size_t x = sub_c0 + rc;
    const int target_atom = static_cast<int>(x / 3u);
    const int ax = static_cast<int>(x % 3u);
    if (target_atom < 0 || target_atom >= natoms) return;

    const std::size_t cols = nbf * sub_nmo;
    const double* ul_ax = d_U_L + static_cast<std::size_t>(ax) * (naux * cols);
    const double* ur_ax = d_U_R + static_cast<std::size_t>(ax) * (naux * cols);

    double acc = 0.0;
    for (int sh = 0; sh < naux_shells; ++sh) {
        const GpuAuxShellEntry sp = aux_shells[sh];
        if (sp.atom != target_atom) continue;
        const std::size_t p0 = static_cast<std::size_t>(sp.bf_offset);
        for (int a = 0; a < sp.dim_out; ++a) {
            const std::size_t R = p0 + static_cast<std::size_t>(a);
            const double* btl = d_Bt_L + R * cols + mu * sub_nmo;
            const double* ur = ur_ax + R * cols + nu * sub_nmo;
            const double* ul = ul_ax + R * cols + mu * sub_nmo;
            const double* btr = d_Bt_R + R * cols + nu * sub_nmo;
            for (std::size_t m = 0; m < sub_nmo; ++m) {
                acc = std::fma(btl[m], ur[m], acc);
                acc = std::fma(ul[m], btr[m], acc);
            }
        }
    }
    if (acc != 0.0) {
        d_K_win[gid] -= acc;
    }
}

std::vector<double> compute_aux_shell_vec_l1_max(
    const BasisContext& aux_basis,
    std::size_t nvecs,
    const double* c_aux_batch)
{
    const int nsh = aux_basis.nshells();
    const std::size_t naux = aux_basis.nbf();
    const auto& sh2bf = aux_basis.shell2bf();
    std::vector<double> bounds(static_cast<std::size_t>(nsh), 0.0);
    if (nvecs == 0 || c_aux_batch == nullptr) return bounds;

    for (int p = 0; p < nsh; ++p) {
        const std::size_t bf0 = sh2bf[static_cast<std::size_t>(p)];
        const std::size_t sz = aux_basis.shell_size(p);
        double best = 0.0;
        for (std::size_t v = 0; v < nvecs; ++v) {
            const double* cv = c_aux_batch + v * naux + bf0;
            double l1 = 0.0;
            for (std::size_t a = 0; a < sz; ++a) {
                l1 += std::abs(cv[a]);
            }
            if (l1 > best) best = l1;
        }
        bounds[static_cast<std::size_t>(p)] = best;
    }
    return bounds;
}

std::vector<Df3cContractTask> build_3c_canonical_tasks(
    const Evaluator& ev,
    const BasisContext& aux_basis,
    const BasisContext& obs_basis,
    int aux_begin,
    int aux_end,
    bool relative_aux_idx,
    const DeviceBasisCache& obs_cache,
    bool definite_sign,
    double eff_cutoff,
    const ShellBlockNorms* obs_dnorms = nullptr,
    const double* obs_shell_mo_l1 = nullptr,
    const double* aux_shell_vec_l1 = nullptr)
{
    const int d_ord = ev.deriv_order();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    if (sb == nullptr && d_ord == 0 && eff_cutoff > 0.0 && definite_sign) {
        auto_sb = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
            ev, obs_basis, aux_basis, 0);
        sb = auto_sb.get();
    }

    const ScreeningMethod scr_method = ev.screening_method();
    const bool unweighted =
        (obs_dnorms == nullptr) && (obs_shell_mo_l1 == nullptr) && (aux_shell_vec_l1 == nullptr);
    const bool use_ln =
        (sb == nullptr) && unweighted && (eff_cutoff > 0.0) &&
        (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;

    std::vector<double> aux_ln;
    if (use_ln) {
        aux_ln.resize(static_cast<std::size_t>(aux_end - aux_begin));
        for (int p = aux_begin; p < aux_end; ++p) {
            aux_ln[static_cast<std::size_t>(p - aux_begin)] =
                estimate_unit_ln_scr(aux_basis.shells()[static_cast<std::size_t>(p)], scr_method);
        }
    }

    const int nsh_obs = obs_basis.nshells();
    std::vector<Df3cContractTask> tasks;
    tasks.reserve(static_cast<std::size_t>(aux_end - aux_begin) *
                  obs_cache.host_shell_pairs.size());

    for (int p = aux_begin; p < aux_end; ++p) {
        if (aux_basis.shells()[static_cast<std::size_t>(p)].alpha.empty()) continue;
        double aux_fac = 1.0;
        if (aux_shell_vec_l1 != nullptr) {
            aux_fac = aux_shell_vec_l1[static_cast<std::size_t>(p)];
            if (!(aux_fac > 0.0)) continue;
        }

        for (std::size_t op_idx = 0; op_idx < obs_cache.host_shell_pairs.size(); ++op_idx) {
            const auto& op = obs_cache.host_shell_pairs[op_idx];
            double weight_fac = aux_fac;
            if (obs_dnorms != nullptr) {
                const double l1 =
                    obs_dnorms->pair_l1[static_cast<std::size_t>(op.i * nsh_obs + op.j)];
                const double d_fac = (op.i == op.j) ? l1 : (2.0 * l1);
                if (!(d_fac > 0.0)) continue;
                weight_fac *= d_fac;
            }
            if (obs_shell_mo_l1 != nullptr) {
                const double mo_fac = std::max(
                    obs_shell_mo_l1[static_cast<std::size_t>(op.i)],
                    obs_shell_mo_l1[static_cast<std::size_t>(op.j)]);
                if (!(mo_fac > 0.0)) continue;
                weight_fac *= mo_fac;
            }

            if (eff_cutoff > 0.0) {
                if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                    const double bnd =
                        sb->triplet_bound_d0(p, op.i, op.j) * abs_ps * weight_fac;
                    if (bnd < eff_cutoff) continue;
                } else if (use_ln) {
                    const double obs_ln = estimate_pair_ln_scr(
                        obs_basis.shells()[static_cast<std::size_t>(op.i)],
                        obs_basis.shells()[static_cast<std::size_t>(op.j)],
                        scr_method);
                    if (!pass_ln_pair(
                            aux_ln[static_cast<std::size_t>(p - aux_begin)], obs_ln, ln_cut)) {
                        continue;
                    }
                }
            }
            tasks.push_back({
                relative_aux_idx ? (p - aux_begin) : p,
                static_cast<int>(op_idx),
            });
        }
    }
    return tasks;
}

}  // namespace

void general_compute3c_block_gpu(
    const Evaluator& ev,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out_or_d_out,
    bool out_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::compute3c_block";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    const int d_ord = ev.deriv_order();
    if (d_ord < 0 || d_ord > 2) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order in {0, 1, 2}");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const BasisContext& b1 = p_on_bra ? aux_basis : obs_basis;
    const BasisContext& b2 = obs_basis;
    const BasisContext& b3 = p_on_bra ? obs_basis : aux_basis;
    if (s1_begin < 0 || s1_end < s1_begin || s1_end > b1.nshells() ||
        s2_begin < 0 || s2_end < s2_begin || s2_end > b2.nshells() ||
        s3_begin < 0 || s3_end < s3_begin || s3_end > b3.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": shell slice out of range");
    }
    check_3c_am_limits(aux_basis, obs_basis, d_ord);

    const std::size_t nsets = ev.nshellsets();
    const std::size_t n1 = b1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = b2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = b3.shell_range_nbf(s3_begin, s3_end);
    const std::size_t set_vol = checked_mul_size(
        n1, checked_mul_size(n2, n3, kCaller), kCaller);
    const std::size_t total_elems = checked_mul_size(nsets, set_vol, kCaller);
    if (total_elems == 0) return;
    if (out_or_d_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null output buffer");
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) {
        if (out_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_or_d_out, 0, total_elems * sizeof(double), stream));
        } else {
            std::fill_n(out_or_d_out, total_elems, 0.0);
        }
        return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, (d_ord == 0) ? ev.precision() : 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double abs_ps = std::abs(ev.prescaled_by());
    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    std::unique_ptr<SchwarzBounds> auto_sb;
    const SchwarzBounds* sb = ext_sb;
    if (sb == nullptr && d_ord == 0 && eff_cutoff > 0.0 && definite_sign) {
        auto_sb = ::libaoint::detail::try_make_evaluator_schwarz_bounds(
            ev, obs_basis, aux_basis, 0);
        sb = auto_sb.get();
    }
    const ScreeningMethod scr_method = ev.screening_method();
    const bool use_ln =
        (sb == nullptr) && (eff_cutoff > 0.0) && (scr_method != ScreeningMethod::Invalid);
    const double ln_cut = use_ln ? std::log(eff_cutoff) : 0.0;

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_mult = (d_ord == 0) ? 1u : ((d_ord == 1) ? 6u : 21u);
    const std::size_t x_mult = (d_ord == 0) ? 1u : ((d_ord == 1) ? 10u : 46u);

    const auto& sh2bf_1 = b1.shell2bf();
    const auto& sh2bf_2 = b2.shell2bf();
    const auto& sh2bf_3 = b3.shell2bf();
    const std::size_t bf2_0 = (s2_begin < s2_end) ? sh2bf_2[static_cast<std::size_t>(s2_begin)] : 0u;
    const std::size_t bf3_0 = (s3_begin < s3_end) ? sh2bf_3[static_cast<std::size_t>(s3_begin)] : 0u;

    auto run_s1_chunk = [&](int a0, int a1, double* d_target, std::size_t sub_n1) {
        const std::size_t sub_vol = sub_n1 * n2 * n3;
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(d_target, 0, nsets * sub_vol * sizeof(double), stream));
        const std::size_t bf1_0 = sh2bf_1[static_cast<std::size_t>(a0)];

        std::vector<Gen3cBlockTask> tasks;
        for (int s1 = a0; s1 < a1; ++s1) {
            for (int s2 = s2_begin; s2 < s2_end; ++s2) {
                for (int s3 = s3_begin; s3 < s3_end; ++s3) {
                    const int p_sh = p_on_bra ? s1 : s3;
                    const int o1_sh = p_on_bra ? s2 : s1;
                    const int o2_sh = p_on_bra ? s3 : s2;
                    const int hi = (o1_sh >= o2_sh) ? o1_sh : o2_sh;
                    const int lo = (o1_sh >= o2_sh) ? o2_sh : o1_sh;
                    const std::size_t tri =
                        static_cast<std::size_t>(hi) * (static_cast<std::size_t>(hi) + 1u) / 2u +
                        static_cast<std::size_t>(lo);
                    const int op_idx = ocache.host_tri_to_pair_idx[tri];
                    if (op_idx < 0) continue;

                    if (eff_cutoff > 0.0) {
                        if (sb != nullptr && d_ord == 0 && sb->has_aux()) {
                            const double bnd = sb->triplet_bound_d0(p_sh, o1_sh, o2_sh) * abs_ps;
                            if (bnd < eff_cutoff) continue;
                        } else if (use_ln) {
                            const double aux_e = estimate_unit_ln_scr(
                                aux_basis.shells()[static_cast<std::size_t>(p_sh)], scr_method);
                            const double obs_e = estimate_pair_ln_scr(
                                obs_basis.shells()[static_cast<std::size_t>(o1_sh)],
                                obs_basis.shells()[static_cast<std::size_t>(o2_sh)],
                                scr_method);
                            if (!pass_ln_pair(aux_e, obs_e, ln_cut)) continue;
                        }
                    }

                    Gen3cBlockTask t{};
                    t.aux_sh = p_sh;
                    t.obs_pair_idx = op_idx;
                    t.r1 = static_cast<int>(sh2bf_1[static_cast<std::size_t>(s1)] - bf1_0);
                    t.r2 = static_cast<int>(sh2bf_2[static_cast<std::size_t>(s2)] - bf2_0);
                    t.r3 = static_cast<int>(sh2bf_3[static_cast<std::size_t>(s3)] - bf3_0);
                    t.swapped_obs = (o1_sh < o2_sh) ? 1u : 0u;
                    tasks.push_back(t);
                }
            }
        }
        if (tasks.empty()) return;

        GpuScratchScope scratch(ws_impl.scratch_arena, stream);
        const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

        const std::size_t c_stride = c_mult * max_ncart3;
        const std::size_t x_stride = x_mult * max_ncart3;
        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + c_stride + x_stride);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride, stream);
        ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride, stream);

        gen_3c_block_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            p_on_bra, d_ord,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            n2, n3, sub_vol,
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), c_stride,
            ws_impl.d_block_xform_scratch.data(), x_stride,
            d_target);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    };

    if (out_is_device) {
        run_s1_chunk(s1_begin, s1_end, out_or_d_out, n1);
        return;
    }

    if (total_elems <= kMaxGen3cChunkDoubles) {
        ws_impl.d_df_out.ensure(total_elems, stream);
        run_s1_chunk(s1_begin, s1_end, ws_impl.d_df_out.data(), n1);
        ws_impl.d_df_out.download(out_or_d_out, total_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

    int a0 = s1_begin;
    std::size_t n1_cursor = 0;
    const std::size_t n23 = n2 * n3;
    while (a0 < s1_end) {
        int a1 = a0;
        std::size_t sub_n1 = 0;
        while (a1 < s1_end) {
            const std::size_t sz = b1.shell_size(a1);
            if (a1 > a0 && nsets * (sub_n1 + sz) * n23 > kMaxGen3cChunkDoubles) break;
            sub_n1 += sz;
            ++a1;
        }
        const std::size_t sub_vol = sub_n1 * n23;
        ws_impl.d_df_out.ensure(nsets * sub_vol, stream);
        run_s1_chunk(a0, a1, ws_impl.d_df_out.data(), sub_n1);
        for (std::size_t s = 0; s < nsets; ++s) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out_or_d_out + s * set_vol + n1_cursor * n23,
                ws_impl.d_df_out.data() + s * sub_vol,
                sub_vol * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n1_cursor += sub_n1;
        a0 = a1;
    }
}

void general_contract_3c_to_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t ndens,
    const double* D_batch_or_d,
    double* v_aux_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms_envelope)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_to_aux";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t d_elems = checked_mul_size(
        ndens, checked_mul_size(nbf, nbf, kCaller), kCaller);
    const std::size_t out_elems = checked_mul_size(ndens, naux, kCaller);

    if (ndens == 0) return;
    if (d_elems > 0 && D_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null D buffer");
    }
    if (out_elems > 0 && v_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null v_aux_out buffer");
    }
    if (buffers_overlap(D_batch_or_d, d_elems, v_aux_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": D and v_aux_out overlap");
    }
    if (!io_is_device) {
        validate_host_finite(D_batch_or_d, d_elems, "D", kCaller);
    }
    if (dnorms_envelope != nullptr) {
        validate_shell_block_norms(*dnorms_envelope, obs_basis, kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(v_aux_batch_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(v_aux_batch_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || d_elems == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ShellBlockNorms local_env;
    const ShellBlockNorms* dn_ptr = dnorms_envelope;
    if (dn_ptr == nullptr && !io_is_device) {
        local_env = compute_batch_shell_block_norms(obs_basis, ndens, D_batch_or_d);
        dn_ptr = &local_env;
    }
    if (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0)) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double raw_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();
    const double eff_cutoff = (dn_ptr != nullptr) ? raw_cutoff : 0.0;
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff, dn_ptr);
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

    const double* d_D_ptr = D_batch_or_d;
    double* d_v_ptr = v_aux_batch_or_d;
    if (!io_is_device) {
        ws_impl.d_D.upload(D_batch_or_d, d_elems, stream);
        ws_impl.d_aux_vec.zero(out_elems, stream);
        d_D_ptr = ws_impl.d_D.data();
        d_v_ptr = ws_impl.d_aux_vec.data();
    }

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart3);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);

    gen_3c_to_aux_batch_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, ndens,
        d_D_ptr,
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), max_ncart3,
        ws_impl.d_block_xform_scratch.data(),
        d_v_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        ws_impl.d_aux_vec.download(v_aux_batch_or_d, out_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_from_aux_batch_gpu(
    const Evaluator& ev,
    std::size_t nvecs,
    const double* c_aux_batch_or_d,
    double* J_batch_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_from_aux";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t c_elems = checked_mul_size(nvecs, naux, kCaller);
    const std::size_t out_elems = checked_mul_size(
        nvecs, checked_mul_size(nbf, nbf, kCaller), kCaller);

    if (nvecs == 0) return;
    if (c_elems > 0 && c_aux_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null c_aux buffer");
    }
    if (out_elems > 0 && J_batch_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null J_out buffer");
    }
    if (buffers_overlap(c_aux_batch_or_d, c_elems, J_batch_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": c_aux and J_out overlap");
    }
    if (!io_is_device) {
        validate_host_finite(c_aux_batch_or_d, c_elems, "c_aux", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(J_batch_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(J_batch_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || c_elems == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> aux_vec_l1;
    if (!io_is_device) {
        aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, nvecs, c_aux_batch_or_d);
        double max_l1 = 0.0;
        for (const double v : aux_vec_l1) max_l1 = std::max(max_l1, v);
        if (!(max_l1 > 0.0)) return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff =
        io_is_device ? 0.0 : ((cutoff >= 0.0) ? cutoff : ev.precision());
    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, eff_cutoff,
        /*obs_dnorms=*/nullptr,
        /*obs_shell_mo_l1=*/nullptr,
        io_is_device ? nullptr : aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

    const double* d_c_ptr = c_aux_batch_or_d;
    double* d_J_ptr = J_batch_or_d;
    if (!io_is_device) {
        ws_impl.d_aux_vec.upload(c_aux_batch_or_d, c_elems, stream);
        ws_impl.d_J.zero(out_elems, stream);
        d_c_ptr = ws_impl.d_aux_vec.data();
        d_J_ptr = ws_impl.d_J.data();
    }

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + 2u * max_ncart3);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);

    gen_3c_from_aux_batch_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, naux, nvecs,
        d_c_ptr,
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), max_ncart3,
        ws_impl.d_block_xform_scratch.data(),
        d_J_ptr);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());

    if (!io_is_device) {
        ws_impl.d_J.download(J_batch_or_d, out_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_deriv1_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* grad_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, kCaller);

    if (ncoords > 0 && grad_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null grad_out buffer");
    }
    if ((naux > 0 && c_aux == nullptr) || (mat_elems > 0 && D == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
    }
    if (buffers_overlap(c_aux, naux, grad_out, ncoords) ||
        buffers_overlap(D, mat_elems, grad_out, ncoords)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps grad_out");
    }
    validate_host_finite(c_aux, naux, "c_aux", kCaller);
    validate_host_finite(D, mat_elems, "D", kCaller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_shell_block_norms(*dn_ptr, obs_basis, kCaller);
    } else if (nbf > 0) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }

    if (ncoords > 0) std::fill_n(grad_out, ncoords, 0.0);
    if (ncoords == 0 || naux == 0 || mat_elems == 0 ||
        (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, 1u, c_aux);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0, dn_ptr, nullptr, aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_grad.zero(ncoords, stream);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride, stream);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride, stream);

    gen_3c_deriv1_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        0, 0u,
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, natoms,
        ws_impl.d_aux_vec.data(),
        ws_impl.d_D.data(),
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), c_stride,
        ws_impl.d_block_xform_scratch.data(), x_stride,
        ws_impl.d_grad.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_grad.download(grad_out, ncoords, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_3c_deriv2_gpu(
    const Evaluator& ev,
    const double* c_aux,
    const double* D,
    double* hess_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_deriv2";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 2) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 2");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 2);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t hess_elems = checked_mul_size(ncoords, ncoords, kCaller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, kCaller);

    if (hess_elems > 0 && hess_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null hess_out buffer");
    }
    if ((naux > 0 && c_aux == nullptr) || (mat_elems > 0 && D == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
    }
    if (buffers_overlap(c_aux, naux, hess_out, hess_elems) ||
        buffers_overlap(D, mat_elems, hess_out, hess_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps hess_out");
    }
    validate_host_finite(c_aux, naux, "c_aux", kCaller);
    validate_host_finite(D, mat_elems, "D", kCaller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        validate_shell_block_norms(*dn_ptr, obs_basis, kCaller);
    } else if (nbf > 0) {
        local_dn = compute_shell_block_norms(obs_basis, D);
        dn_ptr = &local_dn;
    }

    if (hess_elems > 0) std::fill_n(hess_out, hess_elems, 0.0);
    if (hess_elems == 0 || naux == 0 || mat_elems == 0 ||
        (dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, 1u, c_aux);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0, dn_ptr, nullptr, aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());
    ws_impl.d_aux_vec.upload(c_aux, naux, stream);
    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_hess.zero(hess_elems, stream);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 21u * max_ncart3;
    const std::size_t x_stride = 46u * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride, stream);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride, stream);

    gen_3c_deriv2_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
        d_tasks, static_cast<int>(tasks.size()),
        0, 0u,
        ws_impl.aux_cache_a.d_shells.data(),
        ws_impl.aux_cache_a.d_prim_pairs.data(),
        ocache.d_shells.data(),
        ocache.d_shell_pairs.data(),
        ocache.d_prim_pairs.data(),
        ws_impl.d_kernel_terms.data(), nterms,
        ev.prescaled_by(), *ws_impl.tables,
        nbf, natoms,
        ws_impl.d_aux_vec.data(),
        ws_impl.d_D.data(),
        ws_impl.d_block_vrr_scratch.data(), max_y_stride,
        ws_impl.d_block_cart_scratch.data(), c_stride,
        ws_impl.d_block_xform_scratch.data(), x_stride,
        ws_impl.d_hess.data());
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    ws_impl.d_hess.download(hess_out, hess_elems, stream);
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

static void run_general_3c_deriv1_to_from_aux_coord_range(
    bool mode_to_aux,
    const char* caller,
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* in_buf,
    double* out_buf,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(caller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(caller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);
    const std::size_t in_elems = mode_to_aux ? mat_elems : naux;
    const std::size_t plane_out = mode_to_aux ? naux : mat_elems;
    const std::size_t out_elems = checked_mul_size(sub_nc, plane_out, caller);

    if (in_elems > 0 && in_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (buffers_overlap(in_buf, in_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input and output overlap");
    }
    validate_host_finite(in_buf, in_elems, mode_to_aux ? "D" : "c_aux", caller);

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (mode_to_aux) {
        if (dn_ptr != nullptr) {
            validate_shell_block_norms(*dn_ptr, obs_basis, caller);
        } else if (nbf > 0) {
            local_dn = compute_shell_block_norms(obs_basis, in_buf);
            dn_ptr = &local_dn;
        }
    }

    if (out_elems > 0) std::fill_n(out_buf, out_elems, 0.0);
    if (out_elems == 0 || in_elems == 0 ||
        (mode_to_aux && dn_ptr != nullptr && !(dn_ptr->global_l1_max > 0.0))) {
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> aux_vec_l1;
    if (!mode_to_aux) {
        aux_vec_l1 = compute_aux_shell_vec_l1_max(aux_basis, 1u, in_buf);
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const auto tasks = build_3c_canonical_tasks(
        ev, aux_basis, obs_basis, 0, aux_basis.nshells(), /*relative_aux_idx=*/false,
        ocache, definite_sign, 0.0,
        mode_to_aux ? dn_ptr : nullptr,
        nullptr,
        mode_to_aux ? nullptr : aux_vec_l1.data());
    if (tasks.empty()) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());
    const double* d_in = scratch.upload(in_buf, in_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;
    const unsigned int blocks = choose_bounded_blocks(
        tasks.size(), ws_impl.multi_processor_count,
        max_y_stride + c_stride + x_stride);
    ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
    ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * c_stride, stream);
    ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * x_stride, stream);

    const std::size_t win_cap =
        std::max<std::size_t>(1u, kMaxGen3cChunkDoubles / std::max<std::size_t>(1u, plane_out));
    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + win_cap);
        const std::size_t win_elems = (c1 - c0) * plane_out;
        ws_impl.d_df_out.zero(win_elems, stream);

        gen_3c_deriv1_to_from_aux_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            mode_to_aux,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, naux, c0, c1, natoms,
            d_in,
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), c_stride,
            ws_impl.d_block_xform_scratch.data(), x_stride,
            ws_impl.d_df_out.data());
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        ws_impl.d_df_out.download(out_buf + (c0 - coord_begin) * plane_out, win_elems, stream);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_deriv1_to_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* v_aux_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    run_general_3c_deriv1_to_from_aux_coord_range(
        /*mode_to_aux=*/true,
        "libaoint::gpu::contract_3c_deriv1_to_aux",
        ev, coord_begin, coord_end, D, v_aux_deriv_out, ws, cutoff, dnorms);
}

void general_contract_3c_deriv1_from_aux_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* c_aux,
    double* J_3c_deriv_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_deriv1_to_from_aux_coord_range(
        /*mode_to_aux=*/false,
        "libaoint::gpu::contract_3c_deriv1_from_aux",
        ev, coord_begin, coord_end, c_aux, J_3c_deriv_out, ws, cutoff, nullptr);
}

void general_contract_3c_half_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_mo_or_d,
    std::size_t nmo,
    double* B_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_half_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_size(
        naux_sub, checked_mul_size(nbf, nmo, kCaller), kCaller);

    if (c_elems > 0 && C_mo_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems == 0) return;
    if (B_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_out buffer");
    }
    if (buffers_overlap(C_mo_or_d, c_elems, B_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo and B_out overlap");
    }
    if (!io_is_device) {
        validate_host_finite(C_mo_or_d, c_elems, "C_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(B_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(B_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    std::vector<double> c_shell_l1;
    if (!io_is_device) {
        c_shell_l1 = compute_shell_mo_col_l1_max(obs_basis, C_mo_or_d, nmo, 0u, nmo);
        double max_l1 = 0.0;
        for (const double v : c_shell_l1) max_l1 = std::max(max_l1, v);
        if (!(max_l1 > 0.0)) return;
    }

    ws_impl.aux_cache_a.prepare(
        aux_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, ev.precision(),
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    const double eff_cutoff =
        io_is_device ? 0.0 : ((cutoff >= 0.0) ? cutoff : ev.precision());
    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);

    if (io_is_device) {
        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, aux_sh_begin, aux_sh_end, /*relative_aux_idx=*/false,
            ocache, definite_sign, /*eff_cutoff=*/0.0, nullptr);
        if (tasks.empty()) return;
        GpuScratchScope scratch(ws_impl.scratch_arena, stream);
        const auto* d_tasks = scratch.upload(tasks.data(), tasks.size());

        const unsigned int blocks = choose_bounded_blocks(
            tasks.size(), ws_impl.multi_processor_count,
            max_y_stride + 2u * max_ncart3);
        ws_impl.d_block_vrr_scratch.ensure(static_cast<std::size_t>(blocks) * max_y_stride, stream);
        ws_impl.d_block_cart_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);
        ws_impl.d_block_xform_scratch.ensure(static_cast<std::size_t>(blocks) * max_ncart3, stream);

        const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(aux_sh_begin)];
        gen_3c_half_transform_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
            d_tasks, static_cast<int>(tasks.size()),
            aux_bf0,
            ws_impl.aux_cache_a.d_shells.data(),
            ws_impl.aux_cache_a.d_prim_pairs.data(),
            ocache.d_shells.data(),
            ocache.d_shell_pairs.data(),
            ocache.d_prim_pairs.data(),
            ws_impl.d_kernel_terms.data(), nterms,
            ev.prescaled_by(), *ws_impl.tables,
            nbf, nmo, C_mo_or_d,
            ws_impl.d_block_vrr_scratch.data(), max_y_stride,
            ws_impl.d_block_cart_scratch.data(), max_ncart3,
            ws_impl.d_block_xform_scratch.data(),
            B_out_or_d, 0u, nmo);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Host I/O path with bounded-VRAM auxiliary-shell chunking
    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_C_mo = scratch.upload(C_mo_or_d, c_elems);

    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    const std::size_t row_ld = nbf * nmo;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGen3cChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }
        const std::size_t chunk_elems = chunk_naux * row_ld;
        ws_impl.d_df_out.zero(chunk_elems, stream);

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, eff_cutoff,
            /*obs_dnorms=*/nullptr, c_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + 2u * max_ncart3);
            ws_impl.d_block_vrr_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_y_stride, stream);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_ncart3, stream);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_ncart3, stream);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            gen_3c_half_transform_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                d_tasks, static_cast<int>(tasks.size()),
                aux_bf0,
                ws_impl.aux_cache_a.d_shells.data(),
                ws_impl.aux_cache_a.d_prim_pairs.data(),
                ocache.d_shells.data(),
                ocache.d_shell_pairs.data(),
                ocache.d_prim_pairs.data(),
                ws_impl.d_kernel_terms.data(), nterms,
                ev.prescaled_by(), *ws_impl.tables,
                nbf, nmo, d_C_mo,
                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                ws_impl.d_block_cart_scratch.data(), max_ncart3,
                ws_impl.d_block_xform_scratch.data(),
                ws_impl.d_df_out.data(), 0u, nmo);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
            ws_impl.d_df_out.download(B_out_or_d + aux_cursor * row_ld, chunk_elems, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_mo_transform_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_or_d,
    std::size_t nmo_bra,
    const double* C_ket_or_d,
    std::size_t nmo_ket,
    double* B_mo_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_mo_transform";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(kCaller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, kCaller);
    const std::size_t out_elems = checked_mul_size(naux_sub, mo_pair, kCaller);

    if ((cb_elems > 0 && C_bra_or_d == nullptr) || (ck_elems > 0 && C_ket_or_d == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems == 0) return;
    if (B_mo_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_out buffer");
    }
    if (buffers_overlap(C_bra_or_d, cb_elems, B_mo_out_or_d, out_elems) ||
        buffers_overlap(C_ket_or_d, ck_elems, B_mo_out_or_d, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_out");
    }
    if (!io_is_device) {
        validate_host_finite(C_bra_or_d, cb_elems, "C_bra_mo", kCaller);
        validate_host_finite(C_ket_or_d, ck_elems, "C_ket_mo", kCaller);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (io_is_device) {
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(B_mo_out_or_d, 0, out_elems * sizeof(double), stream));
    } else {
        std::fill_n(B_mo_out_or_d, out_elems, 0.0);
    }

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0 || nbf == 0) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb_ptr = C_bra_or_d;
    const double* d_ck_ptr = C_ket_or_d;
    if (!io_is_device) {
        d_cb_ptr = scratch.upload(C_bra_or_d, cb_elems);
        d_ck_ptr = scratch.upload(C_ket_or_d, ck_elems);
    }

    const std::size_t half_row_ld = nbf * nmo_ket;
    std::size_t max_chunk_naux = 0;
    {
        int t0 = aux_sh_begin;
        while (t0 < aux_sh_end) {
            int t1 = t0;
            std::size_t cn = 0;
            while (t1 < aux_sh_end) {
                const std::size_t sz = aux_basis.shell_size(t1);
                if (t1 > t0 && (cn + sz) * std::max(half_row_ld, mo_pair) > kMaxGen3cChunkDoubles) {
                    break;
                }
                cn += sz;
                ++t1;
            }
            if (cn > max_chunk_naux) max_chunk_naux = cn;
            t0 = t1;
        }
    }
    double* d_B_half = scratch.alloc<double>(max_chunk_naux * half_row_ld);

    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * std::max(half_row_ld, mo_pair) > kMaxGen3cChunkDoubles) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        general_contract_3c_half_transform_aux_range_gpu(
            ev, p0, p1, d_ck_ptr, nmo_ket, d_B_half, /*io_is_device=*/true, ws, cutoff);

        const std::size_t chunk_mo_elems = chunk_naux * mo_pair;
        double* d_mo_dst = io_is_device
            ? (B_mo_out_or_d + aux_cursor * mo_pair)
            : (ws_impl.d_df_out.ensure(chunk_mo_elems, stream), ws_impl.d_df_out.data());

        // `B_mo[pl, p, q] = sum_mu C_bra[mu, p] * B_half[pl, mu, q]` (`C_bra^T * B_half[pl]`)
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/true, /*trans_b=*/false,
            /*M=*/nmo_bra, /*N=*/nmo_ket, /*K=*/nbf,
            /*alpha=*/1.0,
            d_cb_ptr, nmo_bra, /*stride_a=*/0u,
            d_B_half, nmo_ket, /*stride_b=*/half_row_ld,
            /*beta=*/0.0,
            d_mo_dst, nmo_ket, /*stride_c=*/mo_pair,
            /*batch_count=*/chunk_naux,
            stream);

        if (!io_is_device) {
            ws_impl.d_df_out.download(
                B_mo_out_or_d + aux_cursor * mo_pair, chunk_mo_elems, stream);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_ri_exchange_asymmetric_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_or_d,
    const double* C_left_or_d,
    std::size_t nmo,
    std::size_t nvecs,
    const double* C_right_batch_or_d,
    double* K_batch_out_or_d,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange_asymmetric";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t cl_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t cr_elems = checked_mul_size(nvecs, cl_elems, kCaller);
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t out_elems = checked_mul_size(nvecs, nbf2, kCaller);

    if (nvecs == 0) return;
    if (out_elems > 0 && K_batch_out_or_d == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_out buffer");
    }
    if (nbf > 0 && nmo > 0 && naux > 0) {
        if (metric_inv_or_d == nullptr || C_left_or_d == nullptr || C_right_batch_or_d == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
        }
    }
    if ((metric_inv_or_d != nullptr &&
         buffers_overlap(metric_inv_or_d, m_elems, K_batch_out_or_d, out_elems)) ||
        (C_left_or_d != nullptr &&
         buffers_overlap(C_left_or_d, cl_elems, K_batch_out_or_d, out_elems)) ||
        (C_right_batch_or_d != nullptr &&
         buffers_overlap(C_right_batch_or_d, cr_elems, K_batch_out_or_d, out_elems))) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_out");
    }
    if (!io_is_device) {
        if (metric_inv_or_d != nullptr) {
            validate_host_finite(metric_inv_or_d, m_elems, "metric_inv_aux", kCaller);
        }
        if (C_left_or_d != nullptr) {
            validate_host_finite(C_left_or_d, cl_elems, "C_left_mo", kCaller);
        }
        if (C_right_batch_or_d != nullptr) {
            validate_host_finite(C_right_batch_or_d, cr_elems, "C_right_mo", kCaller);
        }
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_out_or_d, 0, out_elems * sizeof(double), stream));
        } else {
            std::fill_n(K_batch_out_or_d, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || nmo == 0 || naux == 0) return;

    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_m_ptr = metric_inv_or_d;
    double* d_K_ptr = K_batch_out_or_d;
    if (!io_is_device) {
        d_m_ptr = scratch.upload(metric_inv_or_d, m_elems);
        d_K_ptr = scratch.zero<double>(out_elems);
    }

    // Window over MO columns `[m0, m1)` so `naux * nbf * sub_nmo <= 8M` doubles (64 MB)
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, (8u * 1024u * 1024u) / std::max<std::size_t>(1u, naux * nbf)));
    const int naux_sh = aux_basis.nshells();

    bool need_right_buf = false;
    for (std::size_t v = 0; v < nvecs; ++v) {
        if (C_right_batch_or_d + v * cl_elems != C_left_or_d) {
            need_right_buf = true;
            break;
        }
    }

    const std::size_t max_b_elems = naux * nbf * mo_step;
    double* d_C_sub = scratch.alloc<double>(nbf * mo_step);
    double* d_B_left = scratch.alloc<double>(max_b_elems);
    double* d_Bt_left = scratch.alloc<double>(max_b_elems);
    double* d_B_right = need_right_buf ? scratch.alloc<double>(max_b_elems) : nullptr;

    for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
        const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
        const std::size_t cols = nbf * sub_nmo;

        slice_matrix_cols_to_device_ptr(
            C_left_or_d, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
        general_contract_3c_half_transform_aux_range_gpu(
            ev, 0, naux_sh, d_C_sub, sub_nmo, d_B_left,
            /*io_is_device=*/true, ws, cutoff);

        // `B_tilde_left[Q, mu, m] = sum_P metric_inv[P, Q] * B_left[P, mu, m]` (`M^T * B_left`)
        launch_gpu_dgemm(
            /*trans_a=*/true, /*trans_b=*/false,
            /*M=*/naux, /*N=*/cols, /*K=*/naux,
            /*alpha=*/1.0,
            d_m_ptr, naux,
            d_B_left, cols,
            /*beta=*/0.0,
            d_Bt_left, cols,
            stream);

        for (std::size_t v = 0; v < nvecs; ++v) {
            const double* cr_src = C_right_batch_or_d + v * cl_elems;
            if (cr_src == C_left_or_d) {
                launch_gpu_rik_outer_accum(
                    1u, naux, nbf,
                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                    1.0, /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left, d_B_left,
                    d_K_ptr + v * nbf2, stream);
            } else {
                slice_matrix_cols_to_device_ptr(
                    cr_src, io_is_device, nbf, nmo, m0, sub_nmo, d_C_sub, stream);
                general_contract_3c_half_transform_aux_range_gpu(
                    ev, 0, naux_sh, d_C_sub, sub_nmo, d_B_right,
                    /*io_is_device=*/true, ws, cutoff);

                launch_gpu_rik_outer_accum(
                    1u, naux, nbf,
                    sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                    1.0, /*broadcast_a=*/true, /*broadcast_b=*/true,
                    d_Bt_left, d_B_right,
                    d_K_ptr + v * nbf2, stream);
            }
        }
    }

    if (!io_is_device) {
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            K_batch_out_or_d, d_K_ptr, out_elems * sizeof(double),
            cudaMemcpyDeviceToHost, stream));
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

void general_contract_3c_ri_exchange_batch_gpu(
    const Evaluator& ev,
    const double* metric_inv_aux,
    std::size_t nsets,
    const double* const* C_mo_sets,
    const std::size_t* nmo_per_set,
    double* K_batch_out,
    bool io_is_device,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange";
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 0");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);

    if (nsets == 0) return;
    if (C_mo_sets == nullptr || nmo_per_set == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO set array");
    }

    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t out_elems = checked_mul_size(nsets, nbf2, kCaller);

    if (out_elems > 0 && K_batch_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_out buffer");
    }
    std::size_t total_nmo = 0;
    for (std::size_t s = 0; s < nsets; ++s) {
        const std::size_t c_elems = checked_mul_size(nbf, nmo_per_set[s], kCaller);
        if (c_elems > 0 && C_mo_sets[s] == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null C_mo set pointer");
        }
        if (C_mo_sets[s] != nullptr &&
            buffers_overlap(C_mo_sets[s], c_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps K_out");
        }
        if (!io_is_device && c_elems > 0) {
            validate_host_finite(C_mo_sets[s], c_elems, "C_mo", kCaller);
        }
        total_nmo += nmo_per_set[s];
    }
    if (total_nmo > 0 && nbf > 0 && naux > 0) {
        if (metric_inv_aux == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null metric_inv_aux buffer");
        }
        if (buffers_overlap(metric_inv_aux, m_elems, K_batch_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": metric_inv_aux overlaps K_out");
        }
        if (!io_is_device) {
            validate_host_finite(metric_inv_aux, m_elems, "metric_inv_aux", kCaller);
        }
    }

    auto& ws_impl = GpuInternalAccess::impl(ws);
    ScopedCudaDevice dev_guard(ws_impl.device_id);
    if (out_elems > 0) {
        if (io_is_device) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(K_batch_out, 0, out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(K_batch_out, out_elems, 0.0);
        }
    }
    if (out_elems == 0 || total_nmo == 0 || naux == 0) return;

    for (std::size_t s = 0; s < nsets; ++s) {
        if (nmo_per_set[s] == 0) continue;
        general_contract_3c_ri_exchange_asymmetric_batch_gpu(
            ev, metric_inv_aux,
            C_mo_sets[s], nmo_per_set[s], 1u, C_mo_sets[s],
            K_batch_out + s * nbf2, io_is_device, ws, cutoff);
    }
}

static void run_general_3c_mo_deriv_aux_range(
    int deriv_order,
    const char* caller,
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* out_buf,
    Workspace& ws,
    double cutoff)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, caller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != deriv_order) {
        throw std::logic_error(
            std::string(caller) + ": requires deriv_order == " + std::to_string(deriv_order));
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(caller) + ": cutoff must be finite");
    }
    if (aux_sh_begin < 0 || aux_sh_end < aux_sh_begin || aux_sh_end > aux_basis.nshells()) {
        throw std::out_of_range(std::string(caller) + ": aux_sh range out of bounds");
    }
    check_3c_am_limits(aux_basis, obs_basis, deriv_order);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    const std::size_t out_elems =
        (deriv_order == 1) ? ncoords : checked_mul_size(ncoords, ncoords, caller);
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux_sub = aux_basis.shell_range_nbf(aux_sh_begin, aux_sh_end);
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, caller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, caller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, caller);
    const std::size_t g_elems = checked_mul_size(naux_sub, mo_pair, caller);

    if (out_elems > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if ((cb_elems > 0 && C_bra_mo == nullptr) ||
        (ck_elems > 0 && C_ket_mo == nullptr) ||
        (g_elems > 0 && Gamma_mo == nullptr)) {
        throw std::invalid_argument(std::string(caller) + ": null input buffer");
    }
    if (buffers_overlap(C_bra_mo, cb_elems, out_buf, out_elems) ||
        buffers_overlap(C_ket_mo, ck_elems, out_buf, out_elems) ||
        buffers_overlap(Gamma_mo, g_elems, out_buf, out_elems)) {
        throw std::invalid_argument(std::string(caller) + ": input overlaps output");
    }
    validate_host_finite(C_bra_mo, cb_elems, "C_bra_mo", caller);
    validate_host_finite(C_ket_mo, ck_elems, "C_ket_mo", caller);
    validate_host_finite(Gamma_mo, g_elems, "Gamma_mo", caller);

    if (out_elems > 0) std::fill_n(out_buf, out_elems, 0.0);
    if (out_elems == 0 || g_elems == 0 || nbf == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, caller);
    if (ev.is_zero_operator() || nterms == 0) return;

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb = scratch.upload(C_bra_mo, cb_elems);
    const double* d_ck = scratch.upload(C_ket_mo, ck_elems);

    double* d_acc = nullptr;
    if (deriv_order == 1) {
        ws_impl.d_grad.zero(out_elems, stream);
        d_acc = ws_impl.d_grad.data();
    } else {
        ws_impl.d_hess.zero(out_elems, stream);
        d_acc = ws_impl.d_hess.data();
    }

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = ((deriv_order == 1) ? 6u : 21u) * max_ncart3;
    const std::size_t x_stride = ((deriv_order == 1) ? 10u : 46u) * max_ncart3;

    const std::size_t nbf2 = nbf * nbf;
    int p0 = aux_sh_begin;
    std::size_t aux_cursor = 0;
    while (p0 < aux_sh_end) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < aux_sh_end) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 &&
                (chunk_naux + sz) * std::max({mo_pair, nbf * nmo_ket, nbf2}) >
                    (8u * 1024u * 1024u)) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        const double* d_G_chunk =
            chunk_scope.upload(Gamma_mo + aux_cursor * mo_pair, chunk_naux * mo_pair);
        double* d_T_chunk = chunk_scope.alloc<double>(chunk_naux * nbf * nmo_ket);
        double* d_Deff = chunk_scope.alloc<double>(chunk_naux * nbf2);

        // Stage 1: `T[P, mu, q] = sum_p C_bra[mu, p] * Gamma[P, p, q]`
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/false, /*trans_b=*/false,
            /*M=*/nbf, /*N=*/nmo_ket, /*K=*/nmo_bra,
            /*alpha=*/1.0,
            d_cb, nmo_bra, /*stride_a=*/0u,
            d_G_chunk, nmo_ket, /*stride_b=*/mo_pair,
            /*beta=*/0.0,
            d_T_chunk, nmo_ket, /*stride_c=*/nbf * nmo_ket,
            /*batch_count=*/chunk_naux,
            stream);

        // Stage 2: `D_eff[P, mu, nu] = sum_q T[P, mu, q] * C_ket[nu, q]` (`T[P] * C_ket^T`)
        launch_gpu_dgemm_strided_batched(
            /*trans_a=*/false, /*trans_b=*/true,
            /*M=*/nbf, /*N=*/nbf, /*K=*/nmo_ket,
            /*alpha=*/1.0,
            d_T_chunk, nmo_ket, /*stride_a=*/nbf * nmo_ket,
            d_ck, nmo_ket, /*stride_b=*/0u,
            /*beta=*/0.0,
            d_Deff, nbf, /*stride_c=*/nbf2,
            /*batch_count=*/chunk_naux,
            stream);

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr);
        if (!tasks.empty()) {
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_y_stride, stream);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * c_stride, stream);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * x_stride, stream);

            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            if (deriv_order == 1) {
                gen_3c_deriv1_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    0, aux_bf0,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, natoms,
                    nullptr, d_Deff,
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_acc);
            } else {
                gen_3c_deriv2_contract_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    0, aux_bf0,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, natoms,
                    nullptr, d_Deff,
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_acc);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }

    if (deriv_order == 1) {
        ws_impl.d_grad.download(out_buf, out_elems, stream);
    } else {
        ws_impl.d_hess.download(out_buf, out_elems, stream);
    }
    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void general_contract_3c_mo_deriv1_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* grad_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_mo_deriv_aux_range(
        1, "libaoint::gpu::contract_3c_mo_deriv1",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo,
        grad_out, ws, cutoff);
}

void general_contract_3c_mo_deriv2_aux_range_gpu(
    const Evaluator& ev,
    int aux_sh_begin,
    int aux_sh_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    const double* Gamma_mo,
    double* hess_out,
    Workspace& ws,
    double cutoff)
{
    run_general_3c_mo_deriv_aux_range(
        2, "libaoint::gpu::contract_3c_mo_deriv2",
        ev, aux_sh_begin, aux_sh_end,
        C_bra_mo, nmo_bra, C_ket_mo, nmo_ket, Gamma_mo,
        hess_out, ws, cutoff);
}

void general_contract_3c_half_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_mo,
    std::size_t nmo,
    double* B_half_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_half_transform_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t row_ld = c_elems;
    const std::size_t coord_plane = checked_mul_size(naux, row_ld, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, coord_plane, kCaller);

    if (c_elems > 0 && C_mo == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null C_mo buffer");
    }
    if (out_elems > 0 && B_half_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_half_deriv_out buffer");
    }
    if (buffers_overlap(C_mo, c_elems, B_half_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": C_mo overlaps B_half_deriv_out");
    }
    validate_host_finite(C_mo, c_elems, "C_mo", kCaller);

    if (out_elems > 0) std::fill_n(B_half_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || c_elems == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto c_shell_l1 = compute_shell_mo_col_l1_max(obs_basis, C_mo, nmo, 0u, nmo);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_C_mo = scratch.upload(C_mo, c_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;

    const int naux_sh = aux_basis.nshells();
    int p0 = 0;
    std::size_t aux_cursor = 0;
    while (p0 < naux_sh) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < naux_sh) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 && (chunk_naux + sz) * row_ld > kMaxGen3cChunkDoubles) break;
            chunk_naux += sz;
            ++p1;
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr, c_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_y_stride, stream);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * c_stride, stream);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * x_stride, stream);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, kMaxGen3cChunkDoubles / std::max<std::size_t>(1u, chunk_naux * row_ld));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t win_plane = chunk_naux * row_ld;
                ws_impl.d_df_out.zero(win_nc * win_plane, stream);

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo, c0, c1, natoms,
                    d_C_mo,
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_half_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_plane + aux_cursor * row_ld,
                        ws_impl.d_df_out.data() + rc * win_plane,
                        win_plane * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_mo_transform_deriv1_coord_range_gpu(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* C_bra_mo,
    std::size_t nmo_bra,
    const double* C_ket_mo,
    std::size_t nmo_ket,
    double* B_mo_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_mo_transform_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);
    bool p_on_bra = true;
    const BasisContext* aux_ptr = nullptr;
    const BasisContext* obs_ptr = nullptr;
    decompose_3c_bases(ev, kCaller, p_on_bra, aux_ptr, obs_ptr);
    (void)p_on_bra;
    const BasisContext& aux_basis = *aux_ptr;
    const BasisContext& obs_basis = *obs_ptr;

    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 1);

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t cb_elems = checked_mul_size(nbf, nmo_bra, kCaller);
    const std::size_t ck_elems = checked_mul_size(nbf, nmo_ket, kCaller);
    const std::size_t mo_pair = checked_mul_size(nmo_bra, nmo_ket, kCaller);
    const std::size_t coord_mo_plane = checked_mul_size(naux, mo_pair, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, coord_mo_plane, kCaller);

    if ((cb_elems > 0 && C_bra_mo == nullptr) || (ck_elems > 0 && C_ket_mo == nullptr)) {
        throw std::invalid_argument(std::string(kCaller) + ": null MO coefficient buffer");
    }
    if (out_elems > 0 && B_mo_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null B_mo_deriv_out buffer");
    }
    if (buffers_overlap(C_bra_mo, cb_elems, B_mo_deriv_out, out_elems) ||
        buffers_overlap(C_ket_mo, ck_elems, B_mo_deriv_out, out_elems)) {
        throw std::invalid_argument(std::string(kCaller) + ": input overlaps B_mo_deriv_out");
    }
    validate_host_finite(C_bra_mo, cb_elems, "C_bra_mo", kCaller);
    validate_host_finite(C_ket_mo, ck_elems, "C_ket_mo", kCaller);

    if (out_elems > 0) std::fill_n(B_mo_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || nbf == 0) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    bool definite_sign = false;
    const int nterms = upload_evaluator_kernel_terms(ev, ws_impl, definite_sign, kCaller);
    if (ev.is_zero_operator() || nterms == 0) return;

    const auto ck_shell_l1 =
        compute_shell_mo_col_l1_max(obs_basis, C_ket_mo, nmo_ket, 0u, nmo_ket);

    ws_impl.aux_cache_a.prepare(
        aux_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(), stream);
    auto& ocache = ws_impl.basis_cache;
    ocache.prepare(
        obs_basis, 0.0,
        ev.cartesian_shell_normalization(), ev.solid_harmonics_ordering(),
        nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev);

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_cb = scratch.upload(C_bra_mo, cb_elems);
    const double* d_ck = scratch.upload(C_ket_mo, ck_elems);

    const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
    const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
    const std::size_t max_ncart3 =
        static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
    const std::size_t max_y_stride =
        static_cast<std::size_t>(gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
        static_cast<std::size_t>(max_nc_o * max_nc_o);
    const std::size_t c_stride = 6u * max_ncart3;
    const std::size_t x_stride = 10u * max_ncart3;

    const std::size_t half_ld = nbf * nmo_ket;
    const int naux_sh = aux_basis.nshells();
    int p0 = 0;
    std::size_t aux_cursor = 0;
    while (p0 < naux_sh) {
        int p1 = p0;
        std::size_t chunk_naux = 0;
        while (p1 < naux_sh) {
            const std::size_t sz = aux_basis.shell_size(p1);
            if (p1 > p0 &&
                (chunk_naux + sz) * std::max(half_ld, mo_pair) > (8u * 1024u * 1024u)) {
                break;
            }
            chunk_naux += sz;
            ++p1;
        }

        const auto tasks = build_3c_canonical_tasks(
            ev, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
            ocache, definite_sign, 0.0, nullptr, ck_shell_l1.data());
        if (!tasks.empty()) {
            GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
            const auto* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int blocks = choose_bounded_blocks(
                tasks.size(), ws_impl.multi_processor_count,
                max_y_stride + c_stride + x_stride);
            ws_impl.d_block_vrr_scratch.ensure(
                static_cast<std::size_t>(blocks) * max_y_stride, stream);
            ws_impl.d_block_cart_scratch.ensure(
                static_cast<std::size_t>(blocks) * c_stride, stream);
            ws_impl.d_block_xform_scratch.ensure(
                static_cast<std::size_t>(blocks) * x_stride, stream);

            const std::size_t step_nc = std::max<std::size_t>(
                1u, (8u * 1024u * 1024u) /
                        std::max<std::size_t>(1u, chunk_naux * std::max(half_ld, mo_pair)));
            const std::size_t aux_bf0 = aux_basis.shell2bf()[static_cast<std::size_t>(p0)];
            double* d_B_half = chunk_scope.alloc<double>(
                std::min(sub_nc, step_nc) * chunk_naux * half_ld);

            for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += step_nc) {
                const std::size_t c1 = std::min(coord_end, c0 + step_nc);
                const std::size_t win_nc = c1 - c0;
                const std::size_t nplanes = win_nc * chunk_naux;
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_B_half, 0, nplanes * half_ld * sizeof(double), stream));

                gen_3c_half_transform_deriv1_kernel<<<blocks, kGen3cBlockThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(tasks.size()),
                    aux_bf0, chunk_naux,
                    ws_impl.aux_cache_a.d_shells.data(),
                    ws_impl.aux_cache_a.d_prim_pairs.data(),
                    ocache.d_shells.data(),
                    ocache.d_shell_pairs.data(),
                    ocache.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms,
                    ev.prescaled_by(), *ws_impl.tables,
                    nbf, nmo_ket, c0, c1, natoms,
                    d_ck,
                    ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                    ws_impl.d_block_cart_scratch.data(), c_stride,
                    ws_impl.d_block_xform_scratch.data(), x_stride,
                    d_B_half);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const std::size_t mo_tot = nplanes * mo_pair;
                ws_impl.d_df_out.ensure(mo_tot, stream);
                launch_gpu_dgemm_strided_batched(
                    /*trans_a=*/true, /*trans_b=*/false,
                    /*M=*/nmo_bra, /*N=*/nmo_ket, /*K=*/nbf,
                    /*alpha=*/1.0,
                    d_cb, nmo_bra, /*stride_a=*/0u,
                    d_B_half, nmo_ket, /*stride_b=*/half_ld,
                    /*beta=*/0.0,
                    ws_impl.d_df_out.data(), nmo_ket, /*stride_c=*/mo_pair,
                    /*batch_count=*/nplanes,
                    stream);

                const std::size_t win_mo_plane = chunk_naux * mo_pair;
                for (std::size_t rc = 0; rc < win_nc; ++rc) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        B_mo_deriv_out +
                            ((c0 - coord_begin) + rc) * coord_mo_plane + aux_cursor * mo_pair,
                        ws_impl.d_df_out.data() + rc * win_mo_plane,
                        win_mo_plane * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
                LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        }
        aux_cursor += chunk_naux;
        p0 = p1;
    }
}

void general_contract_3c_ri_exchange_deriv1_coord_range_gpu(
    const Evaluator& ev_3c_d0,
    const Evaluator& ev_3c_d1,
    const Evaluator* ev_2c_d1,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* metric_inv_aux,
    const double* C_mo,
    std::size_t nmo,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff)
{
    const char* const kCaller = "libaoint::gpu::contract_3c_ri_exchange_deriv1";
    auto& ws_impl = GpuInternalAccess::impl(ws);

    bool p_on_bra_0 = true;
    const BasisContext* aux0_ptr = nullptr;
    const BasisContext* obs0_ptr = nullptr;
    decompose_3c_bases(ev_3c_d0, kCaller, p_on_bra_0, aux0_ptr, obs0_ptr);
    (void)p_on_bra_0;

    bool p_on_bra_1 = true;
    const BasisContext* aux1_ptr = nullptr;
    const BasisContext* obs1_ptr = nullptr;
    decompose_3c_bases(ev_3c_d1, kCaller, p_on_bra_1, aux1_ptr, obs1_ptr);
    (void)p_on_bra_1;

    const BasisContext& aux_basis = *aux0_ptr;
    const BasisContext& obs_basis = *obs0_ptr;

    if (ev_3c_d0.deriv_order() != 0) {
        throw std::logic_error(std::string(kCaller) + ": ev_3c_d0 must have deriv_order == 0");
    }
    if (ev_3c_d1.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": ev_3c_d1 must have deriv_order == 1");
    }
    if (!aux_basis.same_shells(*aux1_ptr) ||
        aux_basis.shell2atom() != aux1_ptr->shell2atom() ||
        !obs_basis.same_shells(*obs1_ptr) ||
        obs_basis.shell2atom() != obs1_ptr->shell2atom()) {
        throw std::invalid_argument(
            std::string(kCaller) + ": ev_3c_d0 and ev_3c_d1 bases must match");
    }
    if (ev_2c_d1 != nullptr) {
        if (ev_2c_d1->braket() != BraKet::xs_xs) {
            throw std::logic_error(std::string(kCaller) + ": ev_2c_d1 must have BraKet::xs_xs");
        }
        if (ev_2c_d1->deriv_order() != 1) {
            throw std::logic_error(std::string(kCaller) + ": ev_2c_d1 must have deriv_order == 1");
        }
        if (!aux_basis.same_shells(ev_2c_d1->bra_basis()) ||
            !aux_basis.same_shells(ev_2c_d1->ket_basis()) ||
            aux_basis.shell2atom() != ev_2c_d1->bra_basis().shell2atom() ||
            aux_basis.shell2atom() != ev_2c_d1->ket_basis().shell2atom()) {
            throw std::invalid_argument(
                std::string(kCaller) + ": ev_2c_d1 basis must match auxiliary basis");
        }
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }
    check_3c_am_limits(aux_basis, obs_basis, 0);
    check_3c_am_limits(aux_basis, obs_basis, 1);
    if (ev_2c_d1 != nullptr && aux_basis.max_l() > max_am_fitting(1)) {
        throw lmax_exceeded(
            "2eri1",
            static_cast<std::size_t>(max_am_fitting(1) + 1),
            static_cast<std::size_t>(aux_basis.max_l()));
    }

    const int natoms = std::max(0, std::max(obs_basis.natoms(), aux_basis.natoms()));
    const std::size_t ncoords = 3u * static_cast<std::size_t>(natoms);
    if (coord_begin > coord_end || coord_end > ncoords) {
        throw std::out_of_range(std::string(kCaller) + ": coordinate range out of bounds");
    }

    const std::size_t sub_nc = coord_end - coord_begin;
    const std::size_t nbf = obs_basis.nbf();
    const std::size_t naux = aux_basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, kCaller);
    const std::size_t m_elems = checked_mul_size(naux, naux, kCaller);
    const std::size_t c_elems = checked_mul_size(nbf, nmo, kCaller);
    const std::size_t out_elems = checked_mul_size(sub_nc, nbf2, kCaller);

    if (out_elems > 0 && K_deriv_out == nullptr) {
        throw std::invalid_argument(std::string(kCaller) + ": null K_deriv_out buffer");
    }
    if (nbf > 0 && nmo > 0 && naux > 0) {
        if (metric_inv_aux == nullptr || C_mo == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null input buffer");
        }
        if (buffers_overlap(metric_inv_aux, m_elems, K_deriv_out, out_elems) ||
            buffers_overlap(C_mo, c_elems, K_deriv_out, out_elems)) {
            throw std::invalid_argument(std::string(kCaller) + ": input overlaps K_deriv_out");
        }
        validate_host_finite(metric_inv_aux, m_elems, "metric_inv_aux", kCaller);
        validate_host_finite(C_mo, c_elems, "C_mo", kCaller);
    }

    if (out_elems > 0) std::fill_n(K_deriv_out, out_elems, 0.0);
    if (out_elems == 0 || nmo == 0 || naux == 0 || ev_3c_d0.is_zero_operator()) return;

    const bool need_3c_1 = !ev_3c_d1.is_zero_operator();
    const bool need_2c_1 = (ev_2c_d1 != nullptr && !ev_2c_d1->is_zero_operator());
    if (!need_3c_1 && !need_2c_1) return;

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    // Validate all involved evaluators have valid kernel terms up front
    {
        bool ds = false;
        (void)upload_evaluator_kernel_terms(ev_3c_d0, ws_impl, ds, kCaller);
        (void)upload_evaluator_kernel_terms(ev_3c_d1, ws_impl, ds, kCaller);
        if (ev_2c_d1 != nullptr) {
            (void)upload_evaluator_kernel_terms(*ev_2c_d1, ws_impl, ds, kCaller);
        }
    }

    const bool sym_metric = is_exact_symmetric_host_matrix(metric_inv_aux, naux);
    const std::size_t mo_step = std::max<std::size_t>(
        1u, std::min(nmo, (4u * 1024u * 1024u) / std::max<std::size_t>(1u, naux * nbf)));
    const std::size_t coord_win_cap = std::max<std::size_t>(
        1u, std::min(sub_nc, (16u * 1024u * 1024u) / std::max<std::size_t>(1u, nbf2)));
    const int naux_sh = aux_basis.nshells();

    std::vector<Gen2cPairTask> tasks_2c;
    if (need_2c_1) {
        for (int p = 0; p < naux_sh; ++p) {
            for (int q = 0; q < p; ++q) {
                if (aux_basis.shell_atom(p) == aux_basis.shell_atom(q)) continue;
                tasks_2c.push_back({p, q});
            }
        }
    }

    GpuScratchScope scratch(ws_impl.scratch_arena, stream);
    const double* d_metric = scratch.upload(metric_inv_aux, m_elems);
    const Gen2cPairTask* d_tasks_2c =
        tasks_2c.empty() ? nullptr : scratch.upload(tasks_2c.data(), tasks_2c.size());

    const std::size_t max_b_elems = naux * nbf * mo_step;
    double* d_C_sub = scratch.alloc<double>(nbf * mo_step);
    double* d_B0 = scratch.alloc<double>(max_b_elems);
    double* d_Bt_R = scratch.alloc<double>(max_b_elems);
    double* d_Bt_L = sym_metric ? nullptr : scratch.alloc<double>(max_b_elems);
    double* d_U_R = (!tasks_2c.empty()) ? scratch.alloc<double>(3u * max_b_elems) : nullptr;
    double* d_U_L =
        (!tasks_2c.empty() && !sym_metric) ? scratch.alloc<double>(3u * max_b_elems) : nullptr;
    double* d_K_win = scratch.alloc<double>(coord_win_cap * nbf2);

    for (std::size_t c0 = coord_begin; c0 < coord_end; c0 += coord_win_cap) {
        const std::size_t c1 = std::min(coord_end, c0 + coord_win_cap);
        const std::size_t win_nc = c1 - c0;
        const std::size_t win_k_elems = win_nc * nbf2;
        LIBAOINT_CUDA_CHECK(
            cudaMemsetAsync(d_K_win, 0, win_k_elems * sizeof(double), stream));

        for (std::size_t m0 = 0; m0 < nmo; m0 += mo_step) {
            const std::size_t sub_nmo = std::min(mo_step, nmo - m0);
            const std::size_t cols = nbf * sub_nmo;
            const std::size_t b_elems = naux * cols;

            const auto c_shell_l1 =
                compute_shell_mo_col_l1_max(obs_basis, C_mo, nmo, m0, m0 + sub_nmo);

            slice_matrix_cols_to_device_ptr(
                C_mo, /*src_is_device=*/false, nbf, nmo, m0, sub_nmo, d_C_sub, stream);

            general_contract_3c_half_transform_aux_range_gpu(
                ev_3c_d0, 0, naux_sh, d_C_sub, sub_nmo, d_B0,
                /*io_is_device=*/true, ws, cutoff);

            // `B_tilde_R = M * B0`, `B_tilde_L = M^T * B0`
            launch_gpu_dgemm(
                /*trans_a=*/false, /*trans_b=*/false,
                /*M=*/naux, /*N=*/cols, /*K=*/naux,
                /*alpha=*/1.0,
                d_metric, naux,
                d_B0, cols,
                /*beta=*/0.0,
                d_Bt_R, cols,
                stream);

            double* d_btl_ptr = d_Bt_R;
            if (!sym_metric) {
                launch_gpu_dgemm(
                    /*trans_a=*/true, /*trans_b=*/false,
                    /*M=*/naux, /*N=*/cols, /*K=*/naux,
                    /*alpha=*/1.0,
                    d_metric, naux,
                    d_B0, cols,
                    /*beta=*/0.0,
                    d_Bt_L, cols,
                    stream);
                d_btl_ptr = d_Bt_L;
            }

            // Term 1: 3c `d1` half-transform slices `[p0, p1)` x `[sc0, sc1)`
            if (need_3c_1) {
                bool def1 = false;
                const int nterms1 = upload_evaluator_kernel_terms(ev_3c_d1, ws_impl, def1, kCaller);
                ws_impl.aux_cache_a.prepare(
                    aux_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(), stream);
                auto& ocache = ws_impl.basis_cache;
                ocache.prepare(
                    obs_basis, 0.0,
                    ev_3c_d1.cartesian_shell_normalization(),
                    ev_3c_d1.solid_harmonics_ordering(),
                    nullptr, false, 0.0, 0.0, 0.0, stream, 0, &ev_3c_d1);

                const int max_nc_p = gpu_ncart(std::max(0, ws_impl.aux_cache_a.max_l));
                const int max_nc_o = gpu_ncart(std::max(0, ocache.max_l));
                const std::size_t max_ncart3 =
                    static_cast<std::size_t>(max_nc_p) * max_nc_o * max_nc_o;
                const std::size_t max_y_stride =
                    static_cast<std::size_t>(
                        gpu_num_hermite(std::max(0, ws_impl.aux_cache_a.max_l))) *
                    static_cast<std::size_t>(max_nc_o * max_nc_o);
                const std::size_t c_stride = 6u * max_ncart3;
                const std::size_t x_stride = 10u * max_ncart3;

                int p0 = 0;
                std::size_t aux_off = 0;
                while (p0 < naux_sh) {
                    int p1 = p0;
                    std::size_t sub_naux = 0;
                    while (p1 < naux_sh) {
                        const std::size_t sz = aux_basis.shell_size(p1);
                        if (p1 > p0 && (sub_naux + sz) * cols > (8u * 1024u * 1024u)) break;
                        sub_naux += sz;
                        ++p1;
                    }

                    const auto tasks1 = build_3c_canonical_tasks(
                        ev_3c_d1, aux_basis, obs_basis, p0, p1, /*relative_aux_idx=*/false,
                        ocache, def1, 0.0, nullptr, c_shell_l1.data());
                    if (!tasks1.empty()) {
                        GpuScratchScope t1_scope(ws_impl.scratch_arena, stream);
                        const auto* d_tasks1 = t1_scope.upload(tasks1.data(), tasks1.size());
                        const unsigned int blocks = choose_bounded_blocks(
                            tasks1.size(), ws_impl.multi_processor_count,
                            max_y_stride + c_stride + x_stride);
                        ws_impl.d_block_vrr_scratch.ensure(
                            static_cast<std::size_t>(blocks) * max_y_stride, stream);
                        ws_impl.d_block_cart_scratch.ensure(
                            static_cast<std::size_t>(blocks) * c_stride, stream);
                        ws_impl.d_block_xform_scratch.ensure(
                            static_cast<std::size_t>(blocks) * x_stride, stream);

                        const std::size_t step_nc = std::max<std::size_t>(
                            1u,
                            std::min(win_nc,
                                     (8u * 1024u * 1024u) /
                                         std::max<std::size_t>(1u, sub_naux * cols)));
                        const std::size_t aux_bf0 =
                            aux_basis.shell2bf()[static_cast<std::size_t>(p0)];

                        for (std::size_t sc0 = c0; sc0 < c1; sc0 += step_nc) {
                            const std::size_t sc1 = std::min(c1, sc0 + step_nc);
                            const std::size_t nc_w = sc1 - sc0;
                            ws_impl.d_df_out.zero(nc_w * sub_naux * cols, stream);

                            gen_3c_half_transform_deriv1_kernel<<<
                                blocks, kGen3cBlockThreads, 0, stream>>>(
                                d_tasks1,
                                static_cast<int>(tasks1.size()),
                                aux_bf0, sub_naux,
                                ws_impl.aux_cache_a.d_shells.data(),
                                ws_impl.aux_cache_a.d_prim_pairs.data(),
                                ocache.d_shells.data(),
                                ocache.d_shell_pairs.data(),
                                ocache.d_prim_pairs.data(),
                                ws_impl.d_kernel_terms.data(), nterms1,
                                ev_3c_d1.prescaled_by(), *ws_impl.tables,
                                nbf, sub_nmo, sc0, sc1, natoms,
                                d_C_sub,
                                ws_impl.d_block_vrr_scratch.data(), max_y_stride,
                                ws_impl.d_block_cart_scratch.data(), c_stride,
                                ws_impl.d_block_xform_scratch.data(), x_stride,
                                ws_impl.d_df_out.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());

                            double* d_K_sub = d_K_win + (sc0 - c0) * nbf2;
                            launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                1.0, /*broadcast_a=*/false, /*broadcast_b=*/true,
                                ws_impl.d_df_out.data(),
                                d_Bt_R + aux_off * cols,
                                d_K_sub, stream);
                            launch_gpu_rik_outer_accum(
                                nc_w, sub_naux, nbf,
                                sub_nmo, 0u, sub_nmo, 0u, sub_nmo,
                                1.0, /*broadcast_a=*/true, /*broadcast_b=*/false,
                                d_btl_ptr + aux_off * cols,
                                ws_impl.d_df_out.data(),
                                d_K_sub, stream);
                        }
                    }
                    aux_off += sub_naux;
                    p0 = p1;
                }
            }

            // Term 2: `O(N^4)` atom-partitioned 2c metric derivative
            if (need_2c_1 && !tasks_2c.empty()) {
                bool def2 = false;
                const int nterms2 =
                    upload_evaluator_kernel_terms(*ev_2c_d1, ws_impl, def2, kCaller);
                ws_impl.aux_cache_b.prepare(
                    aux_basis, 0.0,
                    ev_2c_d1->cartesian_shell_normalization(),
                    ev_2c_d1->solid_harmonics_ordering(), stream);

                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(d_U_R, 0, 3u * b_elems * sizeof(double), stream));
                if (!sym_metric) {
                    LIBAOINT_CUDA_CHECK(
                        cudaMemsetAsync(d_U_L, 0, 3u * b_elems * sizeof(double), stream));
                }

                const unsigned int blocks = choose_bounded_blocks(
                    tasks_2c.size(), ws_impl.multi_processor_count, 3360u + 3u * 784u);
                ws_impl.d_block_vrr_scratch.ensure(
                    static_cast<std::size_t>(blocks) * 3360u, stream);
                ws_impl.d_block_cart_scratch.ensure(
                    static_cast<std::size_t>(blocks) * 3u * 784u, stream);

                gen_rik_2c_deriv1_build_u_kernel<<<blocks, 64u, 0, stream>>>(
                    d_tasks_2c, static_cast<int>(tasks_2c.size()),
                    ws_impl.aux_cache_b.d_shells.data(),
                    ws_impl.aux_cache_b.d_prim_pairs.data(),
                    ws_impl.d_kernel_terms.data(), nterms2,
                    ev_2c_d1->prescaled_by(), *ws_impl.tables,
                    naux, cols,
                    d_btl_ptr, d_Bt_R,
                    ws_impl.d_block_vrr_scratch.data(),
                    ws_impl.d_block_cart_scratch.data(),
                    sym_metric ? nullptr : d_U_L,
                    d_U_R);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());

                const unsigned int k_blks =
                    static_cast<unsigned int>((win_k_elems + 255u) / 256u);
                gen_rik_2c_deriv1_accum_k_kernel<<<k_blks, 256u, 0, stream>>>(
                    naux_sh, ws_impl.aux_cache_b.d_shells.data(),
                    naux, nbf, sub_nmo, c0, c1, natoms,
                    d_btl_ptr, d_Bt_R,
                    sym_metric ? d_U_R : d_U_L,
                    d_U_R,
                    d_K_win);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            K_deriv_out + (c0 - coord_begin) * nbf2,
            d_K_win,
            win_k_elems * sizeof(double),
            cudaMemcpyDeviceToHost,
            stream));
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace libaoint::gpu::detail
