// SPDX-License-Identifier: Apache-2.0
//
// Host/device Cauchy-Schwarz diagonal self-bound building blocks (`d0` 4-centre
// orbital shell-pair bounds `upper_sqrt(max |(i j | i j)|)` for `l <= 6` and
// 2-centre auxiliary fitting shell bounds `upper_sqrt(max |(P | P)|)` for
// `l_aux <= 7`) shared between CUDA `__global__` kernels (`src/gpu/device_api.cu`)
// and host-emulation verification tests.

#pragma once

#include "general_2body_kernels.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace libaoint::gpu::detail {

struct GpuSchwarzPairTask {
    int i = 0;
    int j = 0;
    int prim_pair_offset = 0;
    int nprim_pairs = 0;
};

// IEEE-754 upward-rounded square root `min { s >= sqrt(val) : s * s >= val }`,
// matching `upper_sqrt` in `src/schwarz.cpp` while propagating non-finite
// overflow (`+inf` / `NaN`) for host overflow detection.
LIBAOINT_GPU_HOST_DEVICE inline double gpu_upper_sqrt_d(double val) noexcept
{
    if (val <= 0.0) return 0.0;
    if (!std::isfinite(val)) return val;
    double s = std::sqrt(val);
    if (s * s < val) {
#if defined(__CUDA_ARCH__)
#if defined(__clang__)
        std::uint64_t u = 0;
        __builtin_memcpy(&u, &s, sizeof(double));
        u += 1ULL;
        __builtin_memcpy(&s, &u, sizeof(double));
#else
        s = __longlong_as_double(__double_as_longlong(s) + 1LL);
#endif
#else
        s = std::nextafter(s, std::numeric_limits<double>::infinity());
#endif
    }
    return s;
}

// Evaluates `upper_sqrt(max_{a in [0, dim_i), b in [0, dim_j)} |(i_a j_b | i_a j_b)|)`
// for a single orbital shell pair `(i, j)` (`0 <= li, lj <= 6`, unprescaled).
LIBAOINT_GPU_HOST_DEVICE inline double eval_pair_schwarz_norm_serial_device(
    int li,
    int lj,
    GpuAxisMode mi,
    GpuAxisMode mj,
    const GpuRysPreparedPair* __restrict__ pair_pp,
    int n_pair_pp,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,      // [gpu_num_hermite(2 * (li + lj))] (<= 2925)
    double* __restrict__ Y_buf,      // [gpu_num_hermite(li + lj) * ncart(li) * ncart(lj)]
    double* __restrict__ cart_buf0,  // [ncart(li)^2 * ncart(lj)^2]
    double* __restrict__ cart_buf1) noexcept
{
    if (n_pair_pp <= 0 || nterms <= 0) return 0.0;

    const int dim_i = gpu_axis_output_dim(li, mi);
    const int dim_j = gpu_axis_output_dim(lj, mj);
    const int dim_ij = dim_i * dim_j;
    if (dim_ij <= 0) return 0.0;

    const int nci = gpu_ncart(li);
    const int ncj = gpu_ncart(lj);
    const int ncart4 = nci * ncj * nci * ncj;
    for (int k = 0; k < ncart4; ++k) cart_buf0[k] = 0.0;

    const int L = 2 * (li + lj);
    const int zero4[4] = {0, 0, 0, 0};
    double E_bra[3][kGenHermiteEAxisSize];
    double E_ket[3][kGenHermiteEAxisSize];
    double G_stk[kGpuMaxHermiteOrder + 1];
    const auto& H = *tables.hermite24;

    for (int ib = 0; ib < n_pair_pp; ++ib) {
        const GpuRysPreparedPair bp = pair_pp[ib];
        for (int ax = 0; ax < 3; ++ax) {
            build_gen_hermite_e_axis_device(
                li, lj, bp.half_inv, bp.minus_first[ax], bp.minus_second[ax], E_bra[ax]);
        }
        for (int ik = 0; ik < n_pair_pp; ++ik) {
            const GpuRysPreparedPair kp = pair_pp[ik];
            const double pq[3] = {
                bp.center[0] - kp.center[0],
                bp.center[1] - kp.center[1],
                bp.center[2] - kp.center[2],
            };
            const double ex41 = 1.0 / (bp.zeta + kp.zeta);
            const double rho = bp.zeta * kp.zeta * ex41;
            const double T = rho * (pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2]);
            const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);

            eval_kernel_terms_core_device(
                terms, nterms, rho, T, L, base_pref, /*apply_hermite_rho_powers=*/true,
                tables, G_stk);
            eval_tetrahedral_hermite_r_inplace_serial_device(L, H, G_stk, pq, R_buf);

            for (int ax = 0; ax < 3; ++ax) {
                build_gen_hermite_e_axis_device(
                    li, lj, kp.half_inv, kp.minus_first[ax], kp.minus_second[ax], E_ket[ax]);
            }
            accumulate_general_4c_single_deriv_cart_serial_device(
                li, lj, li, lj, zero4, zero4, zero4,
                bp.two_alpha_a, bp.two_alpha_b, kp.two_alpha_a, kp.two_alpha_b,
                E_bra, E_ket, R_buf, H, Y_buf, cart_buf0);
        }
    }

    const double* ao = transform_quartet_4axis_small_device(
        li, lj, li, lj, mi, mj, mi, mj, *tables.fused_xform, cart_buf0, cart_buf1);

    double max_diag = 0.0;
    for (int m = 0; m < dim_ij; ++m) {
        const double v = std::abs(ao[static_cast<std::size_t>(m) * dim_ij + m]);
        if (!std::isfinite(v)) return v;
        if (v > max_diag) max_diag = v;
    }
    return gpu_upper_sqrt_d(max_diag);
}

// Evaluates `upper_sqrt(max_{a in [0, dim_p)} |(P_a | P_a)|)` for a single
// 2-centre auxiliary fitting shell `P` (`0 <= lp <= 7`, unprescaled).
LIBAOINT_GPU_HOST_DEVICE inline double eval_aux_schwarz_norm_serial_device(
    int lp,
    GpuAxisMode mp,
    const GpuRysPreparedPair* __restrict__ p_prims,
    int n_p_prims,
    const ::libaoint::detail::GpuKernelTerm* __restrict__ terms,
    int nterms,
    const GpuMathTablesView& tables,
    double* __restrict__ R_buf,      // [gpu_num_hermite(2 * lp)] (<= 680)
    double* __restrict__ Y_buf,      // [gpu_num_hermite(lp) * ncart(lp)] (<= 4320)
    double* __restrict__ cart_buf0,  // [ncart(lp)^2] (<= 1296)
    double* __restrict__ cart_buf1,  // [ncart(lp)^2] (<= 1296)
    double* __restrict__ ao_buf) noexcept
{
    if (n_p_prims <= 0 || nterms <= 0) return 0.0;
    const int dim_p = gpu_axis_output_dim(lp, mp);
    if (dim_p <= 0) return 0.0;

    const std::size_t stride = static_cast<std::size_t>(dim_p) * static_cast<std::size_t>(dim_p);
    eval_general_2c_pair_blocks_serial_device(
        lp, lp, mp, mp,
        p_prims, n_p_prims,
        p_prims, n_p_prims,
        terms, nterms,
        /*deriv_order=*/0, /*prescale=*/1.0,
        tables, R_buf, Y_buf, cart_buf0, cart_buf1, ao_buf, stride);

    double max_diag = 0.0;
    for (int m = 0; m < dim_p; ++m) {
        const double v = std::abs(ao_buf[static_cast<std::size_t>(m) * dim_p + m]);
        if (!std::isfinite(v)) return v;
        if (v > max_diag) max_diag = v;
    }
    return gpu_upper_sqrt_d(max_diag);
}

}  // namespace libaoint::gpu::detail
