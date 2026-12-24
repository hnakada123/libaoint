// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU whole-basis direct contraction drivers for arbitrary-grid
// electrostatic potential 1st and 2nd nuclear / grid derivatives
// (`contract_grid_potential_deriv1`, `contract_grid_potential_deriv2`).

#include "libaoint/gpu/grid_potential.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "grid/grid_drivers.hpp"
#include "grid/grid_potential_contract_common.hpp"
#include "grid/grid_potential_contraction_kernels.cuh"
#include "core/workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// ---------------------------------------------------------------------------
// Kernel 3: `1 block (128 threads) = 1 canonical shell pair` cooperative `d1`
// QM nuclear gradient builder.
// Static shared memory: `(364 + 286 + 3*364 + 3*504 + 2*441)*8 + 8` = 32.3 KB (< 48 KB).
// ---------------------------------------------------------------------------
template <int MaxLExt>
__global__ __launch_bounds__(kGridContractThreads) void grid_deriv1_atoms_coop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights,
    std::size_t chunk_n,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad_atoms)
{
    __shared__ double s_r_sum[364];
    __shared__ double s_phi0[286];
    __shared__ double s_phiX[3][364];
    __shared__ double s_e[3][504];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ int s_any_w;

    constexpr int kMaxNHerm = (MaxLExt + 1) * (MaxLExt + 2) * (MaxLExt + 3) / 6;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const auto& H = *tables.hermite12;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const double* w_cart = block_load_and_transform_pair_weight_device<kGridContractThreads>(
            task.i, task.j, sa, sb, d_D, nbf, prescale, *tables.fused_xform, s_w0, s_w1);

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;

        if (threadIdx.x == 0) {
            int nz = 0;
            for (int k = 0; k < cart_sz; ++k) {
                if (w_cart[k] != 0.0) {
                    nz = 1;
                    break;
                }
            }
            s_any_w = nz;
        }
        __syncthreads();
        if (s_any_w == 0) continue;

        const int X = (la <= lb) ? 0 : 1;
        const int l0 = la + lb;
        const int l_ext = l0 + 1;
        const int nherm0 = gpu_num_hermite(l0);
        const int nherm_ext = gpu_num_hermite(l_ext);
        const int stride_t = l_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        double gX_tot[3]{0.0, 0.0, 0.0};
        double gY_tot[3]{0.0, 0.0, 0.0};

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double zeta = alpha + beta;
                const double inv_z = 1.0 / zeta;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double sigma = 0.5 * inv_z;
                const double pref = (4.0 * kGpuPi * sigma) * scale;
                const double wa = alpha * inv_z;
                const double wb = beta * inv_z;
                const int imax_e = la + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (X == 1 ? 1 : 0);

                for (int h = static_cast<int>(threadIdx.x); h < nherm0; h += kGridContractThreads) {
                    s_phi0[h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x);
                     h < nherm_ext;
                     h += kGridContractThreads) {
                    s_r_sum[h] = 0.0;
                    s_phiX[0][h] = 0.0;
                    s_phiX[1][h] = 0.0;
                    s_phiX[2][h] = 0.0;
                }
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], s_e[ax]);
                }
                __syncthreads();

                const GpuNuclearDerivAxis1e px =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
                const GpuNuclearDerivAxis1e py =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
                const GpuNuclearDerivAxis1e pz =
                    make_nuclear_deriv_axis_device(lb, X, 1, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

                for (int idx = static_cast<int>(threadIdx.x);
                     idx < cart_sz;
                     idx += kGridContractThreads) {
                    const double w = pref * w_cart[idx];
                    if (w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, idx / nb);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, idx % nb);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phi0);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 1, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[0]);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 1, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[1]);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 0, 1, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[2]);
                }

                double my_r_sum[kMaxNHerm];
                double r_a[kMaxNHerm];
                double r_b[kMaxNHerm];
                for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] = 0.0;

                for (std::size_t g = static_cast<std::size_t>(threadIdx.x);
                     g < chunk_n;
                     g += static_cast<std::size_t>(kGridContractThreads)) {
                    const double wg = d_weights[g];
                    if (wg == 0.0) continue;
                    const double* R = eval_coulomb_1e_charge_r_device(
                        l_ext, zeta, wa, wb,
                        sa.center, sb.center, d_grids_xyz + 3u * g,
                        wg, 0.0, false, rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm_ext; ++h) {
                        my_r_sum[h] += R[h];
                    }
                }

                for (int h = 0; h < nherm_ext; ++h) {
                    const double wsum = warp_reduce_sum_f64(my_r_sum[h]);
                    if (lane == 0 && wsum != 0.0) {
                        gpu_atomic_add_f64(&s_r_sum[h], wsum);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0) {
                    double gG_sum[3]{0.0, 0.0, 0.0};
                    for (int h = 0; h < nherm0; ++h) {
                        const double ph = s_phi0[h];
                        gG_sum[0] -= ph * s_r_sum[H.shift1[0][h]];
                        gG_sum[1] -= ph * s_r_sum[H.shift1[1][h]];
                        gG_sum[2] -= ph * s_r_sum[H.shift1[2][h]];
                    }
                    for (int ax = 0; ax < 3; ++ax) {
                        double gx = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            gx = std::fma(s_phiX[ax][h], s_r_sum[h], gx);
                        }
                        gX_tot[ax] += gx;
                        gY_tot[ax] += -(gx + gG_sum[ax]);
                    }
                }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0) {
            const int atom_x = (X == 0) ? sa.atom : sb.atom;
            const int atom_y = (X == 0) ? sb.atom : sa.atom;
            scatter_1e_grad_pair_atomic_device(atom_x, atom_y, gX_tot, gY_tot, d_grad_atoms);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: `1 block (128 threads) = 1 canonical shell pair` cooperative `d2`
// QM nuclear Hessian & optional `[3*natoms, 3*chunk_n]` cross Hessian builder.
// Static shared memory: `(286 + 165 + 3*220 + 6*286 + 3*385 + 2*225)*8 + 8`
//                       = 35,464 B (34.6 KB < 48 KB).
// ---------------------------------------------------------------------------
template <int MaxLExt>
__global__ __launch_bounds__(kGridContractThreads) void grid_deriv2_atoms_coop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords_atoms,
    const double* __restrict__ d_grids_xyz,
    const double* __restrict__ d_weights,
    std::size_t chunk_n,
    std::size_t cross_row_stride,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess_atoms,
    double* __restrict__ d_hess_atom_grid_chunk)
{
    __shared__ double s_r_sum[286];
    __shared__ double s_phi0[165];
    __shared__ double s_phiX[3][220];
    __shared__ double s_phiXX[6][286];
    __shared__ double s_e[3][385];
    __shared__ double s_w0[225];
    __shared__ double s_w1[225];
    __shared__ int s_any_w;

    constexpr int kMaxNHerm = (MaxLExt + 1) * (MaxLExt + 2) * (MaxLExt + 3) / 6;
    constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const auto& H = *tables.hermite12;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const double* w_cart = block_load_and_transform_pair_weight_device<kGridContractThreads>(
            task.i, task.j, sa, sb, d_D, nbf, prescale, *tables.fused_xform, s_w0, s_w1);

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;

        if (threadIdx.x == 0) {
            int nz = 0;
            for (int k = 0; k < cart_sz; ++k) {
                if (w_cart[k] != 0.0) {
                    nz = 1;
                    break;
                }
            }
            s_any_w = nz;
        }
        __syncthreads();
        if (s_any_w == 0) continue;

        const int X = (la <= lb) ? 0 : 1;
        const int atom_x = (X == 0) ? sa.atom : sb.atom;
        const int atom_y = (X == 0) ? sb.atom : sa.atom;

        const int l0 = la + lb;
        const int l1 = l0 + 1;
        const int l_ext = l0 + 2;
        const int nherm0 = gpu_num_hermite(l0);
        const int nherm1 = gpu_num_hermite(l1);
        const int nherm_ext = gpu_num_hermite(l_ext);
        const int stride_t = l_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        double hXX_tot[6]{};
        double hXY_tot[9]{};
        double hYY_tot[6]{};

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double zeta = alpha + beta;
                const double inv_z = 1.0 / zeta;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double sigma = 0.5 * inv_z;
                const double pref = (4.0 * kGpuPi * sigma) * scale;
                const double wa = alpha * inv_z;
                const double wb = beta * inv_z;
                const int imax_e = la + (X == 0 ? 2 : 0);
                const int jmax_e = lb + (X == 1 ? 2 : 0);

                for (int h = static_cast<int>(threadIdx.x); h < nherm0; h += kGridContractThreads) {
                    s_phi0[h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x); h < nherm1; h += kGridContractThreads) {
                    s_phiX[0][h] = 0.0;
                    s_phiX[1][h] = 0.0;
                    s_phiX[2][h] = 0.0;
                }
                for (int h = static_cast<int>(threadIdx.x);
                     h < nherm_ext;
                     h += kGridContractThreads) {
                    s_r_sum[h] = 0.0;
                    for (int uv = 0; uv < 6; ++uv) s_phiXX[uv][h] = 0.0;
                }
                if (threadIdx.x < 3u) {
                    const int ax = static_cast<int>(threadIdx.x);
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma, -wb * ab[ax], wa * ab[ax], s_e[ax]);
                }
                __syncthreads();

                const GpuNuclearDerivAxis1e px =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[0], wa * ab[0]);
                const GpuNuclearDerivAxis1e py =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[1], wa * ab[1]);
                const GpuNuclearDerivAxis1e pz =
                    make_nuclear_deriv_axis_device(lb, X, 2, stride_t, alpha, beta, sigma, -wb * ab[2], wa * ab[2]);

                for (int idx = static_cast<int>(threadIdx.x);
                     idx < cart_sz;
                     idx += kGridContractThreads) {
                    const double w = pref * w_cart[idx];
                    if (w == 0.0) continue;
                    const GpuCcaComp ca_c = gpu_cca_component(la, idx / nb);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, idx % nb);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phi0);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 1, 0, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[0]);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 1, 0, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[1]);
                    accumulate_hermite_phi_elem_device<true>(
                        ca_c, cb_c, 0, 0, 1, w, s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiX[2]);
                    if (d_hess_atoms != nullptr) {
                        for (int uv = 0; uv < 6; ++uv) {
                            accumulate_hermite_phi_elem_device<true>(
                                ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
                                s_e[0], px, s_e[1], py, s_e[2], pz, H, s_phiXX[uv]);
                        }
                    }
                }
                __syncthreads();

                double my_r_sum[kMaxNHerm];
                double r_a[kMaxNHerm];
                double r_b[kMaxNHerm];
                for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] = 0.0;

                for (std::size_t g = static_cast<std::size_t>(threadIdx.x);
                     g < chunk_n;
                     g += static_cast<std::size_t>(kGridContractThreads)) {
                    const double wg = d_weights[g];
                    if (wg == 0.0) continue;
                    const double* R = eval_coulomb_1e_charge_r_device(
                        l_ext, zeta, wa, wb,
                        sa.center, sb.center, d_grids_xyz + 3u * g,
                        wg, 0.0, false, rsh, tables, r_a, r_b);
                    if (d_hess_atoms != nullptr) {
                        for (int h = 0; h < nherm_ext; ++h) my_r_sum[h] += R[h];
                    }
                    if (d_hess_atom_grid_chunk != nullptr) {
                        double hXG[9]{};
                        double hGG[6]{};
                        for (int h = 0; h < nherm0; ++h) {
                            const double ph = s_phi0[h];
                            for (int uv = 0; uv < 6; ++uv) {
                                hGG[uv] = std::fma(ph, R[H.shift2[uv][h]], hGG[uv]);
                            }
                        }
                        for (int h = 0; h < nherm1; ++h) {
                            const double r0 = R[H.shift1[0][h]];
                            const double r1 = R[H.shift1[1][h]];
                            const double r2 = R[H.shift1[2][h]];
                            for (int i = 0; i < 3; ++i) {
                                const double px_h = s_phiX[i][h];
                                hXG[3 * i + 0] -= px_h * r0;
                                hXG[3 * i + 1] -= px_h * r1;
                                hXG[3 * i + 2] -= px_h * r2;
                            }
                        }
                        const std::size_t col_base = 3u * g;
                        for (int i = 0; i < 3; ++i) {
                            for (int j = 0; j < 3; ++j) {
                                const int lo = (i < j) ? i : j;
                                const int hi = (i < j) ? j : i;
                                const double hyg = -hXG[3 * i + j] - hGG[gpu_tri_index(3, lo, hi)];
                                if (atom_x >= 0) {
                                    gpu_atomic_add_f64(
                                        d_hess_atom_grid_chunk +
                                            static_cast<std::size_t>(3 * atom_x + i) *
                                                cross_row_stride +
                                            col_base + static_cast<std::size_t>(j),
                                        hXG[3 * i + j]);
                                }
                                if (atom_y >= 0) {
                                    gpu_atomic_add_f64(
                                        d_hess_atom_grid_chunk +
                                            static_cast<std::size_t>(3 * atom_y + i) *
                                                cross_row_stride +
                                            col_base + static_cast<std::size_t>(j),
                                        hyg);
                                }
                            }
                        }
                    }
                }

                if (d_hess_atoms != nullptr) {
                    for (int h = 0; h < nherm_ext; ++h) {
                        const double wsum = warp_reduce_sum_f64(my_r_sum[h]);
                        if (lane == 0 && wsum != 0.0) {
                            gpu_atomic_add_f64(&s_r_sum[h], wsum);
                        }
                    }
                }
                __syncthreads();

                if (d_hess_atoms != nullptr && threadIdx.x == 0) {
                    double hGG_sum[6]{};
                    double hXG_sum[9]{};
                    for (int h = 0; h < nherm0; ++h) {
                        const double ph = s_phi0[h];
                        for (int uv = 0; uv < 6; ++uv) {
                            hGG_sum[uv] = std::fma(ph, s_r_sum[H.shift2[uv][h]], hGG_sum[uv]);
                        }
                    }
                    for (int h = 0; h < nherm1; ++h) {
                        const double r0 = s_r_sum[H.shift1[0][h]];
                        const double r1 = s_r_sum[H.shift1[1][h]];
                        const double r2 = s_r_sum[H.shift1[2][h]];
                        for (int i = 0; i < 3; ++i) {
                            const double px_h = s_phiX[i][h];
                            hXG_sum[3 * i + 0] -= px_h * r0;
                            hXG_sum[3 * i + 1] -= px_h * r1;
                            hXG_sum[3 * i + 2] -= px_h * r2;
                        }
                    }

                    double hXX_pair[6]{};
                    for (int uv = 0; uv < 6; ++uv) {
                        double s = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            s = std::fma(s_phiXX[uv][h], s_r_sum[h], s);
                        }
                        hXX_pair[uv] = s;
                        hXX_tot[uv] += s;
                    }

                    double hXY_pair[9]{};
                    double hYG_sum[9]{};
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            hYG_sum[3 * i + j] =
                                -hXG_sum[3 * i + j] - hGG_sum[gpu_tri_index(3, lo, hi)];
                            hXY_pair[3 * i + j] =
                                -hXX_pair[gpu_tri_index(3, lo, hi)] - hXG_sum[3 * i + j];
                            hXY_tot[3 * i + j] += hXY_pair[3 * i + j];
                        }
                    }
                    int uv = 0;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j, ++uv) {
                            hYY_tot[uv] += -hXY_pair[3 * j + i] - hYG_sum[3 * i + j];
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (d_hess_atoms != nullptr && threadIdx.x == 0) {
            scatter_1e_hess_same_center_atomic_device(
                atom_x, ncoords_atoms, hXX_tot, d_hess_atoms);
            scatter_1e_hess_same_center_atomic_device(
                atom_y, ncoords_atoms, hYY_tot, d_hess_atoms);
            scatter_1e_hess_cross_center_atomic_device(
                atom_x, atom_y, ncoords_atoms, hXY_tot, d_hess_atoms);
        }
        __syncthreads();
    }
}


}  // namespace

void contract_grid_potential_deriv1_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* grad_atoms_or_d_out,
    double* grad_grids_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    validate_basis_and_engine_for_grid_contract(eng, ctx, 1, caller);
    validate_grids_and_weights_raw(grids_xyz_or_d, weights_or_d, true, io_is_device, ngrids, caller);

    const int natoms = std::max(0, ctx.natoms());
    const std::size_t ncoords_atoms =
        checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t ncoords_grids = checked_mul_size(3u, ngrids, caller);
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);

    if (io_is_device) {
        if (mat_elems > 0 && D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null d_D buffer");
        }
    } else {
        validate_host_finite(D_or_d_D, mat_elems, "D", caller);
    }

    const bool want_atoms = (grad_atoms_or_d_out != nullptr) && (ncoords_atoms > 0);
    const bool want_grids = (grad_grids_or_d_out != nullptr) && (ncoords_grids > 0);

    if (want_atoms) {
        if (buffers_overlap(D_or_d_D, mat_elems, grad_atoms_or_d_out, ncoords_atoms) ||
            buffers_overlap(weights_or_d, ngrids, grad_atoms_or_d_out, ncoords_atoms) ||
            buffers_overlap(grids_xyz_or_d, ncoords_grids, grad_atoms_or_d_out, ncoords_atoms)) {
            throw std::invalid_argument(
                std::string(caller) +
                (io_is_device ? ": input and d_grad_atoms_out buffers must not overlap"
                              : ": input and grad_atoms_out buffers must not overlap"));
        }
    }
    if (want_grids) {
        if (buffers_overlap(D_or_d_D, mat_elems, grad_grids_or_d_out, ncoords_grids) ||
            buffers_overlap(weights_or_d, ngrids, grad_grids_or_d_out, ncoords_grids) ||
            buffers_overlap(grids_xyz_or_d, ncoords_grids, grad_grids_or_d_out, ncoords_grids)) {
            throw std::invalid_argument(
                std::string(caller) +
                (io_is_device ? ": input and d_grad_grids_out buffers must not overlap"
                              : ": input and grad_grids_out buffers must not overlap"));
        }
    }
    if (want_atoms && want_grids &&
        buffers_overlap(
            grad_atoms_or_d_out, ncoords_atoms, grad_grids_or_d_out, ncoords_grids)) {
        throw std::invalid_argument(
            std::string(caller) +
            (io_is_device ? ": d_grad_atoms_out and d_grad_grids_out must not overlap"
                          : ": grad_atoms_out and grad_grids_out must not overlap"));
    }

    if (io_is_device) {
        ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;
        if (want_atoms) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(grad_atoms_or_d_out, 0, ncoords_atoms * sizeof(double), stream));
        }
        if (want_grids) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(grad_grids_or_d_out, 0, ncoords_grids * sizeof(double), stream));
        }
    } else {
        if (want_atoms) std::fill_n(grad_atoms_or_d_out, ncoords_atoms, 0.0);
        if (want_grids) std::fill_n(grad_grids_or_d_out, ncoords_grids, 0.0);
    }

    if ((!want_atoms && !want_grids) || mat_elems == 0 || ngrids == 0 ||
        eng.prescaled_by() == 0.0) {
        return;
    }
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    if (want_grids) {
        if (io_is_device) {
            execute_phi0_to_grids_device_gpu(
                eng, ctx, D_or_d_D, grids_xyz_or_d, weights_or_d, ngrids,
                grad_grids_or_d_out, ws);
        } else {
            execute_phi0_to_grids_gpu(
                eng, ctx, D_or_d_D, grids_xyz_or_d, weights_or_d, ngrids,
                grad_grids_or_d_out, ws);
        }
    }

    if (want_atoms) {
        ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;

        auto& ob_cache = ws_impl.one_body_cache_a;
        ob_cache.prepare(
            ctx,
            eng.cartesian_shell_normalization(),
            eng.solid_harmonics_ordering(),
            stream);

        std::vector<OneBodyPairTask> pair_tasks;
        build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
        if (pair_tasks.empty()) return;

        GpuScratchScope scope(ws_impl.scratch_arena, stream);
        OneBodyPairTask* d_tasks = scope.upload(pair_tasks.data(), pair_tasks.size());
        const double* d_D = io_is_device ? D_or_d_D : scope.upload(D_or_d_D, mat_elems);
        double* d_grad = io_is_device ? grad_atoms_or_d_out : scope.zero<double>(ncoords_atoms);

        const std::size_t max_chunk = std::min(kGridChunkPoints, ngrids);
        double* d_grids_buf = io_is_device ? nullptr : scope.alloc<double>(3u * max_chunk);
        double* d_weights_buf = io_is_device ? nullptr : scope.alloc<double>(max_chunk);

        const int max_l_ext = 2 * std::max(0, ob_cache.max_l) + 1;
        const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
            pair_tasks.size(),
            static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
        const GpuMathTablesView tables_view = *ws_impl.tables;
        const double prescale = eng.prescaled_by();

        for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
            const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
            const double* d_g_chunk = nullptr;
            const double* d_w_chunk = nullptr;
            if (io_is_device) {
                d_g_chunk = grids_xyz_or_d + 3u * g0;
                d_w_chunk = weights_or_d + g0;
            } else {
                scope.copy_h2d(d_grids_buf, grids_xyz_or_d + 3u * g0, 3u * chunk_n);
                scope.copy_h2d(d_weights_buf, weights_or_d + g0, chunk_n);
                d_g_chunk = d_grids_buf;
                d_w_chunk = d_weights_buf;
            }

            if (max_l_ext <= 5) {
                grid_deriv1_atoms_coop_kernel<5><<<
                    max_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_D, nbf, d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, d_grad);
            } else if (max_l_ext <= 8) {
                grid_deriv1_atoms_coop_kernel<8><<<
                    max_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_D, nbf, d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, d_grad);
            } else {
                grid_deriv1_atoms_coop_kernel<11><<<
                    max_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_D, nbf, d_g_chunk, d_w_chunk,
                    chunk_n, rsh, prescale, tables_view, d_grad);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        if (!io_is_device) {
            scope.copy_d2h(grad_atoms_or_d_out, d_grad, ncoords_atoms);
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

void contract_grid_potential_deriv2_gpu(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D_or_d_D,
    const double* grids_xyz_or_d,
    const double* weights_or_d,
    std::size_t ngrids,
    double* hess_atoms_or_d_out,
    double* hess_grids_diag_or_d_out,
    double* hess_atom_grid_or_d_out,
    bool io_is_device,
    Workspace& ws,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    validate_basis_and_engine_for_grid_contract(eng, ctx, 2, caller);
    validate_grids_and_weights_raw(grids_xyz_or_d, weights_or_d, true, io_is_device, ngrids, caller);

    const int natoms = std::max(0, ctx.natoms());
    const std::size_t ncoords_atoms =
        checked_mul_size(3u, static_cast<std::size_t>(natoms), caller);
    const std::size_t nhess_atoms =
        checked_mul_size(ncoords_atoms, ncoords_atoms, caller);
    const std::size_t ncoords_grids = checked_mul_size(3u, ngrids, caller);
    const std::size_t ndiag_grids = checked_mul_size(6u, ngrids, caller);
    const std::size_t ncross = (hess_atom_grid_or_d_out != nullptr)
        ? checked_mul_size(ncoords_atoms, ncoords_grids, caller)
        : 0u;
    const std::size_t nbf = ctx.nbf();
    const std::size_t mat_elems = checked_mul_size(nbf, nbf, caller);

    if (io_is_device) {
        if (mat_elems > 0 && D_or_d_D == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null d_D buffer");
        }
    } else {
        validate_host_finite(D_or_d_D, mat_elems, "D", caller);
    }

    const bool want_atoms = (hess_atoms_or_d_out != nullptr) && (nhess_atoms > 0);
    const bool want_grids_diag = (hess_grids_diag_or_d_out != nullptr) && (ndiag_grids > 0);
    const bool want_cross = (hess_atom_grid_or_d_out != nullptr) && (ncross > 0);

    auto check_input_overlap = [&](const double* out_ptr, std::size_t out_len) {
        if (out_ptr == nullptr || out_len == 0) return;
        if (buffers_overlap(D_or_d_D, mat_elems, out_ptr, out_len) ||
            buffers_overlap(weights_or_d, ngrids, out_ptr, out_len) ||
            buffers_overlap(grids_xyz_or_d, ncoords_grids, out_ptr, out_len)) {
            throw std::invalid_argument(
                std::string(caller) + ": input and output buffers must not overlap");
        }
    };
    check_input_overlap(hess_atoms_or_d_out, nhess_atoms);
    check_input_overlap(hess_grids_diag_or_d_out, ndiag_grids);
    check_input_overlap(hess_atom_grid_or_d_out, ncross);

    if ((want_atoms && want_grids_diag &&
         buffers_overlap(
             hess_atoms_or_d_out, nhess_atoms, hess_grids_diag_or_d_out, ndiag_grids)) ||
        (want_atoms && want_cross &&
         buffers_overlap(
             hess_atoms_or_d_out, nhess_atoms, hess_atom_grid_or_d_out, ncross)) ||
        (want_grids_diag && want_cross &&
         buffers_overlap(
             hess_grids_diag_or_d_out, ndiag_grids, hess_atom_grid_or_d_out, ncross))) {
        throw std::invalid_argument(
            std::string(caller) + ": output Hessian buffers must not overlap");
    }

    if (io_is_device) {
        ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;
        if (want_atoms) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(hess_atoms_or_d_out, 0, nhess_atoms * sizeof(double), stream));
        }
        if (want_grids_diag) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(hess_grids_diag_or_d_out, 0, ndiag_grids * sizeof(double), stream));
        }
        if (want_cross) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(hess_atom_grid_or_d_out, 0, ncross * sizeof(double), stream));
        }
    } else {
        if (want_atoms) std::fill_n(hess_atoms_or_d_out, nhess_atoms, 0.0);
        if (want_grids_diag) std::fill_n(hess_grids_diag_or_d_out, ndiag_grids, 0.0);
        if (want_cross) std::fill_n(hess_atom_grid_or_d_out, ncross, 0.0);
    }

    if ((!want_atoms && !want_grids_diag && !want_cross) ||
        mat_elems == 0 || ngrids == 0 || eng.prescaled_by() == 0.0) {
        return;
    }
    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    if (rsh.is_zero()) return;

    if (want_grids_diag) {
        if (io_is_device) {
            execute_phi0_to_grids_device_gpu(
                eng, ctx, D_or_d_D, grids_xyz_or_d, weights_or_d, ngrids,
                hess_grids_diag_or_d_out, ws);
        } else {
            execute_phi0_to_grids_gpu(
                eng, ctx, D_or_d_D, grids_xyz_or_d, weights_or_d, ngrids,
                hess_grids_diag_or_d_out, ws);
        }
    }

    if (want_atoms || want_cross) {
        ScopedCudaDevice dev_guard(ws_impl.device_id);
        cudaStream_t stream = ws_impl.stream;

        auto& ob_cache = ws_impl.one_body_cache_a;
        ob_cache.prepare(
            ctx,
            eng.cartesian_shell_normalization(),
            eng.solid_harmonics_ordering(),
            stream);

        std::vector<OneBodyPairTask> pair_tasks;
        build_canonical_pair_tasks_host(ob_cache.nshells, pair_tasks);
        if (pair_tasks.empty()) return;

        GpuScratchScope scope(ws_impl.scratch_arena, stream);
        OneBodyPairTask* d_tasks = scope.upload(pair_tasks.data(), pair_tasks.size());
        const double* d_D = io_is_device ? D_or_d_D : scope.upload(D_or_d_D, mat_elems);
        double* d_hess = want_atoms
            ? (io_is_device ? hess_atoms_or_d_out : scope.zero<double>(nhess_atoms))
            : nullptr;

        const std::size_t max_chunk = std::min(kGridChunkPoints, ngrids);
        double* d_grids_buf = io_is_device ? nullptr : scope.alloc<double>(3u * max_chunk);
        double* d_weights_buf = io_is_device ? nullptr : scope.alloc<double>(max_chunk);
        double* d_cross_buf = (!io_is_device && want_cross)
            ? scope.alloc<double>(checked_mul_size(ncoords_atoms, 3u * max_chunk, caller))
            : nullptr;
        std::vector<double> host_cross_chunk;
        if (!io_is_device && want_cross && ngrids > kGridChunkPoints) {
            host_cross_chunk.resize(ncoords_atoms * 3u * max_chunk);
        }

        const int max_l_ext = 2 * std::max(0, ob_cache.max_l) + 2;
        const unsigned int max_blocks = static_cast<unsigned int>(std::min<std::size_t>(
            pair_tasks.size(),
            static_cast<std::size_t>(std::max(1, 4 * ws_impl.multi_processor_count))));
        const GpuMathTablesView tables_view = *ws_impl.tables;
        const double prescale = eng.prescaled_by();

        for (std::size_t g0 = 0; g0 < ngrids; g0 += kGridChunkPoints) {
            const std::size_t chunk_n = std::min(kGridChunkPoints, ngrids - g0);
            const std::size_t chunk_g_coords = 3u * chunk_n;
            const std::size_t chunk_cross_elems = ncoords_atoms * chunk_g_coords;

            const double* d_g_chunk = nullptr;
            const double* d_w_chunk = nullptr;
            double* d_cross_chunk = nullptr;
            std::size_t cross_stride = 0;

            if (io_is_device) {
                d_g_chunk = grids_xyz_or_d + 3u * g0;
                d_w_chunk = weights_or_d + g0;
                d_cross_chunk = want_cross ? (hess_atom_grid_or_d_out + 3u * g0) : nullptr;
                cross_stride = ncoords_grids;
            } else {
                scope.copy_h2d(d_grids_buf, grids_xyz_or_d + 3u * g0, chunk_g_coords);
                scope.copy_h2d(d_weights_buf, weights_or_d + g0, chunk_n);
                if (want_cross) {
                    scope.memset_zero(d_cross_buf, chunk_cross_elems);
                }
                d_g_chunk = d_grids_buf;
                d_w_chunk = d_weights_buf;
                d_cross_chunk = d_cross_buf;
                cross_stride = chunk_g_coords;
            }

            if (max_l_ext <= 6) {
                grid_deriv2_atoms_coop_kernel<6><<<
                    max_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_D, nbf, ncoords_atoms, d_g_chunk, d_w_chunk,
                    chunk_n, cross_stride, rsh, prescale, tables_view, d_hess, d_cross_chunk);
            } else {
                grid_deriv2_atoms_coop_kernel<10><<<
                    max_blocks, kGridContractThreads, 0, stream>>>(
                    d_tasks, static_cast<int>(pair_tasks.size()),
                    ob_cache.d_shells.data(), ob_cache.d_prims.data(),
                    d_D, nbf, ncoords_atoms, d_g_chunk, d_w_chunk,
                    chunk_n, cross_stride, rsh, prescale, tables_view, d_hess, d_cross_chunk);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());

            if (!io_is_device && want_cross) {
                if (chunk_n == ngrids) {
                    scope.copy_d2h(hess_atom_grid_or_d_out, d_cross_buf, chunk_cross_elems);
                } else {
                    scope.copy_d2h(host_cross_chunk.data(), d_cross_buf, chunk_cross_elems);
                    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (std::size_t r = 0; r < ncoords_atoms; ++r) {
                        std::copy_n(
                            host_cross_chunk.data() + r * chunk_g_coords,
                            chunk_g_coords,
                            hess_atom_grid_or_d_out + r * ncoords_grids + 3u * g0);
                    }
                }
            }
        }

        if (!io_is_device) {
            if (want_atoms) {
                scope.copy_d2h(hess_atoms_or_d_out, d_hess, nhess_atoms);
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
}

}  // namespace detail

void contract_grid_potential_deriv1(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* grad_atoms_out,
    double* grad_grids_out,
    Workspace& ws)
{
    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    detail::contract_grid_potential_deriv1_gpu(
        eng, ctx, D, grids_raw, weights, ngrids, grad_atoms_out, grad_grids_out,
        /*io_is_device=*/false, ws,
        "libaoint::gpu::contract_grid_potential_deriv1");
}

void contract_grid_potential_deriv2(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    const double* D,
    const std::array<double, 3>* grids,
    const double* weights,
    std::size_t ngrids,
    double* hess_atoms_out,
    double* hess_grids_diag_out,
    Workspace& ws,
    double* hess_atom_grid_out)
{
    const double* grids_raw = (grids != nullptr && ngrids > 0) ? grids[0].data() : nullptr;
    detail::contract_grid_potential_deriv2_gpu(
        eng, ctx, D, grids_raw, weights, ngrids,
        hess_atoms_out, hess_grids_diag_out, hess_atom_grid_out,
        /*io_is_device=*/false, ws,
        "libaoint::gpu::contract_grid_potential_deriv2");
}

}  // namespace libaoint::gpu
