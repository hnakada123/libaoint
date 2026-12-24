// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU shell-slice block evaluation kernels and host drivers for 1-electron
// nuclear derivative blocks (`compute1e_block`, `compute1e_compact_block`,
// `deriv_order == 0..2`, all 11 one-body operators).

#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"

#include "core/ao_transform.cuh"
#include "core/driver_common.hpp"
#include "one_body/one_body_drivers.hpp"
#include "one_body/one_body_deriv_kernels.cuh"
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

__device__ inline void store_1e_block_ao_coop_device(
    int row_off,
    int col_off,
    int dim_a,
    int dim_b,
    double scale,
    std::size_t nbf_sub_ket,
    const double* __restrict__ s_ao,
    double* __restrict__ d_plane) noexcept
{
    const int total = dim_a * dim_b;
    const auto r0 = static_cast<std::size_t>(row_off);
    const auto c0 = static_cast<std::size_t>(col_off);
    for (int idx = static_cast<int>(threadIdx.x);
         idx < total;
         idx += kOneBodyBlockThreads) {
        const int a = idx / dim_b;
        const int b = idx % dim_b;
        d_plane[(r0 + static_cast<std::size_t>(a)) * nbf_sub_ket +
                (c0 + static_cast<std::size_t>(b))] = scale * s_ao[idx];
    }
}

// Static shared memory: `(6*588 + 6*3*49 + 588) * 8` = 39,984 B (39.05 KB < 48 KB).
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_block_ovlp_kin_deriv_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int deriv_order,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out)
{
    __shared__ double s_cart[6][588];
    __shared__ double s_1d[6][3][7][7];  // S0, S1, S2, D0, D1, D2 (882 doubles >= 588)
    __shared__ double s_xform[588];

    const int tid = static_cast<int>(threadIdx.x);
    const int nprimary = (deriv_order == 1) ? 3 : 6;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = bra_shells[task.i];
        const GpuOneBodyShell sb = ket_shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int X = (la <= lb) ? 0 : 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        if (deriv_order == 1 && !is_kinetic && la == 0 && lb == 0 && ab2 == 0.0) continue;

        for (int b = 0; b < nprimary; ++b) {
            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                s_cart[b][elem] = 0.0;
            }
        }
        __syncthreads();

        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;
        const double sign_a = (X == 0) ? 1.0 : -1.0;

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double inv_z = 1.0 / (alpha + beta);
                const double exp_ab =
                    (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double x = kGpuPi * inv_z;
                const double pref = (is_kinetic ? 0.5 : 1.0) * (x * std::sqrt(x)) * scale;

                if (tid < 3) {
                    const int ax = tid;
                    if (deriv_order == 1) {
                        build_ovlp_kin_1d_axis_deriv_device<1>(
                            la, lb, X, is_kinetic, alpha, beta, inv_z, ab[ax],
                            s_1d[0][ax], s_1d[1][ax], nullptr,
                            s_1d[3][ax], s_1d[4][ax], nullptr);
                    } else {
                        build_ovlp_kin_1d_axis_deriv_device<2>(
                            la, lb, X, is_kinetic, alpha, beta, inv_z, ab[ax],
                            s_1d[0][ax], s_1d[1][ax], s_1d[2][ax],
                            s_1d[3][ax], s_1d[4][ax], s_1d[5][ax]);
                    }
                }
                __syncthreads();

                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                    const int ix = ca_c.lx, iy = ca_c.ly, iz = ca_c.lz;
                    const int jx = cb_c.lx, jy = cb_c.ly, jz = cb_c.lz;

                    const double sx0 = s_1d[0][0][ix][jx];
                    const double sy0 = s_1d[0][1][iy][jy];
                    const double sz0 = s_1d[0][2][iz][jz];
                    const double sx1 = s_1d[1][0][ix][jx];
                    const double sy1 = s_1d[1][1][iy][jy];
                    const double sz1 = s_1d[1][2][iz][jz];

                    if (deriv_order == 1) {
                        const double sp = sign_a * pref;
                        if (!is_kinetic) {
                            s_cart[0][elem] = std::fma(sp, sx1 * sy0 * sz0, s_cart[0][elem]);
                            s_cart[1][elem] = std::fma(sp, sx0 * sy1 * sz0, s_cart[1][elem]);
                            s_cart[2][elem] = std::fma(sp, sx0 * sy0 * sz1, s_cart[2][elem]);
                        } else {
                            const double dx0 = s_1d[3][0][ix][jx];
                            const double dy0 = s_1d[3][1][iy][jy];
                            const double dz0 = s_1d[3][2][iz][jz];
                            const double dx1 = s_1d[4][0][ix][jx];
                            const double dy1 = s_1d[4][1][iy][jy];
                            const double dz1 = s_1d[4][2][iz][jz];
                            s_cart[0][elem] = std::fma(sp, dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0), s_cart[0][elem]);
                            s_cart[1][elem] = std::fma(sp, dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0), s_cart[1][elem]);
                            s_cart[2][elem] = std::fma(sp, dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0), s_cart[2][elem]);
                        }
                    } else {
                        const double sx2 = s_1d[2][0][ix][jx];
                        const double sy2 = s_1d[2][1][iy][jy];
                        const double sz2 = s_1d[2][2][iz][jz];
                        if (!is_kinetic) {
                            s_cart[0][elem] = std::fma(pref, sx2 * sy0 * sz0, s_cart[0][elem]);
                            s_cart[1][elem] = std::fma(pref, sx1 * sy1 * sz0, s_cart[1][elem]);
                            s_cart[2][elem] = std::fma(pref, sx1 * sy0 * sz1, s_cart[2][elem]);
                            s_cart[3][elem] = std::fma(pref, sx0 * sy2 * sz0, s_cart[3][elem]);
                            s_cart[4][elem] = std::fma(pref, sx0 * sy1 * sz1, s_cart[4][elem]);
                            s_cart[5][elem] = std::fma(pref, sx0 * sy0 * sz2, s_cart[5][elem]);
                        } else {
                            const double dx0 = s_1d[3][0][ix][jx];
                            const double dy0 = s_1d[3][1][iy][jy];
                            const double dz0 = s_1d[3][2][iz][jz];
                            const double dx1 = s_1d[4][0][ix][jx];
                            const double dy1 = s_1d[4][1][iy][jy];
                            const double dz1 = s_1d[4][2][iz][jz];
                            const double dx2 = s_1d[5][0][ix][jx];
                            const double dy2 = s_1d[5][1][iy][jy];
                            const double dz2 = s_1d[5][2][iz][jz];
                            s_cart[0][elem] = std::fma(pref, dx2 * sy0 * sz0 + sx2 * (dy0 * sz0 + sy0 * dz0), s_cart[0][elem]);
                            s_cart[1][elem] = std::fma(pref, dx1 * sy1 * sz0 + sx1 * dy1 * sz0 + sx1 * sy1 * dz0, s_cart[1][elem]);
                            s_cart[2][elem] = std::fma(pref, dx1 * sy0 * sz1 + sx1 * dy0 * sz1 + sx1 * sy0 * dz1, s_cart[2][elem]);
                            s_cart[3][elem] = std::fma(pref, dy2 * sx0 * sz0 + sy2 * (dx0 * sz0 + sx0 * dz0), s_cart[3][elem]);
                            s_cart[4][elem] = std::fma(pref, dx0 * sy1 * sz1 + sx0 * dy1 * sz1 + sx0 * sy1 * dz1, s_cart[4][elem]);
                            s_cart[5][elem] = std::fma(pref, dz2 * sx0 * sy0 + sz2 * (dx0 * sy0 + sx0 * dy0), s_cart[5][elem]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        double* s_buf0 = &s_1d[0][0][0][0];  // 882 doubles >= 588
        if (deriv_order == 1) {
            for (int ax = 0; ax < 3; ++ax) {
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    s_buf0[elem] = s_cart[ax][elem];
                }
                __syncthreads();
                const double* s_ao = block_transform_2axis_scaled_device(
                    sa.l, sb.l,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    prescale, *tables.fused_xform, s_buf0, s_xform);
                store_1e_block_ao_coop_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    1.0, nbf_sub_ket, s_ao,
                    d_out + static_cast<std::size_t>(ax) * chunk_plane_elems);
                store_1e_block_ao_coop_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    -1.0, nbf_sub_ket, s_ao,
                    d_out + static_cast<std::size_t>(3 + ax) * chunk_plane_elems);
                __syncthreads();
            }
        } else {
            int uv = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j, ++uv) {
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        s_buf0[elem] = s_cart[uv][elem];
                    }
                    __syncthreads();
                    const double* s_ao = block_transform_2axis_scaled_device(
                        sa.l, sb.l,
                        static_cast<GpuAxisMode>(sa.axis_mode),
                        static_cast<GpuAxisMode>(sb.axis_mode),
                        prescale, *tables.fused_xform, s_buf0, s_xform);
                    const auto p_aa = static_cast<std::size_t>(gpu_tri_index(6, i, j));
                    const auto p_bb = static_cast<std::size_t>(gpu_tri_index(6, 3 + i, 3 + j));
                    const auto p_ab = static_cast<std::size_t>(gpu_tri_index(6, i, 3 + j));
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        1.0, nbf_sub_ket, s_ao, d_out + p_aa * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        1.0, nbf_sub_ket, s_ao, d_out + p_bb * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        -1.0, nbf_sub_ket, s_ao, d_out + p_ab * chunk_plane_elems);
                    if (i != j) {
                        const auto p_ba = static_cast<std::size_t>(gpu_tri_index(6, j, 3 + i));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                            -1.0, nbf_sub_ket, s_ao, d_out + p_ba * chunk_plane_elems);
                    }
                    __syncthreads();
                }
            }
        }
    }
}

// Static shared memory: `(2646 + 1155 + 882) * 8` = 37,464 B (36.59 KB < 48 KB).
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_block_multipole_deriv_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int deriv_order,
    int order,
    bool is_spherical,
    double ox,
    double oy,
    double oz,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out)
{
    __shared__ double s_cart[2646];
    __shared__ double s_M[3][5][7][11];
    __shared__ double s_xform[2][441];

    const int tid = static_cast<int>(threadIdx.x);
    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;
    const int nderiv = (deriv_order == 1) ? 6 : 21;
    const int d_step = (deriv_order == 1) ? 6 : 11;
    const auto* sphe_csr = tables.sphe_multipole_csr;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = bra_shells[task.i];
        const GpuOneBodyShell sb = ket_shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int imax = la + deriv_order;
        const int jmax = lb + deriv_order + order;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double bo[3] = {
            sb.center[0] - origin[0],
            sb.center[1] - origin[1],
            sb.center[2] - origin[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

        for (int op = 0; op < ncomp; ++op) {
            const int p0 =
                is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op)] : op;
            const int p1 =
                is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op + 1)] : (op + 1);

            for (int d0 = 0; d0 < nderiv; d0 += d_step) {
                const int d_cnt = (d0 + d_step <= nderiv) ? d_step : (nderiv - d0);
                for (int idx = tid; idx < d_cnt * cart_sz; idx += kOneBodyBlockThreads) {
                    s_cart[idx] = 0.0;
                }
                __syncthreads();

                for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                    const double alpha = pa_list[ipa].alpha;
                    const double ca = pa_list[ipa].coeff;
                    for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                        const double beta = pb_list[ipb].alpha;
                        const double cacb = ca * pb_list[ipb].coeff;
                        const double inv_z = 1.0 / (alpha + beta);
                        const double exp_ab =
                            (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                        const double scale = cacb * exp_ab;
                        if (scale == 0.0) continue;

                        const double x = kGpuPi * inv_z;
                        const double pref = (x * std::sqrt(x)) * scale;
                        const double two_a = 2.0 * alpha;
                        const double two_b = 2.0 * beta;

                        if (tid < 3) {
                            const int ax = tid;
                            build_multipole_1d_axis_device(
                                imax, jmax, order, 0.5 * inv_z,
                                (-beta * inv_z) * ab[ax], (alpha * inv_z) * ab[ax], bo[ax],
                                s_M[ax]);
                        }
                        __syncthreads();

                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                            const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);

                            if (deriv_order == 1) {
                                double acc6[6]{};
                                for (int p = p0; p < p1; ++p) {
                                    const int mom_idx =
                                        is_spherical ? sphe_csr->moment[static_cast<std::size_t>(p)] : p;
                                    const double w_pref =
                                        pref * (is_spherical ? sphe_csr->coef[static_cast<std::size_t>(p)] : 1.0);
                                    const GpuMultipoleTriple1e mt =
                                        gpu_multipole_triple_1e(mom_idx);
                                    const double mx0 = s_M[0][mt.kx][ca_c.lx][cb_c.lx];
                                    const double my0 = s_M[1][mt.ky][ca_c.ly][cb_c.ly];
                                    const double mz0 = s_M[2][mt.kz][ca_c.lz][cb_c.lz];
                                    const double mAx = eval_multipole_1d_deriv_device(s_M[0], mt.kx, ca_c.lx, cb_c.lx, 1, 0, two_a, two_b);
                                    const double mAy = eval_multipole_1d_deriv_device(s_M[1], mt.ky, ca_c.ly, cb_c.ly, 1, 0, two_a, two_b);
                                    const double mAz = eval_multipole_1d_deriv_device(s_M[2], mt.kz, ca_c.lz, cb_c.lz, 1, 0, two_a, two_b);
                                    const double mBx = eval_multipole_1d_deriv_device(s_M[0], mt.kx, ca_c.lx, cb_c.lx, 0, 1, two_a, two_b);
                                    const double mBy = eval_multipole_1d_deriv_device(s_M[1], mt.ky, ca_c.ly, cb_c.ly, 0, 1, two_a, two_b);
                                    const double mBz = eval_multipole_1d_deriv_device(s_M[2], mt.kz, ca_c.lz, cb_c.lz, 0, 1, two_a, two_b);
                                    acc6[0] = std::fma(w_pref, mAx * my0 * mz0, acc6[0]);
                                    acc6[1] = std::fma(w_pref, mx0 * mAy * mz0, acc6[1]);
                                    acc6[2] = std::fma(w_pref, mx0 * my0 * mAz, acc6[2]);
                                    acc6[3] = std::fma(w_pref, mBx * my0 * mz0, acc6[3]);
                                    acc6[4] = std::fma(w_pref, mx0 * mBy * mz0, acc6[4]);
                                    acc6[5] = std::fma(w_pref, mx0 * my0 * mBz, acc6[5]);
                                }
                                for (int dl = 0; dl < 6; ++dl) {
                                    s_cart[dl * cart_sz + elem] += acc6[dl];
                                }
                            } else {
                                double acc11[11]{};
                                for (int p = p0; p < p1; ++p) {
                                    const int mom_idx =
                                        is_spherical ? sphe_csr->moment[static_cast<std::size_t>(p)] : p;
                                    const double w_pref =
                                        pref * (is_spherical ? sphe_csr->coef[static_cast<std::size_t>(p)] : 1.0);
                                    const GpuMultipoleTriple1e mt =
                                        gpu_multipole_triple_1e(mom_idx);
                                    for (int dl = 0; dl < d_cnt; ++dl) {
                                        int da[3], db[3];
                                        decode_1e_d2_21_orders_device(d0 + dl, da, db);
                                        const double vx = eval_multipole_1d_deriv_device(
                                            s_M[0], mt.kx, ca_c.lx, cb_c.lx, da[0], db[0], two_a, two_b);
                                        const double vy = eval_multipole_1d_deriv_device(
                                            s_M[1], mt.ky, ca_c.ly, cb_c.ly, da[1], db[1], two_a, two_b);
                                        const double vz = eval_multipole_1d_deriv_device(
                                            s_M[2], mt.kz, ca_c.lz, cb_c.lz, da[2], db[2], two_a, two_b);
                                        acc11[dl] = std::fma(w_pref, vx * vy * vz, acc11[dl]);
                                    }
                                }
                                for (int dl = 0; dl < d_cnt; ++dl) {
                                    s_cart[dl * cart_sz + elem] += acc11[dl];
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                for (int dl = 0; dl < d_cnt; ++dl) {
                    const double* src_d = s_cart + dl * cart_sz;
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        s_xform[0][elem] = src_d[elem];
                    }
                    __syncthreads();
                    const double* s_ao = block_transform_2axis_scaled_device(
                        sa.l, sb.l,
                        static_cast<GpuAxisMode>(sa.axis_mode),
                        static_cast<GpuAxisMode>(sb.axis_mode),
                        prescale, *tables.fused_xform, s_xform[0], s_xform[1]);
                    const std::size_t plane_idx =
                        static_cast<std::size_t>(d0 + dl) * static_cast<std::size_t>(ncomp) +
                        static_cast<std::size_t>(op);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        1.0, nbf_sub_ket, s_ao,
                        d_out + plane_idx * chunk_plane_elems);
                    __syncthreads();
                }
            }
        }
    }
}

// Specialized `<IsOpVop>` block-derivative kernel for `nuclear`-family & `opVop`.
// Pass 1 uses 4-warp `accumulate_charges_hermite_r_block_device` by aliasing
// `s_r_work[1820]` with `s_E_raw[3][588]` (static SMEM = 39.41 KB < 48 KB).
template <bool IsOpVop>
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_block_nuclear_opvop_deriv_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int deriv_order,
    bool compact_only,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ all_charges,
    std::size_t ncharges,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_out)
{
    __shared__ double s_acc[2700];
    __shared__ union {
        double E_raw[3][588];
        double r_work[1820];
    } s_work;
    __shared__ double s_R[455];
    __shared__ double s_r000[4][13];
    __shared__ double s_pc[4][3];
    __shared__ const double* s_r_res[4];
    __shared__ double s_z_cusp;
    __shared__ int s_any_non_cusp;

    const int tid = static_cast<int>(threadIdx.x);
    constexpr int kNComp = IsOpVop ? 4 : 1;
    const auto& H = *tables.hermite12;

    constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = bra_shells[task.i];
        const GpuOneBodyShell sb = ket_shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int dim_a = sa.dim_out;
        const int dim_b = sb.dim_out;
        const int total_ao = dim_a * dim_b;
        const int X = (la <= lb) ? 0 : 1;
        const int Y = 1 - X;

        const int L_0 = la + lb + (IsOpVop ? 2 : 0);
        const int L_ext = L_0 + deriv_order;
        const int nherm_ext = gpu_num_hermite(L_ext);
        const int stride_t = L_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

        bool check_opvop_cusp = false;
        bool coin_same_shell = false;
        if constexpr (IsOpVop) {
            check_opvop_cusp =
                (deriv_order == 2) && la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr;
            if (check_opvop_cusp && sa.nprims == sb.nprims) {
                coin_same_shell = true;
                for (int p = 0; p < sa.nprims; ++p) {
                    if (pa_list[p].alpha != pb_list[p].alpha ||
                        pa_list[p].coeff != pb_list[p].coeff) {
                        coin_same_shell = false;
                        break;
                    }
                }
            }
        }

        const int n_shell_sets = (deriv_order == 1) ? 3 : 6;
        for (int idx = tid; idx < n_shell_sets * kNComp * cart_sz; idx += kOneBodyBlockThreads) {
            s_acc[idx] = 0.0;
        }
        __syncthreads();

        // Pass 1: primary center `X` (`d1`: 3 sets, `d2`: 6 `XX` sets)
        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double zeta = alpha + beta;
                const double inv_z = 1.0 / zeta;
                const double exp_ab =
                    (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double sigma = 0.5 * inv_z;
                const double pref = (4.0 * kGpuPi * sigma) * scale;
                const double wa_pos = alpha * inv_z;
                const double wb_pos = beta * inv_z;
                const int imax_e = la + (IsOpVop ? 1 : 0) + (X == 0 ? deriv_order : 0);
                const int jmax_e = lb + (IsOpVop ? 1 : 0) + (X == 1 ? deriv_order : 0);

                if (check_opvop_cusp) {
                    for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) s_R[h] = 0.0;
                    if (tid == 0) {
                        s_z_cusp = 0.0;
                        s_any_non_cusp = 0;
                    }
                    __syncthreads();
                    if (tid < 32) {
                        const int lane = tid;
                        for (std::size_t c = 0; c < ncharges; ++c) {
                            const GpuCharge1e ch = all_charges[c];
                            if (ch.mq == 0.0) continue;
                            const bool is_cusp =
                                (ch.is_gauss == 0u) &&
                                ch.center[0] == sa.center[0] &&
                                ch.center[1] == sa.center[1] &&
                                ch.center[2] == sa.center[2];
                            if (is_cusp) {
                                if (lane == 0) s_z_cusp += rsh.full_scale * (-ch.mq);
                            } else {
                                if (lane == 0) s_any_non_cusp = 1;
                                const double* R = eval_coulomb_1e_charge_r_warp_device(
                                    L_ext, lane, zeta, wa_pos, wb_pos,
                                    sa.center, sb.center, ch, rsh, tables,
                                    s_r000[0], s_pc[0], s_work.r_work, s_work.r_work + 364);
                                for (int h = lane; h < nherm_ext; h += 32) {
                                    s_R[h] += R[h];
                                }
                            }
                            __syncwarp();
                        }
                    }
                    __syncthreads();
                } else {
                    if (tid == 0) {
                        s_z_cusp = 0.0;
                        s_any_non_cusp = 1;
                    }
                    accumulate_charges_hermite_r_block_device(
                        L_ext, zeta, wa_pos, wb_pos, sa.center, sb.center,
                        all_charges, ncharges, rsh, tables,
                        s_R, s_work.r_work, s_r000, s_pc, s_r_res);
                }

                // `s_work.r_work` is done; build `s_work.E_raw` before contraction.
                if (tid < 3) {
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[tid], wa_pos * ab[tid], s_work.E_raw[tid]);
                }
                __syncthreads();

                if constexpr (IsOpVop) {
                    if (check_opvop_cusp && tid == 0 && s_z_cusp != 0.0) {
                        double c_xc = 0.0, c_xx = 0.0, c_tau = 0.0;
                        eval_opvop_d2_cusp_prim_terms_device(
                            X, coin_same_shell, alpha, beta, inv_z, pref, c_xc, c_xx, c_tau);
                        const double xx_d = s_z_cusp * c_xx;
                        s_acc[(0 * 4 + 0) * cart_sz] += xx_d;
                        s_acc[(3 * 4 + 0) * cart_sz] += xx_d;
                        s_acc[(5 * 4 + 0) * cart_sz] += xx_d;
                    }
                }
                if (s_any_non_cusp != 0) {
                    if constexpr (!IsOpVop) {
                        const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                            const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                            if (deriv_order == 1) {
                                for (int ax = 0; ax < 3; ++ax) {
                                    const double v = eval_nuclear_elem_shifted_r_device(
                                        ca_c, cb_c, ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                                        0, 0, s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H);
                                    s_acc[ax * cart_sz + elem] =
                                        std::fma(pref, v, s_acc[ax * cart_sz + elem]);
                                }
                            } else {
                                for (int uv = 0; uv < 6; ++uv) {
                                    const double v = eval_nuclear_elem_shifted_r_device(
                                        ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                        0, 0, s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H);
                                    s_acc[uv * cart_sz + elem] =
                                        std::fma(pref, v, s_acc[uv * cart_sz + elem]);
                                }
                            }
                        }
                    } else {
                        const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                            lb, X, deriv_order, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                            const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                            double v4[4];
                            if (deriv_order == 1) {
                                for (int ax = 0; ax < 3; ++ax) {
                                    eval_opvop_elem4_shifted_r_device(
                                        ca_c, cb_c, ax == 0 ? 1 : 0, ax == 1 ? 1 : 0, ax == 2 ? 1 : 0,
                                        0, 0, pref, s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H, v4);
                                    for (int m = 0; m < 4; ++m) {
                                        s_acc[(ax * 4 + m) * cart_sz + elem] += v4[m];
                                    }
                                }
                            } else {
                                for (int uv = 0; uv < 6; ++uv) {
                                    eval_opvop_elem4_shifted_r_device(
                                        ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                        0, 0, pref, s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H, v4);
                                    for (int m = 0; m < 4; ++m) {
                                        s_acc[(uv * 4 + m) * cart_sz + elem] += v4[m];
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        auto d2_plane = [&](std::size_t P, std::size_t Q, int m) noexcept -> double* {
            const std::size_t idx =
                map_1e_nuclear_d2_deriv_idx_device(ncharges, P, Q, compact_only) *
                    static_cast<std::size_t>(kNComp) +
                static_cast<std::size_t>(m);
            return d_out + idx * chunk_plane_elems;
        };
        auto d2_ab_plane = [&](int ix, int jy, int m) noexcept -> double* {
            return (X == 0)
                ? d2_plane(static_cast<std::size_t>(ix), static_cast<std::size_t>(3 + jy), m)
                : d2_plane(static_cast<std::size_t>(jy), static_cast<std::size_t>(3 + ix), m);
        };

        if (deriv_order == 1) {
            for (int ax = 0; ax < 3; ++ax) {
                for (int m = 0; m < kNComp; ++m) {
                    const double* src = s_acc + (ax * kNComp + m) * cart_sz;
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        s_work.E_raw[0][elem] = src[elem];
                    }
                    __syncthreads();
                    const double* s_ao = block_transform_2axis_scaled_device(
                        sa.l, sb.l,
                        static_cast<GpuAxisMode>(sa.axis_mode),
                        static_cast<GpuAxisMode>(sb.axis_mode),
                        prescale, *tables.fused_xform, s_work.E_raw[0], s_work.E_raw[1]);
                    const auto pX = static_cast<std::size_t>((3 * X + ax) * kNComp + m);
                    const auto pY = static_cast<std::size_t>((3 * Y + ax) * kNComp + m);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, dim_a, dim_b,
                        1.0, nbf_sub_ket, s_ao, d_out + pX * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, dim_a, dim_b,
                        -1.0, nbf_sub_ket, s_ao, d_out + pY * chunk_plane_elems);
                    __syncthreads();
                }
            }
        } else {
            int uv = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j, ++uv) {
                    for (int m = 0; m < kNComp; ++m) {
                        const double* src = s_acc + (uv * kNComp + m) * cart_sz;
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_work.E_raw[0][elem] = src[elem];
                        }
                        __syncthreads();
                        const double* s_ao = block_transform_2axis_scaled_device(
                            sa.l, sb.l,
                            static_cast<GpuAxisMode>(sa.axis_mode),
                            static_cast<GpuAxisMode>(sb.axis_mode),
                            prescale, *tables.fused_xform, s_work.E_raw[0], s_work.E_raw[1]);
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, 1.0, nbf_sub_ket, s_ao,
                            d2_plane(static_cast<std::size_t>(3 * X + i),
                                     static_cast<std::size_t>(3 * X + j), m));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, 1.0, nbf_sub_ket, s_ao,
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     static_cast<std::size_t>(3 * Y + j), m));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, -1.0, nbf_sub_ket, s_ao,
                            d2_ab_plane(i, j, m));
                        if (i != j) {
                            store_1e_block_ao_coop_device(
                                task.row_off, task.col_off, dim_a, dim_b, -1.0, nbf_sub_ket, s_ao,
                                d2_ab_plane(j, i, m));
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Pass 2: per-charge `dC` (`d1`) or `CC + XC` -> `YC, AB, YY` (`d2`)
        for (std::size_t c = 0; c < ncharges; ++c) {
            const GpuCharge1e ch = all_charges[c];
            if (ch.mq == 0.0) continue;

            if (deriv_order == 1) {
                for (int idx = tid; idx < 3 * kNComp * cart_sz; idx += kOneBodyBlockThreads) {
                    s_acc[idx] = 0.0;
                }
                __syncthreads();

                for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                    const double alpha = pa_list[ipa].alpha;
                    const double ca = pa_list[ipa].coeff;
                    for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                        const double beta = pb_list[ipb].alpha;
                        const double cacb = ca * pb_list[ipb].coeff;
                        const double zeta = alpha + beta;
                        const double inv_z = 1.0 / zeta;
                        const double exp_ab =
                            (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                        const double scale = cacb * exp_ab;
                        if (scale == 0.0) continue;

                        const double sigma = 0.5 * inv_z;
                        const double pref = (4.0 * kGpuPi * sigma) * scale;
                        const double wa_pos = alpha * inv_z;
                        const double wb_pos = beta * inv_z;
                        const int imax_e = la + (IsOpVop ? 1 : 0);
                        const int jmax_e = lb + (IsOpVop ? 1 : 0);

                        if (tid < 32) {
                            const int lane = tid;
                            const double* R = eval_coulomb_1e_charge_r_warp_device(
                                L_ext, lane, zeta, wa_pos, wb_pos,
                                sa.center, sb.center, ch, rsh, tables,
                                s_r000[0], s_pc[0], s_work.r_work, s_work.r_work + 364);
                            for (int h = lane; h < nherm_ext; h += 32) s_R[h] = R[h];
                        }
                        __syncthreads();

                        if (tid < 3) {
                            compute_e_coeffs_1d_device(
                                imax_e, jmax_e, stride_t, sigma,
                                -wb_pos * ab[tid], wa_pos * ab[tid], s_work.E_raw[tid]);
                        }
                        __syncthreads();

                        if constexpr (!IsOpVop) {
                            const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                            const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                            const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                                const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                                for (int ax = 0; ax < 3; ++ax) {
                                    const double v = eval_nuclear_elem_shifted_r_device(
                                        ca_c, cb_c, 0, 0, 0, 1, ax,
                                        s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H);
                                    s_acc[ax * cart_sz + elem] =
                                        std::fma(pref, v, s_acc[ax * cart_sz + elem]);
                                }
                            }
                        } else {
                            const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                            const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                            const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                                lb, 0, 0, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                                const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                                double v4[4];
                                for (int ax = 0; ax < 3; ++ax) {
                                    eval_opvop_elem4_shifted_r_device(
                                        ca_c, cb_c, 0, 0, 0, 1, ax, pref,
                                        s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H, v4);
                                    for (int m = 0; m < 4; ++m) {
                                        s_acc[(ax * 4 + m) * cart_sz + elem] += v4[m];
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }

                for (int ax = 0; ax < 3; ++ax) {
                    for (int m = 0; m < kNComp; ++m) {
                        const double* src = s_acc + (ax * kNComp + m) * cart_sz;
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_work.E_raw[0][elem] = src[elem];
                        }
                        __syncthreads();
                        const double* s_ao = block_transform_2axis_scaled_device(
                            sa.l, sb.l,
                            static_cast<GpuAxisMode>(sa.axis_mode),
                            static_cast<GpuAxisMode>(sb.axis_mode),
                            prescale, *tables.fused_xform, s_work.E_raw[0], s_work.E_raw[1]);
                        const std::size_t pC =
                            (6u + 3u * c + static_cast<std::size_t>(ax)) *
                                static_cast<std::size_t>(kNComp) +
                            static_cast<std::size_t>(m);
                        const std::size_t pY =
                            static_cast<std::size_t>((3 * Y + ax) * kNComp + m);
                        double* dst_C = d_out + pC * chunk_plane_elems;
                        double* dst_Y = d_out + pY * chunk_plane_elems;
                        for (int idx = tid; idx < total_ao; idx += kOneBodyBlockThreads) {
                            const int a = idx / dim_b;
                            const int b = idx % dim_b;
                            const std::size_t eoff =
                                (static_cast<std::size_t>(task.row_off) + static_cast<std::size_t>(a)) *
                                    nbf_sub_ket +
                                (static_cast<std::size_t>(task.col_off) + static_cast<std::size_t>(b));
                            const double val = s_ao[idx];
                            dst_C[eoff] = val;
                            dst_Y[eoff] -= val;
                        }
                        __syncthreads();
                    }
                }
                continue;
            }

            // `deriv_order == 2`
            bool is_cusp = false;
            if constexpr (IsOpVop) {
                is_cusp =
                    check_opvop_cusp && (ch.is_gauss == 0u) &&
                    ch.center[0] == sa.center[0] &&
                    ch.center[1] == sa.center[1] &&
                    ch.center[2] == sa.center[2];
            }
            if (is_cusp) {
                if constexpr (IsOpVop) {
                    if (tid == 0) {
                        const double z_eff = rsh.full_scale * (-ch.mq);
                        double xc_d_sum = 0.0;
                        double tau_sum = 0.0;
                        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                            const double alpha = pa_list[ipa].alpha;
                            const double ca = pa_list[ipa].coeff;
                            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                                const double beta = pb_list[ipb].alpha;
                                const double cacb = ca * pb_list[ipb].coeff;
                                if (cacb == 0.0) continue;
                                const double inv_z = 1.0 / (alpha + beta);
                                const double pref = (2.0 * kGpuPi * inv_z) * cacb;
                                double c_xc = 0.0, c_xx = 0.0, c_tau = 0.0;
                                eval_opvop_d2_cusp_prim_terms_device(
                                    X, coin_same_shell, alpha, beta, inv_z, pref, c_xc, c_xx, c_tau);
                                xc_d_sum += c_xc;
                                tau_sum += c_tau;
                            }
                        }
                        xc_d_sum *= prescale * z_eff;
                        tau_sum *= prescale * z_eff;
                        const std::size_t eoff =
                            static_cast<std::size_t>(task.row_off) * nbf_sub_ket +
                            static_cast<std::size_t>(task.col_off);
                        const std::size_t c_base = 6u + 3u * c;
                        d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 0u, 0)[eoff] = xc_d_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 1u, 0)[eoff] = xc_d_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 2u, 0)[eoff] = xc_d_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 1u, 3)[eoff] = tau_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 0u, 3)[eoff] = -tau_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 1), c_base + 2u, 1)[eoff] = tau_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 1u, 1)[eoff] = -tau_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 2), c_base + 0u, 2)[eoff] = tau_sum;
                        d2_plane(static_cast<std::size_t>(3 * X + 0), c_base + 2u, 2)[eoff] = -tau_sum;
                    }
                    __syncthreads();
                }
            } else {
                const int blk_stride = kNComp * cart_sz;
                const int max_blks = 2700 / blk_stride;
                for (int blk0 = 0; blk0 < 15; blk0 += max_blks) {
                    const int blk_cnt = (blk0 + max_blks <= 15) ? max_blks : (15 - blk0);
                    for (int idx = tid; idx < blk_cnt * blk_stride; idx += kOneBodyBlockThreads) {
                        s_acc[idx] = 0.0;
                    }
                    __syncthreads();

                    const bool need_dx1 = (blk0 + blk_cnt > 6);
                    const int d_ord_max = need_dx1 ? 1 : 0;

                    for (int ipa = 0; ipa < sa.nprims; ++ipa) {
                        const double alpha = pa_list[ipa].alpha;
                        const double ca = pa_list[ipa].coeff;
                        for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                            const double beta = pb_list[ipb].alpha;
                            const double cacb = ca * pb_list[ipb].coeff;
                            const double zeta = alpha + beta;
                            const double inv_z = 1.0 / zeta;
                            const double exp_ab =
                                (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                            const double scale = cacb * exp_ab;
                            if (scale == 0.0) continue;

                            const double sigma = 0.5 * inv_z;
                            const double pref = (4.0 * kGpuPi * sigma) * scale;
                            const double wa_pos = alpha * inv_z;
                            const double wb_pos = beta * inv_z;
                            const int imax_e = la + (IsOpVop ? 1 : 0) + (X == 0 ? d_ord_max : 0);
                            const int jmax_e = lb + (IsOpVop ? 1 : 0) + (X == 1 ? d_ord_max : 0);

                            if (tid < 32) {
                                const int lane = tid;
                                const double* R = eval_coulomb_1e_charge_r_warp_device(
                                    L_ext, lane, zeta, wa_pos, wb_pos,
                                    sa.center, sb.center, ch, rsh, tables,
                                    s_r000[0], s_pc[0], s_work.r_work, s_work.r_work + 364);
                                for (int h = lane; h < nherm_ext; h += 32) s_R[h] = R[h];
                            }
                            __syncthreads();

                            if (tid < 3) {
                                compute_e_coeffs_1d_device(
                                    imax_e, jmax_e, stride_t, sigma,
                                    -wb_pos * ab[tid], wa_pos * ab[tid], s_work.E_raw[tid]);
                            }
                            __syncthreads();

                            if constexpr (!IsOpVop) {
                                const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                                const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                                const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                    const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                                    const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                                    for (int bl = 0; bl < blk_cnt; ++bl) {
                                        const int b_id = blk0 + bl;
                                        double v = 0.0;
                                        if (b_id < 6) {
                                            v = eval_nuclear_elem_shifted_r_device(
                                                ca_c, cb_c, 0, 0, 0, 2, b_id,
                                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            v = eval_nuclear_elem_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d,
                                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H);
                                        }
                                        s_acc[bl * cart_sz + elem] =
                                            std::fma(pref, v, s_acc[bl * cart_sz + elem]);
                                    }
                                }
                            } else {
                                const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                                const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                                const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                                    lb, X, d_ord_max, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                    const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                                    const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                                    double v4[4];
                                    for (int bl = 0; bl < blk_cnt; ++bl) {
                                        const int b_id = blk0 + bl;
                                        if (b_id < 6) {
                                            eval_opvop_elem4_shifted_r_device(
                                                ca_c, cb_c, 0, 0, 0, 2, b_id, pref,
                                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H, v4);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            eval_opvop_elem4_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d, pref,
                                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz, s_R, H, v4);
                                        }
                                        for (int m = 0; m < 4; ++m) {
                                            s_acc[(bl * 4 + m) * cart_sz + elem] += v4[m];
                                        }
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }

                    const std::size_t c_base = 6u + 3u * c;
                    for (int bl = 0; bl < blk_cnt; ++bl) {
                        const int b_id = blk0 + bl;
                        std::size_t P = 0, Q = 0;
                        if (b_id < 6) {
                            int uv_k = 0;
                            for (int ii = 0; ii < 3; ++ii) {
                                for (int jj = ii; jj < 3; ++jj, ++uv_k) {
                                    if (uv_k == b_id) {
                                        P = c_base + static_cast<std::size_t>(ii);
                                        Q = c_base + static_cast<std::size_t>(jj);
                                    }
                                }
                            }
                        } else {
                            const int ij = b_id - 6;
                            P = static_cast<std::size_t>(3 * X + ij / 3);
                            Q = c_base + static_cast<std::size_t>(ij % 3);
                        }
                        for (int m = 0; m < kNComp; ++m) {
                            const double* src = s_acc + (bl * kNComp + m) * cart_sz;
                            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                s_work.E_raw[0][elem] = src[elem];
                            }
                            __syncthreads();
                            const double* s_ao = block_transform_2axis_scaled_device(
                                sa.l, sb.l,
                                static_cast<GpuAxisMode>(sa.axis_mode),
                                static_cast<GpuAxisMode>(sb.axis_mode),
                                prescale, *tables.fused_xform, s_work.E_raw[0], s_work.E_raw[1]);
                            store_1e_block_ao_coop_device(
                                task.row_off, task.col_off, dim_a, dim_b, 1.0, nbf_sub_ket, s_ao,
                                d2_plane(P, Q, m));
                            __syncthreads();
                        }
                    }
                }
            }

            const std::size_t c_base = 6u + 3u * c;
            for (int m = 0; m < kNComp; ++m) {
                for (int idx = tid; idx < total_ao; idx += kOneBodyBlockThreads) {
                    const int a = idx / dim_b;
                    const int b = idx % dim_b;
                    const std::size_t eoff =
                        (static_cast<std::size_t>(task.row_off) + static_cast<std::size_t>(a)) *
                            nbf_sub_ket +
                        (static_cast<std::size_t>(task.col_off) + static_cast<std::size_t>(b));
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            const double xc_ij =
                                d2_plane(static_cast<std::size_t>(3 * X + i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            const double cc_ij =
                                d2_plane(c_base + static_cast<std::size_t>(lo),
                                         c_base + static_cast<std::size_t>(hi), m)[eoff];
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     c_base + static_cast<std::size_t>(j), m)[eoff] =
                                -xc_ij - cc_ij;
                            d2_ab_plane(i, j, m)[eoff] -= xc_ij;
                        }
                    }
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j) {
                            const double xc_ij =
                                d2_plane(static_cast<std::size_t>(3 * X + i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            const double xc_ji =
                                d2_plane(static_cast<std::size_t>(3 * X + j),
                                         c_base + static_cast<std::size_t>(i), m)[eoff];
                            const double cc_ij =
                                d2_plane(c_base + static_cast<std::size_t>(i),
                                         c_base + static_cast<std::size_t>(j), m)[eoff];
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     static_cast<std::size_t>(3 * Y + j), m)[eoff] +=
                                (xc_ij + xc_ji) + cc_ij;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

}  // namespace

void compute_one_body_block_gpu(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    bool compact_only,
    bool out_is_device,
    Workspace& ws,
    const char* caller)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::x_x) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::x_x");
    }
    const Operator oper = ev.oper();
    const std::size_t ncomp = one_body_base_ncomp(oper);
    if (ncomp == 0u) {
        throw std::logic_error(std::string(caller) + ": evaluator does not hold a 1-body operator");
    }
    const int deriv_order = ev.deriv_order();
    if (deriv_order < 0 || deriv_order > 2) {
        throw std::logic_error(std::string(caller) + ": deriv_order must be 0, 1, or 2");
    }

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t nbf_sub_bra = bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket = ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t nsets = compact_only ? ev.ncompact_shellsets() : ev.nshellsets();
    const std::size_t mat_elems = checked_mul_size(nbf_sub_bra, nbf_sub_ket, caller);
    const std::size_t total_elems = checked_mul_size(nsets, mat_elems, caller);
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }

    // Validate angular momentum limits across the requested shell slice
    const auto& b_shells_host = bra_basis.shells();
    const auto& k_shells_host = ket_basis.shells();
    for (int i = bra_sh_begin; i < bra_sh_end; ++i) {
        const auto& si = b_shells_host[static_cast<std::size_t>(i)];
        if (si.alpha.empty()) continue;
        const int la = si.contr[0].l;
        for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
            const auto& sj = k_shells_host[static_cast<std::size_t>(j)];
            if (sj.alpha.empty()) continue;
            const int lb = sj.contr[0].l;
            if (oper == Operator::overlap || oper == Operator::kinetic) {
                if (std::max(la, lb) > LIBAOINT_MAX_AM) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(LIBAOINT_MAX_AM + 1),
                        static_cast<std::size_t>(std::max(la, lb)));
                }
                const int l_cap = LIBAOINT_MAX_AM - deriv_order;
                if (std::min(la, lb) > l_cap) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(std::max(0, l_cap + 1)),
                        static_cast<std::size_t>(std::min(la, lb)));
                }
            } else {
                const int l_cap =
                    (oper == Operator::opVop)
                        ? (LIBAOINT_MAX_AM - 1 - deriv_order)
                        : (LIBAOINT_MAX_AM - deriv_order);
                if (std::max(la, lb) > l_cap) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(std::max(0, l_cap + 1)),
                        static_cast<std::size_t>(std::max(la, lb)));
                }
            }
        }
    }

    if (deriv_order == 0) {
        compute_one_body_matrix_block(
            ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
            out, ws, out_is_device);
        return;
    }

    auto zero_return = [&]() {
        if (out_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out, 0, total_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(out, total_elems, 0.0);
        }
    };

    const double prescale = ev.prescaled_by();
    if (ev.is_zero_operator() || !(std::abs(prescale) > 0.0)) {
        zero_return();
        return;
    }

    const bool is_multipole =
        (oper == Operator::emultipole1 || oper == Operator::emultipole2 ||
         oper == Operator::emultipole3 || oper == Operator::sphemultipole);
    const bool is_nuc_or_opvop =
        (oper == Operator::nuclear || oper == Operator::erf_nuclear ||
         oper == Operator::erfc_nuclear || oper == Operator::erfx_nuclear ||
         oper == Operator::opVop);

    std::array<double, 3> mp_origin{{0.0, 0.0, 0.0}};
    if (is_multipole) {
        if (!ev.try_get_multipole_origin(mp_origin)) {
            throw std::logic_error(std::string(caller) + ": failed to query multipole origin");
        }
    }

    GpuRshParams rsh{};
    const GaussianCharge* host_charges = nullptr;
    std::size_t host_ncharges = 0;
    if (is_nuc_or_opvop) {
        double full_s = 0.0, erf_s = 0.0, omega_s = 0.0;
        if (!ev.try_get_nuclear_params(full_s, erf_s, omega_s, host_charges, host_ncharges)) {
            throw std::logic_error(std::string(caller) + ": failed to query nuclear parameters");
        }
        rsh = GpuRshParams::from_scales(full_s, erf_s, omega_s);
        if (host_ncharges == 0 || rsh.is_zero()) {
            zero_return();
            return;
        }
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (is_nuc_or_opvop) {
        ws_impl.charge_cache.prepare(host_charges, host_ncharges, stream);
        if (ws_impl.charge_cache.active_ncharges == 0) {
            LIBAOINT_CUDA_CHECK(
                out_is_device
                    ? cudaMemsetAsync(out, 0, total_elems * sizeof(double), stream)
                    : cudaSuccess);
            if (!out_is_device) std::fill_n(out, total_elems, 0.0);
            return;
        }
    }

    const bool same_shells = bra_basis.same_shells(ket_basis);
    auto& bra_cache = ws_impl.one_body_cache_a;
    bra_cache.prepare(
        bra_basis,
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);
    auto& ket_cache = same_shells ? ws_impl.one_body_cache_a : ws_impl.one_body_cache_b;
    if (!same_shells) {
        ket_cache.prepare(
            ket_basis,
            ev.cartesian_shell_normalization(),
            ev.solid_harmonics_ordering(),
            stream);
    }

    constexpr std::size_t kMaxOneBodyDeviceDoubles = 32u * 1024u * 1024u;
    const bool single_pass = out_is_device || (total_elems <= kMaxOneBodyDeviceDoubles);
    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf_bra_base = b_sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base = k_sh2bf[static_cast<std::size_t>(ket_sh_begin)];

    const unsigned int max_coop_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const GpuMathTablesView tables_view = *ws_impl.tables;

    std::vector<OneBodyPairTask> tasks;
    int cur_bra = bra_sh_begin;
    while (cur_bra < bra_sh_end) {
        const int next_bra = next_one_body_bra_chunk_end(
            bra_basis, cur_bra, bra_sh_end, nsets, nbf_sub_ket,
            kMaxOneBodyDeviceDoubles, single_pass);

        const std::size_t chunk_bra_nbf = bra_basis.shell_range_nbf(cur_bra, next_bra);
        const std::size_t chunk_plane_elems = chunk_bra_nbf * nbf_sub_ket;
        const std::size_t chunk_total_elems = nsets * chunk_plane_elems;
        const std::size_t bf_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_bra)];

        tasks.clear();
        for (int i = cur_bra; i < next_bra; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const auto& sa = bra_cache.host_shells[si];
            if (sa.nprims <= 0) continue;
            const int off_i = static_cast<int>(b_sh2bf[si] - bf_chunk_base);
            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                const auto sj = static_cast<std::size_t>(j);
                const auto& sb = ket_cache.host_shells[sj];
                if (sb.nprims <= 0) continue;
                OneBodyPairTask t{};
                t.i = i;
                t.j = j;
                t.row_off = off_i;
                t.col_off = static_cast<int>(k_sh2bf[sj] - bf_ket_base);
                tasks.push_back(t);
            }
        }

        GpuScratchScope chunk_scope(ws_impl.scratch_arena, stream);
        double* d_out_target = nullptr;
        if (out_is_device) {
            d_out_target = out;
            chunk_scope.memset_zero(d_out_target, chunk_total_elems);
        } else {
            d_out_target = chunk_scope.zero<double>(chunk_total_elems);
        }

        if (!tasks.empty()) {
            if (tasks.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                throw std::overflow_error(
                    std::string(caller) + ": shell pair task count exceeds int limit");
            }
            OneBodyPairTask* d_tasks = chunk_scope.upload(tasks.data(), tasks.size());
            const unsigned int grid = static_cast<unsigned int>(
                std::min<std::size_t>(tasks.size(), static_cast<std::size_t>(max_coop_blocks)));
            const int num_tasks = static_cast<int>(tasks.size());

            if (oper == Operator::overlap || oper == Operator::kinetic) {
                one_body_block_ovlp_kin_deriv_kernel<<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, deriv_order, oper == Operator::kinetic,
                    bra_cache.d_shells.data(), bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(), ket_cache.d_prims.data(),
                    prescale, tables_view, nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (is_multipole) {
                const int order =
                    (oper == Operator::emultipole1) ? 1
                  : (oper == Operator::emultipole2) ? 2
                  : (oper == Operator::emultipole3) ? 3 : 4;
                one_body_block_multipole_deriv_kernel<<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, deriv_order, order,
                    oper == Operator::sphemultipole,
                    mp_origin[0], mp_origin[1], mp_origin[2],
                    bra_cache.d_shells.data(), bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(), ket_cache.d_prims.data(),
                    prescale, tables_view, nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (oper == Operator::opVop) {
                one_body_block_nuclear_opvop_deriv_kernel<true><<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, deriv_order, compact_only,
                    bra_cache.d_shells.data(), bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(), ket_cache.d_prims.data(),
                    ws_impl.charge_cache.d_all_charges.data(), host_ncharges,
                    rsh, prescale, tables_view, nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else {
                one_body_block_nuclear_opvop_deriv_kernel<false><<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, deriv_order, compact_only,
                    bra_cache.d_shells.data(), bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(), ket_cache.d_prims.data(),
                    ws_impl.charge_cache.d_all_charges.data(), host_ncharges,
                    rsh, prescale, tables_view, nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        if (!out_is_device) {
            download_one_body_bra_chunk(
                chunk_scope, out, d_out_target, nsets, mat_elems,
                bf_chunk_base - bf_bra_base, nbf_sub_ket,
                chunk_plane_elems, chunk_total_elems, single_pass, stream);
        }

        cur_bra = next_bra;
    }
}

}  // namespace detail

void compute1e_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws)
{
    detail::compute_one_body_block_gpu(
        ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
        out, /*compact_only=*/false, /*out_is_device=*/false, ws,
        "libaoint::gpu::compute1e_block");
}

void compute1e_compact_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws)
{
    detail::compute_one_body_block_gpu(
        ev, bra_sh_begin, bra_sh_end, ket_sh_begin, ket_sh_end,
        out, /*compact_only=*/true, /*out_is_device=*/false, ws,
        "libaoint::gpu::compute1e_compact_block");
}

}  // namespace libaoint::gpu
