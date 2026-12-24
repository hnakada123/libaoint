// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct density-matrix contraction drivers for 1-electron nuclear
// energy gradients (`deriv_order == 1`) and Hessians (`deriv_order == 2`)
// across all 11 one-body operators (`BraKet::x_x`).

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/device_api.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"

#include "ao_transform.cuh"
#include "driver_common.hpp"
#include "one_body_deriv_kernels.cuh"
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

// ---------------------------------------------------------------------------
// Family A-1 CUDA kernels: `overlap` and `kinetic` (`1` thread = `1` pair)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void one_body_ovlp_kin_deriv1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const OneBodyPairTask task = tasks[tid];
    double w0[588];  // max 28 * 21
    double w1[588];
    double ga[3];
    contract_ovlp_kin_deriv1_pair_serial_device(
        task.i, task.j, is_kinetic, shells, prims, d_D, nbf, prescale, tables, w0, w1, ga);

    const double gb[3] = {-ga[0], -ga[1], -ga[2]};
    scatter_1e_grad_pair_atomic_device(
        shells[task.i].atom, shells[task.j].atom, ga, gb, d_grad);
}

__global__ __launch_bounds__(128) void one_body_ovlp_kin_deriv2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const OneBodyPairTask task = tasks[tid];
    double w0[420];  // max 28 * 15
    double w1[420];
    double h6[6];
    contract_ovlp_kin_deriv2_pair_serial_device(
        task.i, task.j, is_kinetic, shells, prims, d_D, nbf, prescale, tables, w0, w1, h6);

    const int aa = shells[task.i].atom;
    const int ab = shells[task.j].atom;
    scatter_1e_hess_same_center_atomic_device(aa, ncoords, h6, d_hess);
    scatter_1e_hess_same_center_atomic_device(ab, ncoords, h6, d_hess);
    if (aa >= 0 && ab >= 0) {
        double h_ab[9];
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const int lo = (i < j) ? i : j;
                const int hi = (i < j) ? j : i;
                h_ab[3 * i + j] = -h6[gpu_tri_index(3, lo, hi)];
            }
        }
        scatter_1e_hess_cross_center_atomic_device(aa, ab, ncoords, h_ab, d_hess);
    }
}

// ---------------------------------------------------------------------------
// Family A-2 CUDA kernels: `emultipole1..3` & `sphemultipole`
// (`1` block = `1` pair, static shared memory `<= 33.6 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_multipole_deriv1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int order,
    bool is_spherical,
    double ox,
    double oy,
    double oz,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_wmom_scratch,
    std::size_t wmom_stride,
    double* __restrict__ d_grad)
{
    __shared__ double s_fast_wmom[kFastMultipoleBufDoubles];
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];
    __shared__ double s_M[3][5][7][11];
    __shared__ double s_red[4][6];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        double* w_mom = (nmom * cart_sz <= kFastMultipoleBufDoubles)
            ? s_fast_wmom
            : (d_wmom_scratch + static_cast<std::size_t>(blockIdx.x) * wmom_stride);

        if (tid == 0) {
            prepare_multipole_weight_cart_serial_device(
                task.i, task.j, order, is_spherical, sa, sb, d_D, nbf, prescale, tables,
                s_w0, s_w1, w_mom);
        }
        __syncthreads();

        const int imax = la + 1;
        const int jmax = lb + 1 + order;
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
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;
        const int total_elems = nmom * cart_sz;

        double my_g[6]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double inv_z = 1.0 / (alpha + beta);
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double x = kGpuPi * inv_z;
                const double pref = (x * std::sqrt(x)) * scale;
                const double sigma = 0.5 * inv_z;
                const double wb_neg = -beta * inv_z;
                const double wa_pos = alpha * inv_z;
                const double two_a = 2.0 * alpha;
                const double two_b = 2.0 * beta;

                if (tid < 3) {
                    const int ax = tid;
                    build_multipole_1d_axis_device(
                        imax, jmax, order, sigma, wb_neg * ab[ax], wa_pos * ab[ax], bo[ax],
                        s_M[ax]);
                }
                __syncthreads();

                for (int idx = tid; idx < total_elems; idx += kOneBodyBlockThreads) {
                    const double w = pref * w_mom[idx];
                    if (w == 0.0) continue;
                    const int m = idx / cart_sz;
                    const int rem = idx % cart_sz;
                    const int ia = rem / nb;
                    const int ib = rem % nb;
                    const GpuMultipoleTriple1e mt = gpu_multipole_triple_1e(m);
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);

                    const double mx0 = s_M[0][mt.kx][ca_c.lx][cb_c.lx];
                    const double my0 = s_M[1][mt.ky][ca_c.ly][cb_c.ly];
                    const double mz0 = s_M[2][mt.kz][ca_c.lz][cb_c.lz];

                    const double mAx = eval_multipole_1d_deriv_device(
                        s_M[0], mt.kx, ca_c.lx, cb_c.lx, 1, 0, two_a, two_b);
                    const double mAy = eval_multipole_1d_deriv_device(
                        s_M[1], mt.ky, ca_c.ly, cb_c.ly, 1, 0, two_a, two_b);
                    const double mAz = eval_multipole_1d_deriv_device(
                        s_M[2], mt.kz, ca_c.lz, cb_c.lz, 1, 0, two_a, two_b);

                    const double mBx = eval_multipole_1d_deriv_device(
                        s_M[0], mt.kx, ca_c.lx, cb_c.lx, 0, 1, two_a, two_b);
                    const double mBy = eval_multipole_1d_deriv_device(
                        s_M[1], mt.ky, ca_c.ly, cb_c.ly, 0, 1, two_a, two_b);
                    const double mBz = eval_multipole_1d_deriv_device(
                        s_M[2], mt.kz, ca_c.lz, cb_c.lz, 0, 1, two_a, two_b);

                    my_g[0] = std::fma(w, mAx * my0 * mz0, my_g[0]);
                    my_g[1] = std::fma(w, mx0 * mAy * mz0, my_g[1]);
                    my_g[2] = std::fma(w, mx0 * my0 * mAz, my_g[2]);
                    my_g[3] = std::fma(w, mBx * my0 * mz0, my_g[3]);
                    my_g[4] = std::fma(w, mx0 * mBy * mz0, my_g[4]);
                    my_g[5] = std::fma(w, mx0 * my0 * mBz, my_g[5]);
                }
                __syncthreads();
            }
        }

        for (int k = 0; k < 6; ++k) {
            const double wsum = warp_reduce_sum_f64(my_g[k]);
            if (lane == 0) s_red[warp_id][k] = wsum;
        }
        __syncthreads();

        if (tid == 0) {
            double ga[3], gb[3];
            for (int ax = 0; ax < 3; ++ax) {
                ga[ax] = s_red[0][ax] + s_red[1][ax] + s_red[2][ax] + s_red[3][ax];
                gb[ax] = s_red[0][3 + ax] + s_red[1][3 + ax] + s_red[2][3 + ax] + s_red[3][3 + ax];
            }
            scatter_1e_grad_pair_atomic_device(sa.atom, sb.atom, ga, gb, d_grad);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_multipole_deriv2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int order,
    bool is_spherical,
    double ox,
    double oy,
    double oz,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_wmom_scratch,
    std::size_t wmom_stride,
    double* __restrict__ d_hess)
{
    __shared__ double s_fast_wmom[kFastMultipoleBufDoubles];
    __shared__ double s_w0[225];
    __shared__ double s_w1[225];
    __shared__ double s_M[3][5][7][11];
    __shared__ double s_red[4][21];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        double* w_mom = (nmom * cart_sz <= kFastMultipoleBufDoubles)
            ? s_fast_wmom
            : (d_wmom_scratch + static_cast<std::size_t>(blockIdx.x) * wmom_stride);

        if (tid == 0) {
            prepare_multipole_weight_cart_serial_device(
                task.i, task.j, order, is_spherical, sa, sb, d_D, nbf, prescale, tables,
                s_w0, s_w1, w_mom);
        }
        __syncthreads();

        const int imax = la + 2;
        const int jmax = lb + 2 + order;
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
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;
        const int total_elems = nmom * cart_sz;

        double my_acc21[21]{};

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double inv_z = 1.0 / (alpha + beta);
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-alpha * beta * inv_z * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double x = kGpuPi * inv_z;
                const double pref = (x * std::sqrt(x)) * scale;
                const double sigma = 0.5 * inv_z;
                const double wb_neg = -beta * inv_z;
                const double wa_pos = alpha * inv_z;
                const double two_a = 2.0 * alpha;
                const double two_b = 2.0 * beta;

                if (tid < 3) {
                    const int ax = tid;
                    build_multipole_1d_axis_device(
                        imax, jmax, order, sigma, wb_neg * ab[ax], wa_pos * ab[ax], bo[ax],
                        s_M[ax]);
                }
                __syncthreads();

                for (int idx = tid; idx < total_elems; idx += kOneBodyBlockThreads) {
                    const double w = pref * w_mom[idx];
                    if (w == 0.0) continue;
                    const int m = idx / cart_sz;
                    const int rem = idx % cart_sz;
                    const int ia = rem / nb;
                    const int ib = rem % nb;
                    const GpuMultipoleTriple1e mt = gpu_multipole_triple_1e(m);
                    const int k_arr[3] = {mt.kx, mt.ky, mt.kz};
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const int ia_arr[3] = {ca_c.lx, ca_c.ly, ca_c.lz};
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const int ib_arr[3] = {cb_c.lx, cb_c.ly, cb_c.lz};

                    int s = 0;
                    for (int c1 = 0; c1 < 6; ++c1) {
                        for (int c2 = c1; c2 < 6; ++c2, ++s) {
                            int da[3] = {0, 0, 0};
                            int db[3] = {0, 0, 0};
                            if (c1 < 3) ++da[c1]; else ++db[c1 - 3];
                            if (c2 < 3) ++da[c2]; else ++db[c2 - 3];
                            const double fx = eval_multipole_1d_deriv_device(
                                s_M[0], k_arr[0], ia_arr[0], ib_arr[0], da[0], db[0], two_a, two_b);
                            const double fy = eval_multipole_1d_deriv_device(
                                s_M[1], k_arr[1], ia_arr[1], ib_arr[1], da[1], db[1], two_a, two_b);
                            const double fz = eval_multipole_1d_deriv_device(
                                s_M[2], k_arr[2], ia_arr[2], ib_arr[2], da[2], db[2], two_a, two_b);
                            my_acc21[s] = std::fma(w, fx * fy * fz, my_acc21[s]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (int s = 0; s < 21; ++s) {
            const double wsum = warp_reduce_sum_f64(my_acc21[s]);
            if (lane == 0) s_red[warp_id][s] = wsum;
        }
        __syncthreads();

        if (tid == 0) {
            double acc21[21];
            for (int s = 0; s < 21; ++s) {
                acc21[s] = s_red[0][s] + s_red[1][s] + s_red[2][s] + s_red[3][s];
            }
            double h_aa[6], h_ab[9], h_bb[6];
            int uv = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j, ++uv) {
                    h_aa[uv] = acc21[gpu_tri_index(6, i, j)];
                    h_bb[uv] = acc21[gpu_tri_index(6, 3 + i, 3 + j)];
                }
            }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    h_ab[3 * i + j] = acc21[gpu_tri_index(6, i, 3 + j)];
                }
            }
            scatter_1e_hess_same_center_atomic_device(sa.atom, ncoords, h_aa, d_hess);
            scatter_1e_hess_same_center_atomic_device(sb.atom, ncoords, h_bb, d_hess);
            scatter_1e_hess_cross_center_atomic_device(sa.atom, sb.atom, ncoords, h_ab, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Family B & C CUDA kernels: specialized `<IsOpVop>` `nuclear` vs `opVop`
// `d1` / `d2` direct contractions.
// Uses warp-cooperative shared-memory charge evaluation (`0 B` per-thread
// Hermite R local-memory spill, static SMEM `<= 40.5 KB < 48 KB`).
// ---------------------------------------------------------------------------
template <bool IsOpVop>
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_opvop_deriv1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const GpuCharge1e* __restrict__ charges,
    const int* __restrict__ charge_atoms,
    std::size_t ncharges,
    const double* __restrict__ d_D,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_grad)
{
    constexpr int kWCartCap = IsOpVop ? (4 * 225) : 441;
    __shared__ union {
        double E_raw[3][588];
        double r_work[1764];  // >= 4*2*220 (L<=9) and >= 2*2*364 (L in 10..11)
    } s_work;
    __shared__ double s_w_cart[kWCartCap];
    __shared__ double s_Phi0[286];
    __shared__ double s_PhiX[3][364];
    __shared__ double s_R_sum[364];
    __shared__ double s_r000[4][13];
    __shared__ double s_pc[4][3];
    __shared__ const double* s_r_res[4];
    __shared__ double s_gc_warp[4][3];
    // Total static SMEM: 31.46 KB (`nuclear`) / 35.05 KB (`opVop`), both << 48 KB.

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const auto& H = *tables.hermite12;
    constexpr int kNComp = IsOpVop ? 4 : 1;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const std::size_t mat_stride = nbf * nbf;

        if (tid == 0) {
            for (int m = 0; m < kNComp; ++m) {
                load_1e_pair_weight_component_device(
                    task.i, task.j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
                    /*antisym_offdiag=*/(IsOpVop && m > 0),
                    d_D + static_cast<std::size_t>(m) * mat_stride,
                    nbf, s_work.E_raw[0]);
                const double* wc = transform_2axis_weight_transpose_serial_device(
                    la, lb,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    prescale, *tables.fused_xform, s_work.E_raw[0], s_work.E_raw[1]);
                double* dst = s_w_cart + m * cart_sz;
                for (int k = 0; k < cart_sz; ++k) dst[k] = wc[k];
            }
        }
        __syncthreads();

        const int X = (la <= lb) ? 0 : 1;
        const int L_0 = la + lb + (IsOpVop ? 2 : 0);
        const int L_ext = L_0 + 1;
        const int nherm_0 = gpu_num_hermite(L_0);
        const int nherm_ext = gpu_num_hermite(L_ext);
        const int stride_t = L_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        double gX_tot[3] = {0.0, 0.0, 0.0};
        double gY_tot[3] = {0.0, 0.0, 0.0};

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
                const double wa_pos = alpha * inv_z;
                const double wb_pos = beta * inv_z;
                const int imax_e = la + (IsOpVop ? 1 : 0) + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (IsOpVop ? 1 : 0) + (X == 1 ? 1 : 0);

                if (tid < 3) {
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[tid], wa_pos * ab[tid], s_work.E_raw[tid]);
                }
                for (int h = tid; h < nherm_0; h += kOneBodyBlockThreads) s_Phi0[h] = 0.0;
                for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                    s_PhiX[0][h] = 0.0;
                    s_PhiX[1][h] = 0.0;
                    s_PhiX[2][h] = 0.0;
                    s_R_sum[h] = 0.0;
                }
                __syncthreads();

                if constexpr (!IsOpVop) {
                    const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                    const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                    const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        const double w = pref * s_w_cart[elem];
                        if (w == 0.0) continue;
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 0, 0, w,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_Phi0);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 1, 0, 0, w,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[0]);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 1, 0, w,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[1]);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 0, 1, w,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[2]);
                    }
                } else {
                    const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                    const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                    const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        const double w4[4] = {
                            pref * s_w_cart[0 * cart_sz + elem],
                            pref * s_w_cart[1 * cart_sz + elem],
                            pref * s_w_cart[2 * cart_sz + elem],
                            pref * s_w_cart[3 * cart_sz + elem],
                        };
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 0, w4,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_Phi0);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 1, 0, 0, w4,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[0]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 1, 0, w4,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[1]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 1, w4,
                            s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                            H, s_PhiX[2]);
                    }
                }
                __syncthreads();

                // `s_work.E_raw` is now dead; repurpose as warp-cooperative Hermite R scratch.
                const int n_warps = (L_ext <= 9) ? 4 : 2;
                const int w_stride = (L_ext <= 9) ? 220 : 364;
                double gC_warp_acc[3] = {0.0, 0.0, 0.0};

                for (std::size_t c0 = 0; c0 < ncharges; c0 += static_cast<std::size_t>(n_warps)) {
                    const std::size_t c_idx = c0 + static_cast<std::size_t>(warp_id);
                    const bool active = (warp_id < n_warps) && (c_idx < ncharges);
                    if (active) {
                        double* w_a = s_work.r_work + (2 * warp_id + 0) * w_stride;
                        double* w_b = s_work.r_work + (2 * warp_id + 1) * w_stride;
                        const double* R = eval_coulomb_1e_charge_r_warp_device(
                            L_ext, lane_id, zeta, wa_pos, wb_pos,
                            sa.center, sb.center, charges[c_idx], rsh, tables,
                            s_r000[warp_id], s_pc[warp_id], w_a, w_b);

                        double g0 = 0.0, g1 = 0.0, g2 = 0.0;
                        for (int h = lane_id; h < nherm_0; h += 32) {
                            const double phi = s_Phi0[h];
                            g0 -= phi * R[H.shift1[0][h]];
                            g1 -= phi * R[H.shift1[1][h]];
                            g2 -= phi * R[H.shift1[2][h]];
                        }
                        g0 = warp_reduce_sum_f64(g0);
                        g1 = warp_reduce_sum_f64(g1);
                        g2 = warp_reduce_sum_f64(g2);

                        if (lane_id == 0) {
                            s_r_res[warp_id] = R;
                            gC_warp_acc[0] += g0;
                            gC_warp_acc[1] += g1;
                            gC_warp_acc[2] += g2;
                            const int ac = charge_atoms[c_idx];
                            if (ac >= 0) {
                                gpu_atomic_add_f64(d_grad + 3 * ac + 0, g0);
                                gpu_atomic_add_f64(d_grad + 3 * ac + 1, g1);
                                gpu_atomic_add_f64(d_grad + 3 * ac + 2, g2);
                            }
                        }
                    }
                    __syncthreads();

                    const int valid_w = static_cast<int>(
                        (ncharges - c0 < static_cast<std::size_t>(n_warps))
                            ? (ncharges - c0)
                            : static_cast<std::size_t>(n_warps));
                    for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                        double acc = s_R_sum[h];
                        for (int w = 0; w < valid_w; ++w) acc += s_r_res[w][h];
                        s_R_sum[h] = acc;
                    }
                    __syncthreads();
                }

                if (lane_id == 0) {
                    s_gc_warp[warp_id][0] = gC_warp_acc[0];
                    s_gc_warp[warp_id][1] = gC_warp_acc[1];
                    s_gc_warp[warp_id][2] = gC_warp_acc[2];
                }
                __syncthreads();

                if (tid == 0) {
                    for (int ax = 0; ax < 3; ++ax) {
                        double gx = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            gx = std::fma(s_PhiX[ax][h], s_R_sum[h], gx);
                        }
                        const double gc_tot = s_gc_warp[0][ax] + s_gc_warp[1][ax] +
                                              s_gc_warp[2][ax] + s_gc_warp[3][ax];
                        gX_tot[ax] += gx;
                        gY_tot[ax] += -(gx + gc_tot);
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            const int atom_x = (X == 0) ? sa.atom : sb.atom;
            const int atom_y = (X == 0) ? sb.atom : sa.atom;
            scatter_1e_grad_pair_atomic_device(atom_x, atom_y, gX_tot, gY_tot, d_grad);
        }
        __syncthreads();
    }
}

template <bool IsOpVop>
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_opvop_deriv2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const GpuCharge1e* __restrict__ charges,
    const int* __restrict__ charge_atoms,
    std::size_t ncharges,
    const double* __restrict__ d_D,
    std::size_t nbf,
    std::size_t ncoords,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_hess)
{
    constexpr int kWCartCap = IsOpVop ? 400 : 225;
    __shared__ double s_E_raw[3][588];
    __shared__ double s_w_cart[kWCartCap];
    __shared__ double s_Phi0[165];
    __shared__ double s_PhiX[3 * 220];  // also reused as 286-double s_phi_xx
    __shared__ double s_R_sum[286];
    __shared__ double s_r_work[1760];   // >= 4*2*220 (L<=9) and >= 2*2*286 (L==10)
    __shared__ double s_r000[4][13];
    __shared__ double s_pc[4][3];
    __shared__ const double* s_r_res[4];
    __shared__ int s_has_r[4];
    __shared__ double s_xyc_warp[4][18];
    __shared__ double s_cusp_warp[4];
    // Total static SMEM: 39.11 KB (`nuclear`) / 40.48 KB (`opVop`), both < 48 KB.

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const auto& H = *tables.hermite12;
    constexpr int kNComp = IsOpVop ? 4 : 1;

    constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const std::size_t mat_stride = nbf * nbf;

        if (tid == 0) {
            for (int m = 0; m < kNComp; ++m) {
                load_1e_pair_weight_component_device(
                    task.i, task.j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
                    /*antisym_offdiag=*/(IsOpVop && m > 0),
                    d_D + static_cast<std::size_t>(m) * mat_stride,
                    nbf, s_E_raw[0]);
                const double* wc = transform_2axis_weight_transpose_serial_device(
                    la, lb,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    prescale, *tables.fused_xform, s_E_raw[0], s_E_raw[1]);
                double* dst = s_w_cart + m * cart_sz;
                for (int k = 0; k < cart_sz; ++k) dst[k] = wc[k];
            }
        }
        __syncthreads();

        const int X = (la <= lb) ? 0 : 1;
        const int L_0 = la + lb + (IsOpVop ? 2 : 0);
        const int L_1 = L_0 + 1;
        const int L_ext = L_0 + 2;
        const int nherm_0 = gpu_num_hermite(L_0);
        const int nherm_1 = gpu_num_hermite(L_1);
        const int nherm_ext = gpu_num_hermite(L_ext);
        const int stride_t = L_ext + 1;

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;

        bool check_opvop_cusp = false;
        bool coin_same_shell = false;
        if constexpr (IsOpVop) {
            check_opvop_cusp = (la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr);
            coin_same_shell = (task.i == task.j);
            if (check_opvop_cusp && !coin_same_shell && sa.nprims == sb.nprims) {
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

        const int atom_x = (X == 0) ? sa.atom : sb.atom;
        const int atom_y = (X == 0) ? sb.atom : sa.atom;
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
                const double wa_pos = alpha * inv_z;
                const double wb_pos = beta * inv_z;
                const int imax_e = la + (IsOpVop ? 1 : 0) + (X == 0 ? 2 : 0);
                const int jmax_e = lb + (IsOpVop ? 1 : 0) + (X == 1 ? 2 : 0);

                if (tid < 3) {
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[tid], wa_pos * ab[tid], s_E_raw[tid]);
                }
                for (int h = tid; h < nherm_0; h += kOneBodyBlockThreads) s_Phi0[h] = 0.0;
                for (int h = tid; h < nherm_1; h += kOneBodyBlockThreads) {
                    s_PhiX[0 * 220 + h] = 0.0;
                    s_PhiX[1 * 220 + h] = 0.0;
                    s_PhiX[2 * 220 + h] = 0.0;
                }
                for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                    s_R_sum[h] = 0.0;
                }
                __syncthreads();

                if constexpr (!IsOpVop) {
                    const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                    const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                    const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        const double w = pref * s_w_cart[elem];
                        if (w == 0.0) continue;
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_Phi0);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 1, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 0 * 220);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 1, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 1 * 220);
                        accumulate_hermite_phi_elem_device<true>(
                            ca_c, cb_c, 0, 0, 1, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 2 * 220);
                    }
                } else {
                    const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                    const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                    const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                        lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        const double w4[4] = {
                            pref * s_w_cart[0 * cart_sz + elem],
                            pref * s_w_cart[1 * cart_sz + elem],
                            pref * s_w_cart[2 * cart_sz + elem],
                            pref * s_w_cart[3 * cart_sz + elem],
                        };
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 0, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_Phi0);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 1, 0, 0, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 0 * 220);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 1, 0, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 1 * 220);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 1, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 2 * 220);
                    }
                }
                __syncthreads();

                double c_xc_diag = 0.0, c_xx_diag = 0.0, c_tau = 0.0;
                if constexpr (IsOpVop) {
                    if (check_opvop_cusp) {
                        eval_opvop_d2_cusp_prim_terms_device(
                            X, coin_same_shell, alpha, beta, inv_z, pref,
                            c_xc_diag, c_xx_diag, c_tau);
                    }
                }

                const int n_warps = (L_ext <= 9) ? 4 : 2;
                const int w_stride = (L_ext <= 9) ? 220 : 286;
                double hXC_w[9]{};
                double hYC_w[9]{};
                double cusp_xx_w = 0.0;

                for (std::size_t c0 = 0; c0 < ncharges; c0 += static_cast<std::size_t>(n_warps)) {
                    const std::size_t c_idx = c0 + static_cast<std::size_t>(warp_id);
                    const bool active = (warp_id < n_warps) && (c_idx < ncharges);
                    if (active) {
                        const GpuCharge1e ch = charges[c_idx];
                        bool is_cusp_charge = false;
                        if constexpr (IsOpVop) {
                            is_cusp_charge =
                                check_opvop_cusp && (ch.is_gauss == 0u) &&
                                ch.center[0] == sa.center[0] &&
                                ch.center[1] == sa.center[1] &&
                                ch.center[2] == sa.center[2];
                        }

                        if (is_cusp_charge) {
                            if (lane_id == 0) {
                                s_has_r[warp_id] = 0;
                                double hCC[6]{};
                                double hXC[9]{};
                                double hYC[9]{};
                                const double z_eff = rsh.full_scale * (-ch.mq);
                                const double xc_d = z_eff * c_xc_diag;
                                const double tau = z_eff * c_tau;
                                cusp_xx_w += s_w_cart[0] * (z_eff * c_xx_diag);

                                hXC[0] = s_w_cart[0] * xc_d;
                                hXC[4] = s_w_cart[0] * xc_d;
                                hXC[8] = s_w_cart[0] * xc_d;
                                hXC[1] = s_w_cart[3] * tau;
                                hXC[3] = -s_w_cart[3] * tau;
                                hXC[5] = s_w_cart[1] * tau;
                                hXC[7] = -s_w_cart[1] * tau;
                                hXC[6] = s_w_cart[2] * tau;
                                hXC[2] = -s_w_cart[2] * tau;

                                for (int k = 0; k < 9; ++k) {
                                    hYC[k] = -hXC[k];
                                    hXC_w[k] += hXC[k];
                                    hYC_w[k] += hYC[k];
                                }
                                const int ac = charge_atoms[c_idx];
                                if (ac >= 0) {
                                    scatter_1e_hess_same_center_atomic_device(ac, ncoords, hCC, d_hess);
                                    scatter_1e_hess_cross_center_atomic_device(atom_x, ac, ncoords, hXC, d_hess);
                                    scatter_1e_hess_cross_center_atomic_device(atom_y, ac, ncoords, hYC, d_hess);
                                }
                            }
                        } else {
                            double* w_a = s_r_work + (2 * warp_id + 0) * w_stride;
                            double* w_b = s_r_work + (2 * warp_id + 1) * w_stride;
                            const double* R = eval_coulomb_1e_charge_r_warp_device(
                                L_ext, lane_id, zeta, wa_pos, wb_pos,
                                sa.center, sb.center, ch, rsh, tables,
                                s_r000[warp_id], s_pc[warp_id], w_a, w_b);

                            double hCC[6]{};
                            for (int h = lane_id; h < nherm_0; h += 32) {
                                const double phi = s_Phi0[h];
                                for (int uv = 0; uv < 6; ++uv) {
                                    hCC[uv] = std::fma(phi, R[H.shift2[uv][h]], hCC[uv]);
                                }
                            }
                            for (int uv = 0; uv < 6; ++uv) {
                                hCC[uv] = warp_reduce_sum_f64(hCC[uv]);
                            }

                            double hXC[9]{};
                            for (int h = lane_id; h < nherm_1; h += 32) {
                                const double r0 = R[H.shift1[0][h]];
                                const double r1 = R[H.shift1[1][h]];
                                const double r2 = R[H.shift1[2][h]];
                                for (int i = 0; i < 3; ++i) {
                                    const double px_v = s_PhiX[i * 220 + h];
                                    hXC[3 * i + 0] -= px_v * r0;
                                    hXC[3 * i + 1] -= px_v * r1;
                                    hXC[3 * i + 2] -= px_v * r2;
                                }
                            }
                            for (int k = 0; k < 9; ++k) {
                                hXC[k] = warp_reduce_sum_f64(hXC[k]);
                            }

                            if (lane_id == 0) {
                                s_r_res[warp_id] = R;
                                s_has_r[warp_id] = 1;
                                double hYC[9]{};
                                for (int i = 0; i < 3; ++i) {
                                    for (int j = 0; j < 3; ++j) {
                                        const int lo = (i < j) ? i : j;
                                        const int hi = (i < j) ? j : i;
                                        const int k = 3 * i + j;
                                        hYC[k] = -hXC[k] - hCC[gpu_tri_index(3, lo, hi)];
                                        hXC_w[k] += hXC[k];
                                        hYC_w[k] += hYC[k];
                                    }
                                }
                                const int ac = charge_atoms[c_idx];
                                if (ac >= 0) {
                                    scatter_1e_hess_same_center_atomic_device(ac, ncoords, hCC, d_hess);
                                    scatter_1e_hess_cross_center_atomic_device(atom_x, ac, ncoords, hXC, d_hess);
                                    scatter_1e_hess_cross_center_atomic_device(atom_y, ac, ncoords, hYC, d_hess);
                                }
                            }
                        }
                    } else if (lane_id == 0) {
                        s_has_r[warp_id] = 0;
                    }
                    __syncthreads();

                    const int valid_w = static_cast<int>(
                        (ncharges - c0 < static_cast<std::size_t>(n_warps))
                            ? (ncharges - c0)
                            : static_cast<std::size_t>(n_warps));
                    for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                        double acc = s_R_sum[h];
                        for (int w = 0; w < valid_w; ++w) {
                            if (s_has_r[w] != 0) acc += s_r_res[w][h];
                        }
                        s_R_sum[h] = acc;
                    }
                    __syncthreads();
                }

                if (lane_id == 0) {
                    for (int k = 0; k < 9; ++k) {
                        s_xyc_warp[warp_id][k] = hXC_w[k];
                        s_xyc_warp[warp_id][9 + k] = hYC_w[k];
                    }
                    s_cusp_warp[warp_id] = cusp_xx_w;
                }
                __syncthreads();

                // Build the 6 `PhiXX[uv]` sets sequentially in `s_PhiX` (660 doubles >= nherm_ext <= 286)
                double hXX_pair[6]{};
                if (tid == 0) {
                    const double cusp_tot =
                        s_cusp_warp[0] + s_cusp_warp[1] + s_cusp_warp[2] + s_cusp_warp[3];
                    hXX_pair[0] = cusp_tot;
                    hXX_pair[3] = cusp_tot;
                    hXX_pair[5] = cusp_tot;
                }
                for (int uv = 0; uv < 6; ++uv) {
                    double* s_phi_xx = s_PhiX;
                    for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                        s_phi_xx[h] = 0.0;
                    }
                    __syncthreads();

                    if constexpr (!IsOpVop) {
                        const GpuNuclearDerivAxis1e px = make_nuclear_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuNuclearDerivAxis1e py = make_nuclear_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuNuclearDerivAxis1e pz = make_nuclear_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            const double w = pref * s_w_cart[elem];
                            if (w == 0.0) continue;
                            const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                            const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                            accumulate_hermite_phi_elem_device<true>(
                                ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_phi_xx);
                        }
                    } else {
                        const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                        const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                        const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                            lb, X, 2, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            const double w4[4] = {
                                pref * s_w_cart[0 * cart_sz + elem],
                                pref * s_w_cart[1 * cart_sz + elem],
                                pref * s_w_cart[2 * cart_sz + elem],
                                pref * s_w_cart[3 * cart_sz + elem],
                            };
                            const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                            const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                            accumulate_opvop_hermite_phi_elem_device(
                                ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w4,
                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_phi_xx);
                        }
                    }
                    __syncthreads();

                    if (tid == 0) {
                        double s = hXX_pair[uv];
                        for (int h = 0; h < nherm_ext; ++h) {
                            s = std::fma(s_phi_xx[h], s_R_sum[h], s);
                        }
                        hXX_pair[uv] = s;
                        hXX_tot[uv] += s;
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    double hXY_pair[9];
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            const int k = 3 * i + j;
                            const double xc_tot = s_xyc_warp[0][k] + s_xyc_warp[1][k] +
                                                  s_xyc_warp[2][k] + s_xyc_warp[3][k];
                            hXY_pair[k] = -hXX_pair[gpu_tri_index(3, lo, hi)] - xc_tot;
                            hXY_tot[k] += hXY_pair[k];
                        }
                    }
                    int uv = 0;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j, ++uv) {
                            const int k = 3 * i + j;
                            const double yc_tot =
                                s_xyc_warp[0][9 + k] + s_xyc_warp[1][9 + k] +
                                s_xyc_warp[2][9 + k] + s_xyc_warp[3][9 + k];
                            hYY_tot[uv] += -hXY_pair[3 * j + i] - yc_tot;
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            scatter_1e_hess_same_center_atomic_device(atom_x, ncoords, hXX_tot, d_hess);
            scatter_1e_hess_same_center_atomic_device(atom_y, ncoords, hYY_tot, d_hess);
            scatter_1e_hess_cross_center_atomic_device(atom_x, atom_y, ncoords, hXY_tot, d_hess);
        }
        __syncthreads();
    }
}

void contract_1body_deriv_common(
    int required_deriv,
    bool io_is_device,
    const char* caller,
    const Evaluator& ev,
    const double* D,
    double* out_buf,
    Workspace& ws,
    const int* charge_atoms)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    if (ev.braket() != BraKet::x_x) {
        throw std::logic_error(std::string(caller) + ": requires BraKet::x_x");
    }
    if (ev.deriv_order() != required_deriv) {
        throw std::logic_error(
            std::string(caller) + ": Evaluator deriv_order does not match contraction order");
    }
    const Operator oper = ev.oper();
    const std::size_t ncomp = one_body_base_ncomp(oper);
    if (ncomp == 0u) {
        throw std::logic_error(std::string(caller) + ": unsupported 1-electron operator");
    }

    const BasisContext& basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (!basis.same_shells(ket_basis) || basis.shell2atom() != ket_basis.shell2atom()) {
        throw std::invalid_argument(
            std::string(caller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }

    const int natoms = basis.natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    const std::size_t out_len =
        (required_deriv == 1)
            ? ncoords
            : checked_mul_size(ncoords, ncoords, caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t nbf2 = checked_mul_size(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_size(ncomp, nbf2, caller);

    // Validate `charge_atoms` even when `natoms == 0` or `nbf == 0`
    const bool is_nuc_or_opvop =
        (oper == Operator::nuclear || oper == Operator::erf_nuclear ||
         oper == Operator::erfc_nuclear || oper == Operator::erfx_nuclear ||
         oper == Operator::opVop);
    double nuc_full = 0.0, nuc_erf = 0.0, nuc_omega = 0.0;
    const GaussianCharge* raw_charges = nullptr;
    std::size_t ncharges = 0;
    if (is_nuc_or_opvop) {
        if (!ev.try_get_nuclear_params(nuc_full, nuc_erf, nuc_omega, raw_charges, ncharges)) {
            throw std::logic_error(std::string(caller) + ": failed to query nuclear parameters");
        }
        if (charge_atoms == nullptr) {
            if (ncharges != 0u && ncharges != static_cast<std::size_t>(std::max(0, natoms))) {
                throw std::invalid_argument(
                    std::string(caller) +
                    ": charge_atoms must be provided explicitly when ncharges != natoms");
            }
        } else {
            for (std::size_t c = 0; c < ncharges; ++c) {
                if (charge_atoms[c] >= natoms) {
                    throw std::invalid_argument(
                        std::string(caller) + ": charge_atoms entry out of range [0, natoms)");
                }
            }
        }
    } else if (charge_atoms != nullptr) {
        throw std::invalid_argument(
            std::string(caller) + ": charge_atoms must be null for charge-independent operators");
    }

    if (out_len > 0 && out_buf == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null output buffer");
    }
    if (d_elems > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
    }
    if (out_len > 0 && d_elems > 0 && buffers_overlap(D, d_elems, out_buf, out_len)) {
        throw std::invalid_argument(std::string(caller) + ": D and output buffers must not overlap");
    }
    if (!io_is_device) {
        validate_host_finite(D, d_elems, "D", caller);
    }
    if (out_len > 0) {
        if (io_is_device) {
            ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(out_buf, 0, out_len * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(out_buf, out_len, 0.0);
        }
    }
    if (out_len == 0 || d_elems == 0) return;

    // Validate angular momentum limits (matching CPU `one_electron.cpp`)
    const int max_l_basis = basis.max_l();
    const int l_cap =
        (oper == Operator::opVop) ? (LIBAOINT_MAX_AM - 1 - required_deriv)
                                  : (LIBAOINT_MAX_AM - required_deriv);
    if (oper != Operator::overlap && oper != Operator::kinetic) {
        if (max_l_basis > l_cap) {
            throw lmax_exceeded(
                caller,
                static_cast<std::size_t>(std::max(0, l_cap + 1)),
                static_cast<std::size_t>(max_l_basis));
        }
    } else if (max_l_basis > LIBAOINT_MAX_AM) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM + 1),
            static_cast<std::size_t>(max_l_basis));
    }

    const double prescale = ev.prescaled_by();
    if (ev.is_zero_operator() || !(std::abs(prescale) > 0.0)) return;

    GpuRshParams rsh{};
    if (is_nuc_or_opvop) {
        rsh = GpuRshParams::from_scales(nuc_full, nuc_erf, nuc_omega);
        if (ncharges == 0 || rsh.is_zero()) return;
    }

    std::array<double, 3> mp_origin{{0.0, 0.0, 0.0}};
    const bool is_multipole =
        (oper == Operator::emultipole1 || oper == Operator::emultipole2 ||
         oper == Operator::emultipole3 || oper == Operator::sphemultipole);
    if (is_multipole) {
        (void)ev.try_get_multipole_origin(mp_origin);
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& cache = ws_impl.one_body_cache_a;
    cache.prepare(
        basis,
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    const int nsh = cache.nshells;
    std::vector<OneBodyPairTask> tasks;
    tasks.reserve(static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2u);
    int max_cart_sz = 0;

    for (int i = 0; i < nsh; ++i) {
        const auto& sa = cache.host_shells[static_cast<std::size_t>(i)];
        if (sa.nprims <= 0) continue;
        for (int j = 0; j <= i; ++j) {
            const auto& sb = cache.host_shells[static_cast<std::size_t>(j)];
            if (sb.nprims <= 0) continue;

            if (oper == Operator::overlap || oper == Operator::kinetic) {
                if (sa.atom == sb.atom) continue;
                if (std::min(sa.l, sb.l) > l_cap) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(std::max(0, l_cap + 1)),
                        static_cast<std::size_t>(std::min(sa.l, sb.l)));
                }
            } else if (is_multipole && sa.atom < 0 && sb.atom < 0) {
                continue;
            }

            OneBodyPairTask t{};
            t.i = i;
            t.j = j;
            tasks.push_back(t);
            max_cart_sz = std::max(max_cart_sz, gpu_ncart(sa.l) * gpu_ncart(sb.l));
        }
    }

    if (tasks.empty()) return;

    std::vector<int> active_charge_atoms;
    if (is_nuc_or_opvop) {
        ws_impl.charge_cache.prepare(raw_charges, ncharges, stream);
        if (ws_impl.charge_cache.active_ncharges == 0) return;

        active_charge_atoms.reserve(ws_impl.charge_cache.active_ncharges);
        bool any_active_mapped = false;
        for (int i = 0; i < nsh; ++i) {
            if (cache.host_shells[static_cast<std::size_t>(i)].atom >= 0) {
                any_active_mapped = true;
                break;
            }
        }
        for (std::size_t c = 0; c < ncharges; ++c) {
            if (raw_charges[c].charge == 0.0) continue;
            const int ac = (charge_atoms != nullptr) ? charge_atoms[c] : static_cast<int>(c);
            if (ac >= 0) any_active_mapped = true;
            active_charge_atoms.push_back(ac);
        }
        if (!any_active_mapped) return;
    }

    GpuScratchScope scope(ws_impl.scratch_arena, stream);
    int* d_charge_atoms = is_nuc_or_opvop
        ? scope.upload(active_charge_atoms.data(), active_charge_atoms.size())
        : nullptr;
    OneBodyPairTask* d_tasks = scope.upload(tasks.data(), tasks.size());
    const double* d_D = io_is_device ? D : scope.upload(D, d_elems);
    double* d_out = io_is_device ? out_buf : scope.zero<double>(out_len);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const int num_tasks = static_cast<int>(tasks.size());

    if (required_deriv == 1) {
        if (oper == Operator::overlap || oper == Operator::kinetic) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((tasks.size() + kThreads - 1u) / kThreads);
            one_body_ovlp_kin_deriv1_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks, num_tasks, oper == Operator::kinetic,
                cache.d_shells.data(), cache.d_prims.data(),
                d_D, nbf, prescale, tables_view, d_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else if (is_multipole) {
            const int order =
                (oper == Operator::emultipole1) ? 1
              : (oper == Operator::emultipole2) ? 2
              : (oper == Operator::emultipole3) ? 3 : 4;
            const int nmom = gpu_num_multipoles(order);
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            std::size_t wmom_stride = 0;
            double* d_wmom = nullptr;
            if (nmom * max_cart_sz > kFastMultipoleBufDoubles) {
                wmom_stride = static_cast<std::size_t>(nmom * max_cart_sz);
                d_wmom = scope.alloc<double>(grid * wmom_stride);
            }
            one_body_multipole_deriv1_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                d_tasks, num_tasks, order, oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                cache.d_shells.data(), cache.d_prims.data(),
                d_D, nbf, prescale, tables_view, d_wmom, wmom_stride, d_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            if (oper == Operator::opVop) {
                one_body_nuclear_opvop_deriv1_kernel<true><<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    d_D, nbf, rsh, prescale, tables_view, d_out);
            } else {
                one_body_nuclear_opvop_deriv1_kernel<false><<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    d_D, nbf, rsh, prescale, tables_view, d_out);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    } else {
        if (oper == Operator::overlap || oper == Operator::kinetic) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((tasks.size() + kThreads - 1u) / kThreads);
            one_body_ovlp_kin_deriv2_kernel<<<grid, kThreads, 0, stream>>>(
                d_tasks, num_tasks, oper == Operator::kinetic,
                cache.d_shells.data(), cache.d_prims.data(),
                d_D, nbf, ncoords, prescale, tables_view, d_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else if (is_multipole) {
            const int order =
                (oper == Operator::emultipole1) ? 1
              : (oper == Operator::emultipole2) ? 2
              : (oper == Operator::emultipole3) ? 3 : 4;
            const int nmom = gpu_num_multipoles(order);
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            std::size_t wmom_stride = 0;
            double* d_wmom = nullptr;
            if (nmom * max_cart_sz > kFastMultipoleBufDoubles) {
                wmom_stride = static_cast<std::size_t>(nmom * max_cart_sz);
                d_wmom = scope.alloc<double>(grid * wmom_stride);
            }
            one_body_multipole_deriv2_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                d_tasks, num_tasks, order, oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                cache.d_shells.data(), cache.d_prims.data(),
                d_D, nbf, ncoords, prescale, tables_view, d_wmom, wmom_stride, d_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            if (oper == Operator::opVop) {
                one_body_nuclear_opvop_deriv2_kernel<true><<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    d_D, nbf, ncoords, rsh, prescale, tables_view, d_out);
            } else {
                one_body_nuclear_opvop_deriv2_kernel<false><<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    d_D, nbf, ncoords, rsh, prescale, tables_view, d_out);
            }
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (!io_is_device) {
        scope.copy_d2h(out_buf, d_out, out_len);
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace

}  // namespace detail

void contract_1body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_common(
        1, /*io_is_device=*/false, "libaoint::gpu::contract_1body_deriv1",
        ev, D, grad_out, ws, charge_atoms);
}

void contract_1body_deriv2(
    const Evaluator& ev,
    const double* D,
    double* hess_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_common(
        2, /*io_is_device=*/false, "libaoint::gpu::contract_1body_deriv2",
        ev, D, hess_out, ws, charge_atoms);
}

void contract_1body_deriv1_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_grad_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_common(
        1, /*io_is_device=*/true, "libaoint::gpu::contract_1body_deriv1_device",
        ev, d_D, d_grad_out, ws, charge_atoms);
}

void contract_1body_deriv2_device(
    const Evaluator& ev,
    const double* d_D,
    double* d_hess_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_common(
        2, /*io_is_device=*/true, "libaoint::gpu::contract_1body_deriv2_device",
        ev, d_D, d_hess_out, ws, charge_atoms);
}

}  // namespace libaoint::gpu
