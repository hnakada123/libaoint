// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct density-matrix contraction drivers for 1-electron nuclear
// energy gradients (`deriv_order == 1`) and Hessians (`deriv_order == 2`)
// across all 11 one-body operators (`BraKet::x_x`).

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/evaluator.h"

#include "libaoint/config.h"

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

std::size_t checked_mul_1e_deriv(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

std::size_t one_body_base_ncomp(Operator oper)
{
    switch (oper) {
    case Operator::overlap:
    case Operator::kinetic:
    case Operator::nuclear:
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
    case Operator::erfx_nuclear:
        return 1u;
    case Operator::emultipole1:
    case Operator::opVop:
        return 4u;
    case Operator::emultipole2:
        return 10u;
    case Operator::emultipole3:
        return 20u;
    case Operator::sphemultipole:
        return 25u;
    default:
        return 0u;
    }
}

// ---------------------------------------------------------------------------
// Family A-1 CUDA kernels: `overlap` and `kinetic` (`1` thread = `1` pair)
// ---------------------------------------------------------------------------
__global__ void one_body_ovlp_kin_deriv1_kernel(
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

__global__ void one_body_ovlp_kin_deriv2_kernel(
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
// (`1` block = `1` pair, static shared memory `<= 25 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ void one_body_multipole_deriv1_kernel(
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
    __shared__ double s_fast_wmom[kFastMultipoleBufDoubles];  // 17.5 KB
    __shared__ double s_w0[441];
    __shared__ double s_w1[441];

    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        if (threadIdx.x == 0) {
            const OneBodyPairTask task = tasks[t_idx];
            const GpuOneBodyShell sa = shells[task.i];
            const GpuOneBodyShell sb = shells[task.j];
            const int cart_sz = gpu_ncart(sa.l) * gpu_ncart(sb.l);
            double* w_mom = (nmom * cart_sz <= kFastMultipoleBufDoubles)
                ? s_fast_wmom
                : (d_wmom_scratch + static_cast<std::size_t>(blockIdx.x) * wmom_stride);
            double ga[3], gb[3];
            contract_multipole_deriv1_pair_serial_device(
                task.i, task.j, order, is_spherical, origin, shells, prims,
                d_D, nbf, prescale, tables, s_w0, s_w1, w_mom, ga, gb);
            scatter_1e_grad_pair_atomic_device(sa.atom, sb.atom, ga, gb, d_grad);
        }
        __syncthreads();
    }
}

__global__ void one_body_multipole_deriv2_kernel(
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
    __shared__ double s_fast_wmom[kFastMultipoleBufDoubles];  // 17.5 KB
    __shared__ double s_w0[225];
    __shared__ double s_w1[225];

    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        if (threadIdx.x == 0) {
            const OneBodyPairTask task = tasks[t_idx];
            const GpuOneBodyShell sa = shells[task.i];
            const GpuOneBodyShell sb = shells[task.j];
            const int cart_sz = gpu_ncart(sa.l) * gpu_ncart(sb.l);
            double* w_mom = (nmom * cart_sz <= kFastMultipoleBufDoubles)
                ? s_fast_wmom
                : (d_wmom_scratch + static_cast<std::size_t>(blockIdx.x) * wmom_stride);
            double h_aa[6], h_ab[9], h_bb[6];
            contract_multipole_deriv2_pair_serial_device(
                task.i, task.j, order, is_spherical, origin, shells, prims,
                d_D, nbf, prescale, tables, s_w0, s_w1, w_mom, h_aa, h_ab, h_bb);
            scatter_1e_hess_same_center_atomic_device(sa.atom, ncoords, h_aa, d_hess);
            scatter_1e_hess_same_center_atomic_device(sb.atom, ncoords, h_bb, d_hess);
            scatter_1e_hess_cross_center_atomic_device(sa.atom, sb.atom, ncoords, h_ab, d_hess);
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Family B & C CUDA kernels: `nuclear`-family & `opVop` `d1` / `d2`
// (`1` block = `1` canonical shell pair, `128` threads cooperatively reduce
//  across arbitrary `ncharges` in `O(1)` shared memory `<= 40.5 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ void one_body_nuclear_opvop_deriv1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_opvop,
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
    __shared__ double s_E_raw[3][588];    // 13.78 KB (also aliased as w_tmp0/1 during init)
    __shared__ double s_w_cart[4 * 225];  // 7.03 KB
    __shared__ double s_Phi0[286];        // 2.23 KB
    __shared__ double s_PhiX[3][364];     // 8.53 KB
    __shared__ double s_R_warp[4][364];   // 11.38 KB
    __shared__ double s_gc_warp[3][4];    // 96 B
    // Total static shared memory = 43.04 KB (< 48 KB Pascal sm_61 limit).

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const auto& H = *tables.hermite12;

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
        const int ncomp = is_opvop ? 4 : 1;
        const std::size_t mat_stride = nbf * nbf;

        if (tid == 0) {
            for (int m = 0; m < ncomp; ++m) {
                load_1e_pair_weight_component_device(
                    task.i, task.j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
                    /*antisym_offdiag=*/(is_opvop && m > 0),
                    d_D + static_cast<std::size_t>(m) * mat_stride,
                    nbf, s_E_raw[0]);
                const double* wc = transform_1e_weight_transpose_serial_device(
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
        const int L_0 = la + lb + (is_opvop ? 2 : 0);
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
                const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? 1 : 0);

                if (tid < 3) {
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[tid], wa_pos * ab[tid], s_E_raw[tid]);
                }
                for (int h = tid; h < nherm_0; h += kOneBodyBlockThreads) s_Phi0[h] = 0.0;
                for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                    s_PhiX[0][h] = 0.0;
                    s_PhiX[1][h] = 0.0;
                    s_PhiX[2][h] = 0.0;
                }
                __syncthreads();

                if (!is_opvop) {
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
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_Phi0);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 1, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[0]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 1, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[1]);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 1, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[2]);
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
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_Phi0);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 1, 0, 0, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[0]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 1, 0, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[1]);
                        accumulate_opvop_hermite_phi_elem_device(
                            ca_c, cb_c, 0, 0, 1, w4,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX[2]);
                    }
                }
                __syncthreads();

                double r_acc[364];
                for (int h = 0; h < nherm_ext; ++h) r_acc[h] = 0.0;
                double r_a[364], r_b[364];
                double gC_thread[3] = {0.0, 0.0, 0.0};

                for (std::size_t c = static_cast<std::size_t>(tid);
                     c < ncharges;
                     c += static_cast<std::size_t>(kOneBodyBlockThreads)) {
                    const GpuCharge1e ch = charges[c];
                    const double* R = eval_coulomb_1e_charge_r_device(
                        L_ext, zeta, wa_pos, wb_pos,
                        sa.center, sb.center, ch.center,
                        ch.mq, ch.zeta, ch.is_gauss != 0u,
                        rsh, tables, r_a, r_b);
                    for (int h = 0; h < nherm_ext; ++h) r_acc[h] += R[h];

                    double gC[3] = {0.0, 0.0, 0.0};
                    for (int h = 0; h < nherm_0; ++h) {
                        const double phi = s_Phi0[h];
                        gC[0] -= phi * R[H.shift1[0][h]];
                        gC[1] -= phi * R[H.shift1[1][h]];
                        gC[2] -= phi * R[H.shift1[2][h]];
                    }
                    gC_thread[0] += gC[0];
                    gC_thread[1] += gC[1];
                    gC_thread[2] += gC[2];

                    const int ac = charge_atoms[c];
                    if (ac >= 0) {
                        for (int ax = 0; ax < 3; ++ax) {
                            gpu_atomic_add_f64(d_grad + 3 * ac + ax, gC[ax]);
                        }
                    }
                }

                for (int h = 0; h < nherm_ext; ++h) {
                    const double v = warp_reduce_sum_f64(r_acc[h]);
                    if (lane_id == 0) s_R_warp[warp_id][h] = v;
                }
                for (int ax = 0; ax < 3; ++ax) {
                    const double v = warp_reduce_sum_f64(gC_thread[ax]);
                    if (lane_id == 0) s_gc_warp[ax][warp_id] = v;
                }
                __syncthreads();

                if (tid == 0) {
                    for (int ax = 0; ax < 3; ++ax) {
                        double gx = 0.0;
                        for (int h = 0; h < nherm_ext; ++h) {
                            const double r_tot = s_R_warp[0][h] + s_R_warp[1][h] +
                                                 s_R_warp[2][h] + s_R_warp[3][h];
                            gx = std::fma(s_PhiX[ax][h], r_tot, gx);
                        }
                        const double gc_tot = s_gc_warp[ax][0] + s_gc_warp[ax][1] +
                                              s_gc_warp[ax][2] + s_gc_warp[ax][3];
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

__global__ void one_body_nuclear_opvop_deriv2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_opvop,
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
    __shared__ double s_E_raw[3][588];    // 13.78 KB (also aliased as PhiXX / init scratch)
    __shared__ double s_w_cart[400];      // 3.13 KB (max(4*100 for opVop l<=3, 225 for nuclear l<=4))
    __shared__ double s_Phi0[165];        // 1.29 KB
    __shared__ double s_PhiX[3 * 220];    // 5.16 KB (also reused as 286-double s_phi_xx)
    __shared__ double s_R_warp[4][286];   // 8.94 KB
    __shared__ double s_xyc_warp[18][4];  // 576 B
    // Total static shared memory = 32.86 KB (<< 48 KB Pascal sm_61 limit).

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const auto& H = *tables.hermite12;

    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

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
        const int ncomp = is_opvop ? 4 : 1;
        const std::size_t mat_stride = nbf * nbf;

        if (tid == 0) {
            for (int m = 0; m < ncomp; ++m) {
                load_1e_pair_weight_component_device(
                    task.i, task.j, sa.bf_offset, sa.dim_out, sb.bf_offset, sb.dim_out,
                    /*antisym_offdiag=*/(is_opvop && m > 0),
                    d_D + static_cast<std::size_t>(m) * mat_stride,
                    nbf, s_E_raw[0]);
                const double* wc = transform_1e_weight_transpose_serial_device(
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
        const int L_0 = la + lb + (is_opvop ? 2 : 0);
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

        const bool check_opvop_cusp =
            is_opvop && la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr;
        bool coin_same_shell = (task.i == task.j);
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
                const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? 2 : 0);
                const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? 2 : 0);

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
                __syncthreads();

                if (!is_opvop) {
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
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_Phi0);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 1, 0, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 0 * 220);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 1, 0, w,
                            s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, H, s_PhiX + 1 * 220);
                        accumulate_nuclear_hermite_phi_elem_device(
                            lb, ca_c, cb_c, 0, 0, 1, w,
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

                double r_acc[286];
                for (int h = 0; h < nherm_ext; ++h) r_acc[h] = 0.0;
                double r_a[286], r_b[286];
                double hXC_th[9]{};
                double hYC_th[9]{};
                double cusp_xx_th = 0.0;

                const double alpha_X = (X == 0) ? alpha : beta;
                const double alpha_Y = (X == 0) ? beta : alpha;
                const double mu = alpha * beta * inv_z;
                const double c_xc_diag =
                    coin_same_shell ? 0.0 : (4.0 / 3.0) * pref * mu * (alpha_Y - alpha_X);
                const double c_xx_diag =
                    (8.0 / 3.0) * pref * mu * alpha_X * (alpha_X + 5.0 * alpha_Y) * inv_z;
                const double c_tau =
                    ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * pref * alpha * beta;

                for (std::size_t c = static_cast<std::size_t>(tid);
                     c < ncharges;
                     c += static_cast<std::size_t>(kOneBodyBlockThreads)) {
                    const GpuCharge1e ch = charges[c];
                    const bool is_cusp_charge =
                        check_opvop_cusp && (ch.is_gauss == 0u) &&
                        ch.center[0] == sa.center[0] &&
                        ch.center[1] == sa.center[1] &&
                        ch.center[2] == sa.center[2];

                    double hCC[6]{};
                    double hXC[9]{};
                    double hYC[9]{};

                    if (is_cusp_charge) {
                        const double z_eff = rsh.full_scale * (-ch.mq);
                        const double xc_d = z_eff * c_xc_diag;
                        const double tau = z_eff * c_tau;
                        cusp_xx_th += s_w_cart[0] * (z_eff * c_xx_diag);

                        hXC[0] = s_w_cart[0] * xc_d;
                        hXC[4] = s_w_cart[0] * xc_d;
                        hXC[8] = s_w_cart[0] * xc_d;
                        hXC[1] = s_w_cart[3] * tau;
                        hXC[3] = -s_w_cart[3] * tau;
                        hXC[5] = s_w_cart[1] * tau;
                        hXC[7] = -s_w_cart[1] * tau;
                        hXC[6] = s_w_cart[2] * tau;
                        hXC[2] = -s_w_cart[2] * tau;
                    } else {
                        const double* R = eval_coulomb_1e_charge_r_device(
                            L_ext, zeta, wa_pos, wb_pos,
                            sa.center, sb.center, ch.center,
                            ch.mq, ch.zeta, ch.is_gauss != 0u,
                            rsh, tables, r_a, r_b);
                        for (int h = 0; h < nherm_ext; ++h) r_acc[h] += R[h];

                        for (int h = 0; h < nherm_0; ++h) {
                            const double phi = s_Phi0[h];
                            for (int uv = 0; uv < 6; ++uv) {
                                hCC[uv] = std::fma(phi, R[H.shift2[uv][h]], hCC[uv]);
                            }
                        }
                        for (int h = 0; h < nherm_1; ++h) {
                            const double r0 = R[H.shift1[0][h]];
                            const double r1 = R[H.shift1[1][h]];
                            const double r2 = R[H.shift1[2][h]];
                            for (int i = 0; i < 3; ++i) {
                                const double px = s_PhiX[i * 220 + h];
                                hXC[3 * i + 0] -= px * r0;
                                hXC[3 * i + 1] -= px * r1;
                                hXC[3 * i + 2] -= px * r2;
                            }
                        }
                    }

                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            const int lo = (i < j) ? i : j;
                            const int hi = (i < j) ? j : i;
                            hYC[3 * i + j] = -hXC[3 * i + j] - hCC[gpu_tri_index(3, lo, hi)];
                            hXC_th[3 * i + j] += hXC[3 * i + j];
                            hYC_th[3 * i + j] += hYC[3 * i + j];
                        }
                    }

                    const int ac = charge_atoms[c];
                    if (ac >= 0) {
                        scatter_1e_hess_same_center_atomic_device(ac, ncoords, hCC, d_hess);
                        scatter_1e_hess_cross_center_atomic_device(atom_x, ac, ncoords, hXC, d_hess);
                        scatter_1e_hess_cross_center_atomic_device(atom_y, ac, ncoords, hYC, d_hess);
                    }
                }

                for (int h = 0; h < nherm_ext; ++h) {
                    const double v = warp_reduce_sum_f64(r_acc[h]);
                    if (lane_id == 0) s_R_warp[warp_id][h] = v;
                }
                for (int k = 0; k < 9; ++k) {
                    const double vxc = warp_reduce_sum_f64(hXC_th[k]);
                    const double vyc = warp_reduce_sum_f64(hYC_th[k]);
                    if (lane_id == 0) {
                        s_xyc_warp[k][warp_id] = vxc;
                        s_xyc_warp[9 + k][warp_id] = vyc;
                    }
                }
                const double v_cusp = warp_reduce_sum_f64(cusp_xx_th);
                if (lane_id == 0) s_Phi0[warp_id] = v_cusp;
                __syncthreads();

                // Build the 6 `PhiXX[uv]` sets sequentially in `s_PhiX` (660 doubles >= nherm_ext <= 286)
                double hXX_pair[6]{};
                if (tid == 0) {
                    const double cusp_tot =
                        s_Phi0[0] + s_Phi0[1] + s_Phi0[2] + s_Phi0[3];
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

                    if (!is_opvop) {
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
                            accumulate_nuclear_hermite_phi_elem_device(
                                lb, ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv], w,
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
                            const double r_tot = s_R_warp[0][h] + s_R_warp[1][h] +
                                                 s_R_warp[2][h] + s_R_warp[3][h];
                            s = std::fma(s_phi_xx[h], r_tot, s);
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
                            const double xc_tot = s_xyc_warp[k][0] + s_xyc_warp[k][1] +
                                                  s_xyc_warp[k][2] + s_xyc_warp[k][3];
                            hXY_pair[k] = -hXX_pair[gpu_tri_index(3, lo, hi)] - xc_tot;
                            hXY_tot[k] += hXY_pair[k];
                        }
                    }
                    int uv = 0;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i; j < 3; ++j, ++uv) {
                            const int k = 3 * i + j;
                            const double yc_tot =
                                s_xyc_warp[9 + k][0] + s_xyc_warp[9 + k][1] +
                                s_xyc_warp[9 + k][2] + s_xyc_warp[9 + k][3];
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
            : checked_mul_1e_deriv(ncoords, ncoords, caller);
    const std::size_t nbf = basis.nbf();
    const std::size_t nbf2 = checked_mul_1e_deriv(nbf, nbf, caller);
    const std::size_t d_elems = checked_mul_1e_deriv(ncomp, nbf2, caller);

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

    if (out_len > 0) {
        if (out_buf == nullptr) {
            throw std::invalid_argument(std::string(caller) + ": null output buffer");
        }
        std::fill_n(out_buf, out_len, 0.0);
    }
    if (d_elems > 0 && D == nullptr) {
        throw std::invalid_argument(std::string(caller) + ": null D buffer");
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
                static_cast<std::size_t>(std::max(0, l_cap)),
                static_cast<std::size_t>(max_l_basis));
        }
    } else if (max_l_basis > LIBAOINT_MAX_AM) {
        throw lmax_exceeded(
            caller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM),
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
                if (std::min(sa.l, sb.l) > l_cap) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(std::max(0, l_cap)),
                        static_cast<std::size_t>(std::min(sa.l, sb.l)));
                }
                if (sa.atom == sb.atom) continue;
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
        bool any_mapped_atom = (basis.natoms() > 0);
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
        (void)any_mapped_atom;
        if (!any_active_mapped) return;
        ws_impl.d_charge_atoms.upload(
            active_charge_atoms.data(), active_charge_atoms.size(), stream);
    }

    ws_impl.d_one_body_tasks.upload(tasks.data(), tasks.size(), stream);
    ws_impl.d_D.upload(D, d_elems, stream);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const int num_tasks = static_cast<int>(tasks.size());

    if (required_deriv == 1) {
        ws_impl.d_grad.zero(out_len, stream);
        if (oper == Operator::overlap || oper == Operator::kinetic) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((tasks.size() + kThreads - 1u) / kThreads);
            one_body_ovlp_kin_deriv1_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                oper == Operator::kinetic,
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.d_D.data(),
                nbf, prescale, tables_view,
                ws_impl.d_grad.data());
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
            if (nmom * max_cart_sz > kFastMultipoleBufDoubles) {
                wmom_stride = static_cast<std::size_t>(nmom * max_cart_sz);
                ws_impl.d_block_cart_scratch.ensure(grid * wmom_stride);
            }
            one_body_multipole_deriv1_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                order,
                oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.d_D.data(),
                nbf, prescale, tables_view,
                ws_impl.d_block_cart_scratch.data(),
                wmom_stride,
                ws_impl.d_grad.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            one_body_nuclear_opvop_deriv1_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                oper == Operator::opVop,
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.charge_cache.d_charges.data(),
                ws_impl.d_charge_atoms.data(),
                ws_impl.charge_cache.active_ncharges,
                ws_impl.d_D.data(),
                nbf, rsh, prescale, tables_view,
                ws_impl.d_grad.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        ws_impl.d_grad.download(out_buf, out_len, stream);
    } else {
        ws_impl.d_hess.zero(out_len, stream);
        if (oper == Operator::overlap || oper == Operator::kinetic) {
            constexpr unsigned int kThreads = 128;
            const unsigned int grid =
                static_cast<unsigned int>((tasks.size() + kThreads - 1u) / kThreads);
            one_body_ovlp_kin_deriv2_kernel<<<grid, kThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                oper == Operator::kinetic,
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.d_D.data(),
                nbf, ncoords, prescale, tables_view,
                ws_impl.d_hess.data());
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
            if (nmom * max_cart_sz > kFastMultipoleBufDoubles) {
                wmom_stride = static_cast<std::size_t>(nmom * max_cart_sz);
                ws_impl.d_block_cart_scratch.ensure(grid * wmom_stride);
            }
            one_body_multipole_deriv2_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                order,
                oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.d_D.data(),
                nbf, ncoords, prescale, tables_view,
                ws_impl.d_block_cart_scratch.data(),
                wmom_stride,
                ws_impl.d_hess.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else {
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
            one_body_nuclear_opvop_deriv2_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                oper == Operator::opVop,
                cache.d_shells.data(),
                cache.d_prims.data(),
                ws_impl.charge_cache.d_charges.data(),
                ws_impl.d_charge_atoms.data(),
                ws_impl.charge_cache.active_ncharges,
                ws_impl.d_D.data(),
                nbf, ncoords, rsh, prescale, tables_view,
                ws_impl.d_hess.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }
        ws_impl.d_hess.download(out_buf, out_len, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ===========================================================================
// 1-electron `d1` & `d2` shell-slice block evaluation CUDA kernels & driver
// ===========================================================================

__device__ inline const double* transform_1e_block_2axis_coop_device(
    const GpuOneBodyShell& sa,
    const GpuOneBodyShell& sb,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_buf0,
    double* __restrict__ s_buf1,
    double& out_rem_scale) noexcept
{
    const int la = sa.l;
    const int lb = sb.l;
    const auto ma = static_cast<GpuAxisMode>(sa.axis_mode);
    const auto mb = static_cast<GpuAxisMode>(sb.axis_mode);
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);

    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = s_buf0;
    double* nxt = s_buf1;
    int cur_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_1e_axis_block_device(lb, mb, na, 1, scale, ftab, cur, nxt);
        __syncthreads();
        cur_b = sb.dim_out;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_1e_axis_block_device(
            la, ma, 1, cur_b, scaled ? 1.0 : scale, ftab, cur, nxt);
        __syncthreads();
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    out_rem_scale = scaled ? 1.0 : scale;
    return cur;
}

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
        const int kin_extra = is_kinetic ? 1 : 0;
        const int imax = la + (X == 0 ? deriv_order : 0);
        const int jmax = lb + (X == 1 ? deriv_order : 0);
        const int imax_s = imax + kin_extra;
        const int jmax_s = jmax + kin_extra;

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
                    const double sigma = 0.5 * inv_z;
                    const double mu = alpha * beta * inv_z;
                    const double two_a = 2.0 * alpha;
                    const double two_b = 2.0 * beta;
                    const double four_ab = two_a * two_b;
                    const double two_aX = (X == 0) ? two_a : two_b;
                    const double four_aX2 = two_aX * two_aX;
                    const double xpa = (-beta * inv_z) * ab[ax];
                    const double xpb = (alpha * inv_z) * ab[ax];
                    const double g = (X == 0) ? (two_a * xpa) : (two_b * xpb);
                    const double g2 = g * g;

                    double s_ov[10][10];
                    compute_overlap_1d_device<10>(imax_s, jmax_s, sigma, xpa, xpb, s_ov);

                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            s_1d[0][ax][i][j] = s_ov[i][j];
                            if (X == 0) {
                                double v1 = two_aX * s_ov[i + 1][j];
                                if (i > 0) v1 -= static_cast<double>(i) * s_ov[i - 1][j];
                                s_1d[1][ax][i][j] = v1;
                                if (deriv_order == 2) {
                                    double v2 = four_aX2 * s_ov[i + 2][j] -
                                                two_aX * static_cast<double>(2 * i + 1) * s_ov[i][j];
                                    if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * s_ov[i - 2][j];
                                    s_1d[2][ax][i][j] = v2;
                                }
                            } else {
                                double v1 = two_aX * s_ov[i][j + 1];
                                if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                                s_1d[1][ax][i][j] = v1;
                                if (deriv_order == 2) {
                                    double v2 = four_aX2 * s_ov[i][j + 2] -
                                                two_aX * static_cast<double>(2 * j + 1) * s_ov[i][j];
                                    if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * s_ov[i][j - 2];
                                    s_1d[2][ax][i][j] = v2;
                                }
                            }
                        }
                    }
                    if (deriv_order == 2) {
                        s_1d[2][ax][0][0] = g2 - 2.0 * mu;
                    }

                    if (is_kinetic) {
                        double d_raw[9][9];
                        for (int i = 0; i <= imax; ++i) {
                            for (int j = 0; j <= jmax; ++j) {
                                double dv = four_ab * s_ov[i + 1][j + 1];
                                if (i > 0) dv -= two_b * static_cast<double>(i) * s_ov[i - 1][j + 1];
                                if (j > 0) dv -= two_a * static_cast<double>(j) * s_ov[i + 1][j - 1];
                                if (i > 0 && j > 0) {
                                    dv += static_cast<double>(i * j) * s_ov[i - 1][j - 1];
                                }
                                d_raw[i][j] = dv;
                            }
                        }
                        for (int i = 0; i <= la; ++i) {
                            for (int j = 0; j <= lb; ++j) {
                                s_1d[3][ax][i][j] = d_raw[i][j];
                                if (X == 0) {
                                    double v1 = two_aX * d_raw[i + 1][j];
                                    if (i > 0) v1 -= static_cast<double>(i) * d_raw[i - 1][j];
                                    s_1d[4][ax][i][j] = v1;
                                    if (deriv_order == 2) {
                                        double v2 = four_aX2 * d_raw[i + 2][j] -
                                                    two_aX * static_cast<double>(2 * i + 1) * d_raw[i][j];
                                        if (i >= 2) v2 += static_cast<double>(i * (i - 1)) * d_raw[i - 2][j];
                                        s_1d[5][ax][i][j] = v2;
                                    }
                                } else {
                                    double v1 = two_aX * d_raw[i][j + 1];
                                    if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                                    s_1d[4][ax][i][j] = v1;
                                    if (deriv_order == 2) {
                                        double v2 = four_aX2 * d_raw[i][j + 2] -
                                                    two_aX * static_cast<double>(2 * j + 1) * d_raw[i][j];
                                        if (j >= 2) v2 += static_cast<double>(j * (j - 1)) * d_raw[i][j - 2];
                                        s_1d[5][ax][i][j] = v2;
                                    }
                                }
                            }
                        }
                        s_1d[3][ax][0][0] = 2.0 * mu - g2;
                        s_1d[4][ax][0][0] = g * (6.0 * mu - g2);
                        if (deriv_order == 2) {
                            s_1d[5][ax][0][0] = (12.0 * mu - g2) * g2 - 12.0 * (mu * mu);
                        }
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
                double rem = 1.0;
                const double* s_ao = transform_1e_block_2axis_coop_device(
                    sa, sb, prescale, *tables.fused_xform, s_buf0, s_xform, rem);
                store_1e_block_ao_coop_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    rem, nbf_sub_ket, s_ao,
                    d_out + static_cast<std::size_t>(ax) * chunk_plane_elems);
                store_1e_block_ao_coop_device(
                    task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                    -rem, nbf_sub_ket, s_ao,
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
                    double rem = 1.0;
                    const double* s_ao = transform_1e_block_2axis_coop_device(
                        sa, sb, prescale, *tables.fused_xform, s_buf0, s_xform, rem);
                    const auto p_aa = static_cast<std::size_t>(gpu_tri_index(6, i, j));
                    const auto p_bb = static_cast<std::size_t>(gpu_tri_index(6, 3 + i, 3 + j));
                    const auto p_ab = static_cast<std::size_t>(gpu_tri_index(6, i, 3 + j));
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        rem, nbf_sub_ket, s_ao, d_out + p_aa * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        rem, nbf_sub_ket, s_ao, d_out + p_bb * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        -rem, nbf_sub_ket, s_ao, d_out + p_ab * chunk_plane_elems);
                    if (i != j) {
                        const auto p_ba = static_cast<std::size_t>(gpu_tri_index(6, j, 3 + i));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                            -rem, nbf_sub_ket, s_ao, d_out + p_ba * chunk_plane_elems);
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
                            const double sigma = 0.5 * inv_z;
                            compute_overlap_1d_device<11>(
                                imax, jmax, sigma,
                                (-beta * inv_z) * ab[ax], (alpha * inv_z) * ab[ax],
                                s_M[ax][0]);
                            const double vbo = bo[ax];
                            for (int n = 1; n <= order; ++n) {
                                const int jlim = jmax - n;
                                for (int i = 0; i <= imax; ++i) {
                                    for (int j = 0; j <= jlim; ++j) {
                                        s_M[ax][n][i][j] = std::fma(
                                            vbo, s_M[ax][n - 1][i][j], s_M[ax][n - 1][i][j + 1]);
                                    }
                                }
                            }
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
                                        kGpuMultipoleTriples1e[static_cast<std::size_t>(mom_idx)];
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
                                        kGpuMultipoleTriples1e[static_cast<std::size_t>(mom_idx)];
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
                    double rem = 1.0;
                    const double* s_ao = transform_1e_block_2axis_coop_device(
                        sa, sb, prescale, *tables.fused_xform, s_xform[0], s_xform[1], rem);
                    const std::size_t plane_idx =
                        static_cast<std::size_t>(d0 + dl) * static_cast<std::size_t>(ncomp) +
                        static_cast<std::size_t>(op);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, sa.dim_out, sb.dim_out,
                        rem, nbf_sub_ket, s_ao,
                        d_out + plane_idx * chunk_plane_elems);
                    __syncthreads();
                }
            }
        }
    }
}

// Static shared memory: `(2700 + 3*588 + 364 + 2*364 + 13 + 3 + 2) * 8`
// = 44,592 B (43.55 KB < 48 KB).
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_block_nuclear_opvop_deriv_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int deriv_order,
    bool is_opvop,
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
    __shared__ double s_E_raw[3][588];
    __shared__ double s_R[364];
    __shared__ double s_r_ab[2][364];
    __shared__ double s_r000[13];
    __shared__ double s_pc[3];
    __shared__ double s_z_cusp;
    __shared__ int s_any_non_cusp;

    const int tid = static_cast<int>(threadIdx.x);
    const int ncomp = is_opvop ? 4 : 1;
    const auto& H = *tables.hermite12;

    static constexpr int kDx2[6] = {2, 1, 1, 0, 0, 0};
    static constexpr int kDy2[6] = {0, 1, 0, 2, 1, 0};
    static constexpr int kDz2[6] = {0, 0, 1, 0, 1, 2};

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

        const int L_0 = la + lb + (is_opvop ? 2 : 0);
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

        const bool check_opvop_cusp =
            (deriv_order == 2) && is_opvop && la == 0 && lb == 0 && (ab2 == 0.0) && !rsh.has_lr;
        bool coin_same_shell = false;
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

        const int n_shell_sets = (deriv_order == 1) ? 3 : 6;
        for (int idx = tid; idx < n_shell_sets * ncomp * cart_sz; idx += kOneBodyBlockThreads) {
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
                const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? deriv_order : 0);
                const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? deriv_order : 0);

                if (tid < 3) {
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[tid], wa_pos * ab[tid], s_E_raw[tid]);
                }
                for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                    s_R[h] = 0.0;
                }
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
                            check_opvop_cusp && (ch.is_gauss == 0u) &&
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
                                s_r000, s_pc, s_r_ab[0], s_r_ab[1]);
                            for (int h = lane; h < nherm_ext; h += 32) {
                                s_R[h] += R[h];
                            }
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();

                if (check_opvop_cusp && tid == 0 && s_z_cusp != 0.0) {
                    const double alpha_X = (X == 0) ? alpha : beta;
                    const double alpha_Y = (X == 0) ? beta : alpha;
                    const double mu = alpha * beta * inv_z;
                    const double xx_d =
                        s_z_cusp * (8.0 / 3.0) * pref * mu * alpha_X *
                        (alpha_X + 5.0 * alpha_Y) * inv_z;
                    s_acc[(0 * 4 + 0) * cart_sz] += xx_d;
                    s_acc[(3 * 4 + 0) * cart_sz] += xx_d;
                    s_acc[(5 * 4 + 0) * cart_sz] += xx_d;
                }
                if (s_any_non_cusp != 0) {
                    if (!is_opvop) {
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
                                        0, 0, s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H);
                                    s_acc[ax * cart_sz + elem] =
                                        std::fma(pref, v, s_acc[ax * cart_sz + elem]);
                                }
                            } else {
                                for (int uv = 0; uv < 6; ++uv) {
                                    const double v = eval_nuclear_elem_shifted_r_device(
                                        ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                        0, 0, s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H);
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
                                        0, 0, pref, s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H, v4);
                                    for (int m = 0; m < 4; ++m) {
                                        s_acc[(ax * 4 + m) * cart_sz + elem] += v4[m];
                                    }
                                }
                            } else {
                                for (int uv = 0; uv < 6; ++uv) {
                                    eval_opvop_elem4_shifted_r_device(
                                        ca_c, cb_c, kDx2[uv], kDy2[uv], kDz2[uv],
                                        0, 0, pref, s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H, v4);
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
                    static_cast<std::size_t>(ncomp) +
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
                for (int m = 0; m < ncomp; ++m) {
                    const double* src = s_acc + (ax * ncomp + m) * cart_sz;
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        s_E_raw[0][elem] = src[elem];
                    }
                    __syncthreads();
                    double rem = 1.0;
                    const double* s_ao = transform_1e_block_2axis_coop_device(
                        sa, sb, prescale, *tables.fused_xform, s_E_raw[0], s_E_raw[1], rem);
                    const auto pX = static_cast<std::size_t>((3 * X + ax) * ncomp + m);
                    const auto pY = static_cast<std::size_t>((3 * Y + ax) * ncomp + m);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, dim_a, dim_b,
                        rem, nbf_sub_ket, s_ao, d_out + pX * chunk_plane_elems);
                    store_1e_block_ao_coop_device(
                        task.row_off, task.col_off, dim_a, dim_b,
                        -rem, nbf_sub_ket, s_ao, d_out + pY * chunk_plane_elems);
                    __syncthreads();
                }
            }
        } else {
            int uv = 0;
            for (int i = 0; i < 3; ++i) {
                for (int j = i; j < 3; ++j, ++uv) {
                    for (int m = 0; m < ncomp; ++m) {
                        const double* src = s_acc + (uv * ncomp + m) * cart_sz;
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_E_raw[0][elem] = src[elem];
                        }
                        __syncthreads();
                        double rem = 1.0;
                        const double* s_ao = transform_1e_block_2axis_coop_device(
                            sa, sb, prescale, *tables.fused_xform, s_E_raw[0], s_E_raw[1], rem);
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, s_ao,
                            d2_plane(static_cast<std::size_t>(3 * X + i),
                                     static_cast<std::size_t>(3 * X + j), m));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, s_ao,
                            d2_plane(static_cast<std::size_t>(3 * Y + i),
                                     static_cast<std::size_t>(3 * Y + j), m));
                        store_1e_block_ao_coop_device(
                            task.row_off, task.col_off, dim_a, dim_b, -rem, nbf_sub_ket, s_ao,
                            d2_ab_plane(i, j, m));
                        if (i != j) {
                            store_1e_block_ao_coop_device(
                                task.row_off, task.col_off, dim_a, dim_b, -rem, nbf_sub_ket, s_ao,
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
                for (int idx = tid; idx < 3 * ncomp * cart_sz; idx += kOneBodyBlockThreads) {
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
                        const int imax_e = la + (is_opvop ? 1 : 0);
                        const int jmax_e = lb + (is_opvop ? 1 : 0);

                        if (tid < 3) {
                            compute_e_coeffs_1d_device(
                                imax_e, jmax_e, stride_t, sigma,
                                -wb_pos * ab[tid], wa_pos * ab[tid], s_E_raw[tid]);
                        }
                        if (tid < 32) {
                            const int lane = tid;
                            const double* R = eval_coulomb_1e_charge_r_warp_device(
                                L_ext, lane, zeta, wa_pos, wb_pos,
                                sa.center, sb.center, ch, rsh, tables,
                                s_r000, s_pc, s_r_ab[0], s_r_ab[1]);
                            for (int h = lane; h < nherm_ext; h += 32) s_R[h] = R[h];
                        }
                        __syncthreads();

                        if (!is_opvop) {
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
                                        s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H);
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
                                        s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H, v4);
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
                    for (int m = 0; m < ncomp; ++m) {
                        const double* src = s_acc + (ax * ncomp + m) * cart_sz;
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_E_raw[0][elem] = src[elem];
                        }
                        __syncthreads();
                        double rem = 1.0;
                        const double* s_ao = transform_1e_block_2axis_coop_device(
                            sa, sb, prescale, *tables.fused_xform, s_E_raw[0], s_E_raw[1], rem);
                        const std::size_t pC =
                            (6u + 3u * c + static_cast<std::size_t>(ax)) *
                                static_cast<std::size_t>(ncomp) +
                            static_cast<std::size_t>(m);
                        const std::size_t pY =
                            static_cast<std::size_t>((3 * Y + ax) * ncomp + m);
                        double* dst_C = d_out + pC * chunk_plane_elems;
                        double* dst_Y = d_out + pY * chunk_plane_elems;
                        for (int idx = tid; idx < total_ao; idx += kOneBodyBlockThreads) {
                            const int a = idx / dim_b;
                            const int b = idx % dim_b;
                            const std::size_t eoff =
                                (static_cast<std::size_t>(task.row_off) + static_cast<std::size_t>(a)) *
                                    nbf_sub_ket +
                                (static_cast<std::size_t>(task.col_off) + static_cast<std::size_t>(b));
                            const double val = rem * s_ao[idx];
                            dst_C[eoff] = val;
                            dst_Y[eoff] -= val;
                        }
                        __syncthreads();
                    }
                }
                continue;
            }

            // `deriv_order == 2`
            const bool is_cusp =
                check_opvop_cusp && (ch.is_gauss == 0u) &&
                ch.center[0] == sa.center[0] &&
                ch.center[1] == sa.center[1] &&
                ch.center[2] == sa.center[2];
            if (is_cusp) {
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
                            const double zeta = alpha + beta;
                            const double inv_z = 1.0 / zeta;
                            const double pref = (2.0 * kGpuPi * inv_z) * cacb;
                            const double alpha_X = (X == 0) ? alpha : beta;
                            const double alpha_Y = (X == 0) ? beta : alpha;
                            const double mu = alpha * beta * inv_z;
                            if (!coin_same_shell) {
                                xc_d_sum += (4.0 / 3.0) * pref * mu * (alpha_Y - alpha_X);
                            }
                            tau_sum += ((X == 0) ? 1.0 : -1.0) * (4.0 / 3.0) * pref * alpha * beta;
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
            } else {
                const int blk_stride = ncomp * cart_sz;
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
                            const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? d_ord_max : 0);
                            const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? d_ord_max : 0);

                            if (tid < 3) {
                                compute_e_coeffs_1d_device(
                                    imax_e, jmax_e, stride_t, sigma,
                                    -wb_pos * ab[tid], wa_pos * ab[tid], s_E_raw[tid]);
                            }
                            if (tid < 32) {
                                const int lane = tid;
                                const double* R = eval_coulomb_1e_charge_r_warp_device(
                                    L_ext, lane, zeta, wa_pos, wb_pos,
                                    sa.center, sb.center, ch, rsh, tables,
                                    s_r000, s_pc, s_r_ab[0], s_r_ab[1]);
                                for (int h = lane; h < nherm_ext; h += 32) s_R[h] = R[h];
                            }
                            __syncthreads();

                            if (!is_opvop) {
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
                                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            v = eval_nuclear_elem_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d,
                                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H);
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
                                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H, v4);
                                        } else {
                                            const int ij = b_id - 6;
                                            const int ix_d = ij / 3;
                                            const int jc_d = ij % 3;
                                            eval_opvop_elem4_shifted_r_device(
                                                ca_c, cb_c,
                                                ix_d == 0 ? 1 : 0, ix_d == 1 ? 1 : 0, ix_d == 2 ? 1 : 0,
                                                1, jc_d, pref,
                                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz, s_R, H, v4);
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
                        for (int m = 0; m < ncomp; ++m) {
                            const double* src = s_acc + (bl * ncomp + m) * cart_sz;
                            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                                s_E_raw[0][elem] = src[elem];
                            }
                            __syncthreads();
                            double rem = 1.0;
                            const double* s_ao = transform_1e_block_2axis_coop_device(
                                sa, sb, prescale, *tables.fused_xform, s_E_raw[0], s_E_raw[1], rem);
                            store_1e_block_ao_coop_device(
                                task.row_off, task.col_off, dim_a, dim_b, rem, nbf_sub_ket, s_ao,
                                d2_plane(P, Q, m));
                            __syncthreads();
                        }
                    }
                }
            }

            const std::size_t c_base = 6u + 3u * c;
            for (int m = 0; m < ncomp; ++m) {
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
    const std::size_t mat_elems = checked_mul_1e_deriv(nbf_sub_bra, nbf_sub_ket, caller);
    const std::size_t total_elems = checked_mul_1e_deriv(nsets, mat_elems, caller);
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
                        static_cast<std::size_t>(LIBAOINT_MAX_AM),
                        static_cast<std::size_t>(std::max(la, lb)));
                }
                const int l_cap = LIBAOINT_MAX_AM - deriv_order;
                if (std::min(la, lb) > l_cap) {
                    throw lmax_exceeded(
                        caller,
                        static_cast<std::size_t>(std::max(0, l_cap)),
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
                        static_cast<std::size_t>(std::max(0, l_cap)),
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
        int next_bra = bra_sh_end;
        if (!single_pass) {
            next_bra = cur_bra + 1;
            while (next_bra < bra_sh_end) {
                const std::size_t rows = bra_basis.shell_range_nbf(cur_bra, next_bra + 1);
                if (nsets * rows * nbf_sub_ket > kMaxOneBodyDeviceDoubles) break;
                ++next_bra;
            }
        }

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

        double* d_out_target = nullptr;
        if (out_is_device) {
            d_out_target = out;
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_out_target, 0, chunk_total_elems * sizeof(double), stream));
        } else {
            ws_impl.d_df_out.zero(chunk_total_elems, stream);
            d_out_target = ws_impl.d_df_out.data();
        }

        if (!tasks.empty()) {
            ws_impl.d_one_body_tasks.upload(tasks.data(), tasks.size(), stream);
            const unsigned int grid =
                std::min(static_cast<unsigned int>(tasks.size()), max_coop_blocks);
            const int num_tasks = static_cast<int>(tasks.size());

            if (oper == Operator::overlap || oper == Operator::kinetic) {
                one_body_block_ovlp_kin_deriv_kernel<<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    num_tasks,
                    deriv_order,
                    oper == Operator::kinetic,
                    bra_cache.d_shells.data(),
                    bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prims.data(),
                    prescale, tables_view,
                    nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (is_multipole) {
                const int order =
                    (oper == Operator::emultipole1) ? 1
                  : (oper == Operator::emultipole2) ? 2
                  : (oper == Operator::emultipole3) ? 3 : 4;
                one_body_block_multipole_deriv_kernel<<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    num_tasks,
                    deriv_order,
                    order,
                    oper == Operator::sphemultipole,
                    mp_origin[0], mp_origin[1], mp_origin[2],
                    bra_cache.d_shells.data(),
                    bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prims.data(),
                    prescale, tables_view,
                    nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else {
                one_body_block_nuclear_opvop_deriv_kernel<<<
                    grid, kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    num_tasks,
                    deriv_order,
                    oper == Operator::opVop,
                    compact_only,
                    bra_cache.d_shells.data(),
                    bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prims.data(),
                    ws_impl.charge_cache.d_all_charges.data(),
                    host_ncharges,
                    rsh, prescale, tables_view,
                    nbf_sub_ket, chunk_plane_elems,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        if (!out_is_device) {
            const std::size_t dst_row_off = bf_chunk_base - bf_bra_base;
            if (single_pass) {
                ws_impl.d_df_out.download(out, chunk_total_elems, stream);
            } else {
                for (std::size_t s = 0; s < nsets; ++s) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out + s * mat_elems + dst_row_off * nbf_sub_ket,
                        ws_impl.d_df_out.data() + s * chunk_plane_elems,
                        chunk_plane_elems * sizeof(double),
                        cudaMemcpyDeviceToHost,
                        stream));
                }
            }
            LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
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

void contract_1body_deriv1(
    const Evaluator& ev,
    const double* D,
    double* grad_out,
    Workspace& ws,
    const int* charge_atoms)
{
    detail::contract_1body_deriv_common(
        1, "libaoint::gpu::contract_1body_deriv1",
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
        2, "libaoint::gpu::contract_1body_deriv2",
        ev, D, hess_out, ws, charge_atoms);
}

}  // namespace libaoint::gpu
