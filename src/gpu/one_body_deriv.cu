// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU direct density-matrix contraction drivers for 1-electron nuclear
// energy gradients (`deriv_order == 1`) and Hessians (`deriv_order == 2`)
// across all 11 one-body operators (`BraKet::x_x`).

#include "libaoint/gpu/contraction.h"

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
