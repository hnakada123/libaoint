// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for CPHF / CPKS 1-body 1st nuclear derivative skeleton AO
// matrices (`gpu::compute_1body_deriv1_matrices*` across all 11 1-electron
// operators, `BraKet::x_x`, `deriv_order == 1`, `l <= 5`, `opVop` `l <= 4`).

#include "libaoint/gpu/contraction.h"
#include "libaoint/gpu/device_api.h"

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
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// ---------------------------------------------------------------------------
// 1-body Kernel 1: `overlap` & `kinetic` `d1` matrix assembly
// Static shared memory: `(3*588 + 4*3*49 + 588) * 8` = 23,520 B (22.97 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_ovlp_kin_deriv1_mat_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_kinetic,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_out)
{
    __shared__ double s_dA_cart[3][588];
    __shared__ double s_1d[4][3][7][7];  // [0]=S0, [1]=S1, [2]=D0, [3]=D1 (588 doubles)
    __shared__ double s_xform[588];

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t plane_elems = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sa.atom == sb.atom) continue;

        bool need_a[3]{false, false, false};
        bool need_b[3]{false, false, false};
        bool any_need = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (sa.atom >= 0) {
                const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                need_a[ax] = (xa >= sub_c0 && xa < sub_c1);
            }
            if (sb.atom >= 0) {
                const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                need_b[ax] = (xb >= sub_c0 && xb < sub_c1);
            }
            if (need_a[ax] || need_b[ax]) any_need = true;
        }
        if (!any_need) continue;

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
        if (!is_kinetic && la == 0 && lb == 0 && ab2 == 0.0) continue;

        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
            s_dA_cart[0][elem] = 0.0;
            s_dA_cart[1][elem] = 0.0;
            s_dA_cart[2][elem] = 0.0;
        }
        __syncthreads();

        const GpuOneBodyPrim* pa_list = prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims + sb.prim_offset;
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
                const double pref =
                    sign_a * ((is_kinetic ? 0.5 : 1.0) * (x * std::sqrt(x)) * scale);

                if (tid < 3) {
                    const int ax = tid;
                    build_ovlp_kin_1d_axis_deriv_device<1>(
                        la, lb, X, is_kinetic, alpha, beta, inv_z, ab[ax],
                        s_1d[0][ax], s_1d[1][ax], nullptr,
                        s_1d[2][ax], s_1d[3][ax], nullptr);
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

                    if (!is_kinetic) {
                        s_dA_cart[0][elem] = std::fma(pref, sx1 * sy0 * sz0, s_dA_cart[0][elem]);
                        s_dA_cart[1][elem] = std::fma(pref, sx0 * sy1 * sz0, s_dA_cart[1][elem]);
                        s_dA_cart[2][elem] = std::fma(pref, sx0 * sy0 * sz1, s_dA_cart[2][elem]);
                    } else {
                        const double dx0 = s_1d[2][0][ix][jx];
                        const double dy0 = s_1d[2][1][iy][jy];
                        const double dz0 = s_1d[2][2][iz][jz];
                        const double dx1 = s_1d[3][0][ix][jx];
                        const double dy1 = s_1d[3][1][iy][jy];
                        const double dz1 = s_1d[3][2][iz][jz];
                        s_dA_cart[0][elem] = std::fma(
                            pref, dx1 * sy0 * sz0 + sx1 * (dy0 * sz0 + sy0 * dz0), s_dA_cart[0][elem]);
                        s_dA_cart[1][elem] = std::fma(
                            pref, dy1 * sx0 * sz0 + sy1 * (dx0 * sz0 + sx0 * dz0), s_dA_cart[1][elem]);
                        s_dA_cart[2][elem] = std::fma(
                            pref, dz1 * sx0 * sy0 + sz1 * (dx0 * sy0 + sx0 * dy0), s_dA_cart[2][elem]);
                    }
                }
                __syncthreads();
            }
        }

        double* s_buf0 = &s_1d[0][0][0][0];  // 588 doubles >= 588
        for (int ax = 0; ax < 3; ++ax) {
            if (!need_a[ax] && !need_b[ax]) continue;
            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                s_buf0[elem] = s_dA_cart[ax][elem];
            }
            __syncthreads();

            const double* s_ao = block_transform_2axis_scaled_device(
                sa.l, sb.l,
                static_cast<GpuAxisMode>(sa.axis_mode),
                static_cast<GpuAxisMode>(sb.axis_mode),
                1.0, *tables.fused_xform, s_buf0, s_xform);

            if (need_a[ax]) {
                const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, prescale,
                    /*antisym_offdiag=*/false, nbf, s_ao,
                    d_out + (xa - sub_c0) * plane_elems);
            }
            if (need_b[ax]) {
                const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, -prescale,
                    /*antisym_offdiag=*/false, nbf, s_ao,
                    d_out + (xb - sub_c0) * plane_elems);
            }
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// 1-body Kernel 2: `emultipole1..3` & `sphemultipole` `d1` matrix assembly
// Static shared memory: `(6*441 + 3*5*7*11 + 2*441) * 8` = 37,464 B (36.59 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_multipole_deriv1_mat_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int order,
    bool is_spherical,
    double ox,
    double oy,
    double oz,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    std::size_t nbf,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_out)
{
    __shared__ double s_cart6[6][441];
    __shared__ double s_M[3][5][7][11];
    __shared__ double s_xform[2][441];

    const int tid = static_cast<int>(threadIdx.x);
    const double origin[3] = {ox, oy, oz};
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;
    const auto* sphe_csr = tables.sphe_multipole_csr;
    const std::size_t plane_elems = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || (sa.atom < 0 && sb.atom < 0)) continue;

        bool need_a[3]{false, false, false};
        bool need_b[3]{false, false, false};
        bool any_need = false;
        for (int ax = 0; ax < 3; ++ax) {
            if (sa.atom >= 0) {
                const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                need_a[ax] = (xa >= sub_c0 && xa < sub_c1);
            }
            if (sb.atom >= 0) {
                const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                need_b[ax] = (xb >= sub_c0 && xb < sub_c1);
            }
            if (need_a[ax] || need_b[ax]) any_need = true;
        }
        if (!any_need) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int imax = la + 1;
        const int jmax = lb + 1 + order;
        const bool same_atom = (sa.atom == sb.atom);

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

        for (int op = 0; op < ncomp; ++op) {
            for (int b = 0; b < 6; ++b) {
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    s_cart6[b][elem] = 0.0;
                }
            }
            __syncthreads();

            const int p0 =
                is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op)] : op;
            const int p1 =
                is_spherical ? sphe_csr->row_ptr[static_cast<std::size_t>(op + 1)] : (op + 1);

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
                        double da0 = 0.0, da1 = 0.0, da2 = 0.0;
                        double db0 = 0.0, db1 = 0.0, db2 = 0.0;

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

                            da0 = std::fma(w_pref, mAx * my0 * mz0, da0);
                            da1 = std::fma(w_pref, mx0 * mAy * mz0, da1);
                            da2 = std::fma(w_pref, mx0 * my0 * mAz, da2);
                            db0 = std::fma(w_pref, mBx * my0 * mz0, db0);
                            db1 = std::fma(w_pref, mx0 * mBy * mz0, db1);
                            db2 = std::fma(w_pref, mx0 * my0 * mBz, db2);
                        }

                        s_cart6[0][elem] += da0;
                        s_cart6[1][elem] += da1;
                        s_cart6[2][elem] += da2;
                        s_cart6[3][elem] += db0;
                        s_cart6[4][elem] += db1;
                        s_cart6[5][elem] += db2;
                    }
                    __syncthreads();
                }
            }

            if (same_atom) {
                for (int ax = 0; ax < 3; ++ax) {
                    if (!need_a[ax]) continue;
                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        s_xform[0][elem] = s_cart6[ax][elem] + s_cart6[3 + ax][elem];
                    }
                    __syncthreads();

                    const double* s_ao = block_transform_2axis_scaled_device(
                        sa.l, sb.l,
                        static_cast<GpuAxisMode>(sa.axis_mode),
                        static_cast<GpuAxisMode>(sb.axis_mode),
                        prescale, *tables.fused_xform, s_xform[0], s_xform[1]);
                    const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                    const std::size_t plane_idx =
                        (xa - sub_c0) * static_cast<std::size_t>(ncomp) +
                        static_cast<std::size_t>(op);
                    store_1e_deriv1_pair_ao_block_device(
                        task.i, task.j, sa, sb, 1.0,
                        /*antisym_offdiag=*/false, nbf, s_ao,
                        d_out + plane_idx * plane_elems);
                    __syncthreads();
                }
            } else {
                for (int ax = 0; ax < 3; ++ax) {
                    if (need_a[ax]) {
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_xform[0][elem] = s_cart6[ax][elem];
                        }
                        __syncthreads();

                        const double* s_ao = block_transform_2axis_scaled_device(
                            sa.l, sb.l,
                            static_cast<GpuAxisMode>(sa.axis_mode),
                            static_cast<GpuAxisMode>(sb.axis_mode),
                            prescale, *tables.fused_xform, s_xform[0], s_xform[1]);
                        const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                        const std::size_t plane_idx =
                            (xa - sub_c0) * static_cast<std::size_t>(ncomp) +
                            static_cast<std::size_t>(op);
                        store_1e_deriv1_pair_ao_block_device(
                            task.i, task.j, sa, sb, 1.0,
                            /*antisym_offdiag=*/false, nbf, s_ao,
                            d_out + plane_idx * plane_elems);
                        __syncthreads();
                    }
                    if (need_b[ax]) {
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_xform[0][elem] = s_cart6[3 + ax][elem];
                        }
                        __syncthreads();

                        const double* s_ao = block_transform_2axis_scaled_device(
                            sa.l, sb.l,
                            static_cast<GpuAxisMode>(sa.axis_mode),
                            static_cast<GpuAxisMode>(sb.axis_mode),
                            prescale, *tables.fused_xform, s_xform[0], s_xform[1]);
                        const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                        const std::size_t plane_idx =
                            (xb - sub_c0) * static_cast<std::size_t>(ncomp) +
                            static_cast<std::size_t>(op);
                        store_1e_deriv1_pair_ao_block_device(
                            task.i, task.j, sa, sb, 1.0,
                            /*antisym_offdiag=*/false, nbf, s_ao,
                            d_out + plane_idx * plane_elems);
                        __syncthreads();
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1-body Kernel 3a/3b: Split `nuclear`-family (`IsOpVop=false`, `l <= 5`,
// `sub_nc <= 3`) & relativistic 4-component `opVop` (`IsOpVop=true`, `l <= 4`,
// `sub_nc == 1`) `d1` matrix assembly.
// Splitting `<bool IsOpVop>` isolates `opVop`'s register/stack footprint from
// the hot `nuclear` kernel and aliases `s_r_ab` over `s_E_raw`.
// Static shared memory: 34.00 KB (`nuclear`) / 26.02 KB (`opVop`).
// ---------------------------------------------------------------------------
template <bool IsOpVop>
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_opvop_deriv1_mat_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    std::size_t c_base,
    int sub_nc,
    const GpuOneBodyShell* __restrict__ shells,
    const GpuOneBodyPrim* __restrict__ prims,
    const GpuCharge1e* __restrict__ charges,
    const int* __restrict__ charge_atoms,
    std::size_t ncharges,
    std::size_t nbf,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    double* __restrict__ d_out_base)
{
    constexpr int kMaxSubNc = IsOpVop ? 1 : 3;
    constexpr int kNComp = IsOpVop ? 4 : 1;
    constexpr int kAccCap = IsOpVop ? 900 : 1350;

    __shared__ double s_cart_acc[kAccCap];
    __shared__ union {
        double E_raw[3][588];
        double r_ab[2][364];
    } s_work;
    __shared__ double s_R_sum[364];
    __shared__ double s_R_eff[kMaxSubNc][286];
    __shared__ double s_r000[13];
    __shared__ double s_pc[3];

    const int tid = static_cast<int>(threadIdx.x);
    const auto& H = *tables.hermite12;
    const std::size_t plane_elems = nbf * nbf;

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const OneBodyPairTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells[task.i];
        const GpuOneBodyShell sb = shells[task.j];
        if (sa.nprims <= 0 || sb.nprims <= 0 || ncharges == 0 || sub_nc <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int cart_sz = na * nb;
        const int X = (la <= lb) ? 0 : 1;
        const int atom_x = (X == 0) ? sa.atom : sb.atom;
        const int atom_y = (X == 0) ? sb.atom : sa.atom;

        int c_pulay[kMaxSubNc]{};
        bool has_y[kMaxSubNc]{};
        bool has_r_eff[kMaxSubNc]{};
        bool active_u[kMaxSubNc]{};
        bool need_r_sum = false;
        bool any_active = false;

        for (int u = 0; u < sub_nc; ++u) {
            const auto x = c_base + static_cast<std::size_t>(u);
            const int target_atom = static_cast<int>(x / 3u);
            const bool hx = (atom_x == target_atom);
            const bool hy = (atom_y == target_atom);
            c_pulay[u] = (hx ? 1 : 0) - (hy ? 1 : 0);
            has_y[u] = hy;
            if (c_pulay[u] != 0) need_r_sum = true;

            bool r_needed = false;
            for (std::size_t c = 0; c < ncharges; ++c) {
                const int ac = charge_atoms[c];
                if (hy ? (ac != target_atom) : (ac == target_atom)) {
                    r_needed = true;
                    break;
                }
            }
            has_r_eff[u] = r_needed;
            active_u[u] = (c_pulay[u] != 0) || r_needed;
            if (active_u[u]) any_active = true;
        }
        if (!any_active) continue;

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

        const int acc_elems = sub_nc * kNComp * cart_sz;
        for (int idx = tid; idx < acc_elems; idx += kOneBodyBlockThreads) {
            s_cart_acc[idx] = 0.0;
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
                const int imax_e = la + (IsOpVop ? 1 : 0) + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (IsOpVop ? 1 : 0) + (X == 1 ? 1 : 0);

                if (need_r_sum) {
                    for (int h = tid; h < nherm_ext; h += kOneBodyBlockThreads) {
                        s_R_sum[h] = 0.0;
                    }
                }
                for (int u = 0; u < sub_nc; ++u) {
                    if (has_r_eff[u]) {
                        for (int h = tid; h < nherm_0; h += kOneBodyBlockThreads) {
                            s_R_eff[u][h] = 0.0;
                        }
                    }
                }
                __syncthreads();

                // Warp 0 evaluates charge Hermite recurrences in `s_work.r_ab` first.
                if (tid < 32) {
                    const int lane = tid;
                    for (std::size_t c = 0; c < ncharges; ++c) {
                        const int ac = charge_atoms[c];
                        bool charge_used = need_r_sum;
                        if (!charge_used) {
                            for (int u = 0; u < sub_nc; ++u) {
                                const int target_atom =
                                    static_cast<int>((c_base + static_cast<std::size_t>(u)) / 3u);
                                if (has_r_eff[u] &&
                                    (has_y[u] ? (ac != target_atom) : (ac == target_atom))) {
                                    charge_used = true;
                                    break;
                                }
                            }
                        }
                        if (!charge_used) continue;

                        const GpuCharge1e ch = charges[c];
                        const double* R = eval_coulomb_1e_charge_r_warp_device(
                            L_ext, lane, zeta, wa_pos, wb_pos,
                            sa.center, sb.center, ch, rsh, tables,
                            s_r000, s_pc, s_work.r_ab[0], s_work.r_ab[1]);

                        if (need_r_sum) {
                            for (int h = lane; h < nherm_ext; h += 32) {
                                s_R_sum[h] += R[h];
                            }
                        }
                        for (int u = 0; u < sub_nc; ++u) {
                            if (!has_r_eff[u]) continue;
                            const auto x = c_base + static_cast<std::size_t>(u);
                            const int target_atom = static_cast<int>(x / 3u);
                            const int ax = static_cast<int>(x % 3u);
                            if (has_y[u]) {
                                if (ac != target_atom) {
                                    for (int h = lane; h < nherm_0; h += 32) {
                                        s_R_eff[u][h] += R[H.shift1[ax][h]];
                                    }
                                }
                            } else if (ac == target_atom) {
                                for (int h = lane; h < nherm_0; h += 32) {
                                    s_R_eff[u][h] -= R[H.shift1[ax][h]];
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();

                // Now build `s_work.E_raw[0..2]` over the dead `r_ab` storage.
                if (tid < 3) {
                    const int ax = tid;
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[ax], wa_pos * ab[ax], s_work.E_raw[ax]);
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
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        for (int u = 0; u < sub_nc; ++u) {
                            if (!active_u[u]) continue;
                            double val = 0.0;
                            if (has_r_eff[u]) {
                                val += eval_nuclear_elem_shifted_r_device(
                                    ca_c, cb_c, 0, 0, 0, 0, 0,
                                    s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                                    s_R_eff[u], H);
                            }
                            if (c_pulay[u] != 0) {
                                const int ax_d =
                                    static_cast<int>((c_base + static_cast<std::size_t>(u)) % 3u);
                                val += static_cast<double>(c_pulay[u]) *
                                       eval_nuclear_elem_shifted_r_device(
                                           ca_c, cb_c,
                                           ax_d == 0 ? 1 : 0, ax_d == 1 ? 1 : 0, ax_d == 2 ? 1 : 0,
                                           0, 0,
                                           s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                                           s_R_sum, H);
                            }
                            s_cart_acc[u * cart_sz + elem] =
                                std::fma(pref, val, s_cart_acc[u * cart_sz + elem]);
                        }
                    }
                } else {
                    const GpuOpVopDerivAxis1e px = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[0], wa_pos * ab[0]);
                    const GpuOpVopDerivAxis1e py = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[1], wa_pos * ab[1]);
                    const GpuOpVopDerivAxis1e pz = make_opvop_deriv_axis_device(
                        lb, X, 1, stride_t, alpha, beta, sigma, -wb_pos * ab[2], wa_pos * ab[2]);

                    const int ax_d = static_cast<int>(c_base % 3u);
                    const int dx_o = (ax_d == 0) ? 1 : 0;
                    const int dy_o = (ax_d == 1) ? 1 : 0;
                    const int dz_o = (ax_d == 2) ? 1 : 0;

                    for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                        const GpuCcaComp ca_c = gpu_cca_component(la, elem / nb);
                        const GpuCcaComp cb_c = gpu_cca_component(lb, elem % nb);
                        double out4[4]{0.0, 0.0, 0.0, 0.0};
                        if (has_r_eff[0]) {
                            double tmp4[4];
                            eval_opvop_elem4_shifted_r_device(
                                ca_c, cb_c, 0, 0, 0, 0, 0, pref,
                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                                s_R_eff[0], H, tmp4);
                            for (int m = 0; m < 4; ++m) out4[m] += tmp4[m];
                        }
                        if (c_pulay[0] != 0) {
                            double tmp4[4];
                            eval_opvop_elem4_shifted_r_device(
                                ca_c, cb_c, dx_o, dy_o, dz_o, 0, 0,
                                pref * static_cast<double>(c_pulay[0]),
                                s_work.E_raw[0], px, s_work.E_raw[1], py, s_work.E_raw[2], pz,
                                s_R_sum, H, tmp4);
                            for (int m = 0; m < 4; ++m) out4[m] += tmp4[m];
                        }
                        for (int m = 0; m < 4; ++m) {
                            s_cart_acc[m * cart_sz + elem] += out4[m];
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Reuse `s_work.E_raw[0]` and `s_work.E_raw[1]` (588 doubles each) for 2-axis transform.
        double* s_xform0 = s_work.E_raw[0];
        double* s_xform1 = s_work.E_raw[1];

        for (int u = 0; u < sub_nc; ++u) {
            if (!active_u[u]) continue;
            for (int m = 0; m < kNComp; ++m) {
                const double* src = s_cart_acc + (u * kNComp + m) * cart_sz;
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    s_xform0[elem] = src[elem];
                }
                __syncthreads();

                const double* s_ao = block_transform_2axis_scaled_device(
                    sa.l, sb.l,
                    static_cast<GpuAxisMode>(sa.axis_mode),
                    static_cast<GpuAxisMode>(sb.axis_mode),
                    prescale, *tables.fused_xform, s_xform0, s_xform1);
                const std::size_t plane_idx =
                    static_cast<std::size_t>(u * kNComp + m);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, 1.0,
                    /*antisym_offdiag=*/(IsOpVop && m > 0),
                    nbf, s_ao, d_out_base + plane_idx * plane_elems);
                __syncthreads();
            }
        }
    }
}

}  // namespace

}  // namespace detail

namespace {

void compute_1body_deriv1_matrices_coord_range_common(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    bool out_is_device,
    Workspace& ws,
    const int* charge_atoms,
    const char* kCaller)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);

    if (ev.braket() != BraKet::x_x) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::x_x");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    const Operator oper = ev.oper();
    const std::size_t ncomp = detail::one_body_base_ncomp(oper);
    if (ncomp == 0u) {
        throw std::logic_error(std::string(kCaller) + ": unsupported 1-electron operator");
    }

    const BasisContext& basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    if (!basis.same_shells(ket_basis) || basis.shell2atom() != ket_basis.shell2atom()) {
        throw std::invalid_argument(
            std::string(kCaller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }

    const int natoms = basis.natoms();
    const std::size_t ncoords_tot =
        detail::checked_mul_size(3u, static_cast<std::size_t>(std::max(0, natoms)), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    // Validate `charge_atoms` across all regimes (even empty coordinate range or nbf == 0)
    const bool is_nuc_or_opvop =
        (oper == Operator::nuclear || oper == Operator::erf_nuclear ||
         oper == Operator::erfc_nuclear || oper == Operator::erfx_nuclear ||
         oper == Operator::opVop);
    double nuc_full = 0.0, nuc_erf = 0.0, nuc_omega = 0.0;
    const GaussianCharge* raw_charges = nullptr;
    std::size_t ncharges = 0;
    if (is_nuc_or_opvop) {
        if (!ev.try_get_nuclear_params(nuc_full, nuc_erf, nuc_omega, raw_charges, ncharges)) {
            throw std::logic_error(std::string(kCaller) + ": failed to query nuclear parameters");
        }
        if (charge_atoms == nullptr) {
            if (ncharges != 0u && ncharges != static_cast<std::size_t>(std::max(0, natoms))) {
                throw std::invalid_argument(
                    std::string(kCaller) +
                    ": charge_atoms must be provided explicitly when ncharges != natoms");
            }
        } else {
            for (std::size_t c = 0; c < ncharges; ++c) {
                if (charge_atoms[c] >= natoms) {
                    throw std::invalid_argument(
                        std::string(kCaller) + ": charge_atoms entry out of range [0, natoms)");
                }
            }
        }
    } else if (charge_atoms != nullptr) {
        throw std::invalid_argument(
            std::string(kCaller) + ": charge_atoms must be null for charge-independent operators");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul_size(nbf, nbf, kCaller);
    const std::size_t per_coord_elems = detail::checked_mul_size(ncomp, mat_elems, kCaller);
    const std::size_t total_out_elems =
        detail::checked_mul_size(ncoords_sub, per_coord_elems, kCaller);

    if (total_out_elems > 0) {
        if (deriv_matrices_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null deriv_matrices_out buffer");
        }
        if (out_is_device) {
            detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
            LIBAOINT_CUDA_CHECK(cudaMemsetAsync(
                deriv_matrices_out, 0, total_out_elems * sizeof(double), ws_impl.stream));
        } else {
            std::fill_n(deriv_matrices_out, total_out_elems, 0.0);
        }
    }
    if (total_out_elems == 0) return;

    // Validate angular momentum limits (`l <= 5`, `opVop` `l <= 4`)
    const int max_l_basis = basis.max_l();
    const int l_cap =
        (oper == Operator::opVop) ? (LIBAOINT_MAX_AM - 2) : (LIBAOINT_MAX_AM - 1);
    if (oper != Operator::overlap && oper != Operator::kinetic) {
        if (max_l_basis > l_cap) {
            throw lmax_exceeded(
                kCaller,
                static_cast<std::size_t>(std::max(0, l_cap + 1)),
                static_cast<std::size_t>(max_l_basis));
        }
    } else if (max_l_basis > LIBAOINT_MAX_AM) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM + 1),
            static_cast<std::size_t>(max_l_basis));
    }

    const double prescale = ev.prescaled_by();
    if (ev.is_zero_operator() || !(std::abs(prescale) > 0.0)) return;

    detail::GpuRshParams rsh{};
    if (is_nuc_or_opvop) {
        rsh = detail::GpuRshParams::from_scales(nuc_full, nuc_erf, nuc_omega);
        if (ncharges == 0 || rsh.is_zero()) return;
    }

    std::array<double, 3> mp_origin{{0.0, 0.0, 0.0}};
    const bool is_multipole =
        (oper == Operator::emultipole1 || oper == Operator::emultipole2 ||
         oper == Operator::emultipole3 || oper == Operator::sphemultipole);
    if (is_multipole) {
        (void)ev.try_get_multipole_origin(mp_origin);
    }

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& cache = ws_impl.one_body_cache_a;
    cache.prepare(
        basis,
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        stream);

    const int nsh = cache.nshells;
    std::vector<detail::OneBodyPairTask> tasks;
    tasks.reserve(static_cast<std::size_t>(nsh) * static_cast<std::size_t>(nsh + 1) / 2u);

    for (int i = 0; i < nsh; ++i) {
        const auto& sa = cache.host_shells[static_cast<std::size_t>(i)];
        if (sa.nprims <= 0) continue;
        for (int j = 0; j <= i; ++j) {
            const auto& sb = cache.host_shells[static_cast<std::size_t>(j)];
            if (sb.nprims <= 0) continue;

            if (oper == Operator::overlap || oper == Operator::kinetic) {
                if (std::min(sa.l, sb.l) > l_cap) {
                    throw lmax_exceeded(
                        kCaller,
                        static_cast<std::size_t>(std::max(0, l_cap + 1)),
                        static_cast<std::size_t>(std::min(sa.l, sb.l)));
                }
                if (sa.atom == sb.atom) continue;
            } else if (is_multipole && sa.atom < 0 && sb.atom < 0) {
                continue;
            }

            detail::OneBodyPairTask t{};
            t.i = i;
            t.j = j;
            tasks.push_back(t);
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

    detail::GpuScratchScope scope(ws_impl.scratch_arena, stream);
    int* d_charge_atoms = is_nuc_or_opvop
        ? scope.upload(active_charge_atoms.data(), active_charge_atoms.size())
        : nullptr;
    detail::OneBodyPairTask* d_tasks = scope.upload(tasks.data(), tasks.size());

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const unsigned int grid =
        std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
    const int num_tasks = static_cast<int>(tasks.size());

    // Bounded 256 MB VRAM coordinate sub-windowing on host output (`32M` doubles = 256 MB);
    // direct single-window stream-ordered write when `out_is_device == true`.
    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win = out_is_device
        ? std::max<std::size_t>(1u, coord_end - coord_begin)
        : std::max<std::size_t>(1u, kMaxDeviceOutDoubles / per_coord_elems);
    double* d_win_buf = out_is_device
        ? nullptr
        : scope.alloc<double>(
              std::min(coords_per_win, coord_end - coord_begin) * per_coord_elems);

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * per_coord_elems;
        double* d_win_out = out_is_device
            ? (deriv_matrices_out + (sub_c0 - coord_begin) * per_coord_elems)
            : d_win_buf;
        if (!out_is_device) {
            scope.memset_zero(d_win_out, win_elems);
        }

        if (oper == Operator::overlap || oper == Operator::kinetic) {
            detail::one_body_ovlp_kin_deriv1_mat_kernel<<<
                grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                d_tasks, num_tasks, oper == Operator::kinetic,
                sub_c0, sub_c1, cache.d_shells.data(), cache.d_prims.data(),
                nbf, prescale, tables_view, d_win_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else if (is_multipole) {
            const int order =
                (oper == Operator::emultipole1) ? 1
              : (oper == Operator::emultipole2) ? 2
              : (oper == Operator::emultipole3) ? 3 : 4;
            detail::one_body_multipole_deriv1_mat_kernel<<<
                grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                d_tasks, num_tasks, order, oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                sub_c0, sub_c1, cache.d_shells.data(), cache.d_prims.data(),
                nbf, prescale, tables_view, d_win_out);
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else if (oper == Operator::opVop) {
            for (std::size_t c_base = sub_c0; c_base < sub_c1; ++c_base) {
                detail::one_body_nuclear_opvop_deriv1_mat_kernel<true><<<
                    grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, c_base, 1,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    nbf, rsh, prescale, tables_view,
                    d_win_out + (c_base - sub_c0) * per_coord_elems);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        } else {
            for (std::size_t c_base = sub_c0; c_base < sub_c1; c_base += 3u) {
                const int sub_nc = static_cast<int>(std::min<std::size_t>(3u, sub_c1 - c_base));
                detail::one_body_nuclear_opvop_deriv1_mat_kernel<false><<<
                    grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                    d_tasks, num_tasks, c_base, sub_nc,
                    cache.d_shells.data(), cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(), d_charge_atoms,
                    ws_impl.charge_cache.active_ncharges,
                    nbf, rsh, prescale, tables_view,
                    d_win_out + (c_base - sub_c0) * per_coord_elems);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        if (!out_is_device) {
            scope.copy_d2h(
                deriv_matrices_out + (sub_c0 - coord_begin) * per_coord_elems,
                d_win_out, win_elems);
        }
    }

    if (!out_is_device) {
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
}

}  // namespace

void compute_1body_deriv1_matrices(
    const Evaluator& ev,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    compute_1body_deriv1_matrices_coord_range_common(
        ev, 0u, ncoords, deriv_matrices_out, /*out_is_device=*/false, ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices");
}

void compute_1body_deriv1_matrices_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    compute_1body_deriv1_matrices_coord_range_common(
        ev, coord_begin, coord_end, deriv_matrices_out, /*out_is_device=*/false,
        ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices_coord_range");
}

void compute_1body_deriv1_matrices_device(
    const Evaluator& ev,
    double* d_deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    compute_1body_deriv1_matrices_coord_range_common(
        ev, 0u, ncoords, d_deriv_matrices_out, /*out_is_device=*/true, ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices_device");
}

void compute_1body_deriv1_matrices_coord_range_device(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* d_deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    compute_1body_deriv1_matrices_coord_range_common(
        ev, coord_begin, coord_end, d_deriv_matrices_out, /*out_is_device=*/true,
        ws, charge_atoms,
        "libaoint::gpu::compute_1body_deriv1_matrices_coord_range_device");
}

}  // namespace libaoint::gpu
