// SPDX-License-Identifier: Apache-2.0
//
// CUDA GPU drivers for CPHF / CPKS and analytical vibrational Hessian 1st
// nuclear derivative skeleton AO matrix assembly:
//   - `gpu::compute_1body_deriv1_matrices*` across all 11 1-electron operators
//     (`BraKet::x_x`, `deriv_order == 1`, `l <= 5`, `opVop` `l <= 4`)
//   - `gpu::contract_fock_deriv1*` for 4-centre 2-electron skeleton Coulomb
//     and Exchange derivative matrices (`BraKet::xx_xx`, `deriv_order == 1`,
//     `l <= 5`, with `FallbackPolicy::cpu_fallback` delegation for non-Coulomb
//     operators).

#include "libaoint/gpu/contraction.h"

#include "libaoint/config.h"
#include "libaoint/schwarz.h"

#include "cphf_deriv1_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

std::size_t checked_mul_cphf(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

bool is_exact_symmetric_host_matrix_cphf(const double* D, std::size_t nbf) noexcept
{
    for (std::size_t p = 0; p < nbf; ++p) {
        const double* row_p = D + p * nbf;
        for (std::size_t q = p + 1; q < nbf; ++q) {
            if (row_p[q] != D[q * nbf + p]) return false;
        }
    }
    return true;
}

bool host_buffers_overlap_cphf(
    const double* a, std::size_t na,
    const double* b, std::size_t nb) noexcept
{
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) return false;
    std::less<const double*> lt{};
    return lt(b, a + na) && lt(a, b + nb);
}

void validate_shell_block_norms_cphf(const ShellBlockNorms& dn, const char* caller)
{
    auto ok = [](double v) noexcept { return std::isfinite(v) && v >= 0.0; };
    if (!ok(dn.global_max) || !ok(dn.global_l1_max)) {
        throw std::invalid_argument(
            std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
    }
    auto check_vec = [&](const std::vector<double>& vec) {
        for (const double v : vec) {
            if (!ok(v)) {
                throw std::invalid_argument(
                    std::string(caller) + ": ShellBlockNorms contains negative or non-finite values");
            }
        }
    };
    check_vec(dn.pair_max);
    check_vec(dn.pair_l1);
    check_vec(dn.row_max);
    check_vec(dn.row_l1_max);
}

std::size_t cphf_one_body_base_ncomp(Operator oper)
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
// 1-body Kernel 1: `overlap` & `kinetic` `d1` matrix assembly
// Static shared memory: `(3*441 + 4*3*49 + 441) * 8` = 18,816 B (18.38 KB < 48 KB).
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
    __shared__ double s_dA_cart[3][441];
    __shared__ double s_1d[4][3][7][7];  // [0]=S0, [1]=S1, [2]=D0, [3]=D1 (588 doubles >= 441)
    __shared__ double s_xform[441];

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
        const int kin_extra = is_kinetic ? 1 : 0;
        const int imax = la + (X == 0 ? 1 : 0);
        const int jmax = lb + (X == 1 ? 1 : 0);
        const int imax_s = imax + kin_extra;
        const int jmax_s = jmax + kin_extra;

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
                    const double sigma = 0.5 * inv_z;
                    const double mu = alpha * beta * inv_z;
                    const double two_a = 2.0 * alpha;
                    const double two_b = 2.0 * beta;
                    const double four_ab = two_a * two_b;
                    const double two_aX = (X == 0) ? two_a : two_b;
                    const double xpa = (-beta * inv_z) * ab[ax];
                    const double xpb = (alpha * inv_z) * ab[ax];

                    double s_ov[9][9];
                    compute_overlap_1d_device<9>(imax_s, jmax_s, sigma, xpa, xpb, s_ov);

                    for (int i = 0; i <= la; ++i) {
                        for (int j = 0; j <= lb; ++j) {
                            s_1d[0][ax][i][j] = s_ov[i][j];
                            if (X == 0) {
                                double v1 = two_aX * s_ov[i + 1][j];
                                if (i > 0) v1 -= static_cast<double>(i) * s_ov[i - 1][j];
                                s_1d[1][ax][i][j] = v1;
                            } else {
                                double v1 = two_aX * s_ov[i][j + 1];
                                if (j > 0) v1 -= static_cast<double>(j) * s_ov[i][j - 1];
                                s_1d[1][ax][i][j] = v1;
                            }
                        }
                    }

                    if (is_kinetic) {
                        double d_raw[8][8];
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
                                s_1d[2][ax][i][j] = d_raw[i][j];
                                if (X == 0) {
                                    double v1 = two_aX * d_raw[i + 1][j];
                                    if (i > 0) v1 -= static_cast<double>(i) * d_raw[i - 1][j];
                                    s_1d[3][ax][i][j] = v1;
                                } else {
                                    double v1 = two_aX * d_raw[i][j + 1];
                                    if (j > 0) v1 -= static_cast<double>(j) * d_raw[i][j - 1];
                                    s_1d[3][ax][i][j] = v1;
                                }
                            }
                        }
                        const double g = (X == 0) ? (two_a * xpa) : (two_b * xpb);
                        const double g2 = g * g;
                        s_1d[2][ax][0][0] = 2.0 * mu - g2;
                        s_1d[3][ax][0][0] = g * (6.0 * mu - g2);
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

        double* s_buf0 = &s_1d[0][0][0][0];  // 588 doubles >= 441
        for (int ax = 0; ax < 3; ++ax) {
            if (!need_a[ax] && !need_b[ax]) continue;
            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                s_buf0[elem] = s_dA_cart[ax][elem];
            }
            __syncthreads();

            double rem_scale = 1.0;
            const double* s_ao = transform_1e_pair_2axis_block_device(
                sa, sb, 1.0, *tables.fused_xform, s_buf0, s_xform, rem_scale);

            if (need_a[ax]) {
                const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, prescale * rem_scale,
                    /*antisym_offdiag=*/false, nbf, s_ao,
                    d_out + (xa - sub_c0) * plane_elems);
            }
            if (need_b[ax]) {
                const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, -prescale * rem_scale,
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
                        double da0 = 0.0, da1 = 0.0, da2 = 0.0;
                        double db0 = 0.0, db1 = 0.0, db2 = 0.0;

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

                    double rem_scale = 1.0;
                    const double* s_ao = transform_1e_pair_2axis_block_device(
                        sa, sb, prescale, *tables.fused_xform,
                        s_xform[0], s_xform[1], rem_scale);
                    const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                    const std::size_t plane_idx =
                        (xa - sub_c0) * static_cast<std::size_t>(ncomp) +
                        static_cast<std::size_t>(op);
                    store_1e_deriv1_pair_ao_block_device(
                        task.i, task.j, sa, sb, rem_scale,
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

                        double rem_scale = 1.0;
                        const double* s_ao = transform_1e_pair_2axis_block_device(
                            sa, sb, prescale, *tables.fused_xform,
                            s_xform[0], s_xform[1], rem_scale);
                        const auto xa = static_cast<std::size_t>(3 * sa.atom + ax);
                        const std::size_t plane_idx =
                            (xa - sub_c0) * static_cast<std::size_t>(ncomp) +
                            static_cast<std::size_t>(op);
                        store_1e_deriv1_pair_ao_block_device(
                            task.i, task.j, sa, sb, rem_scale,
                            /*antisym_offdiag=*/false, nbf, s_ao,
                            d_out + plane_idx * plane_elems);
                        __syncthreads();
                    }
                    if (need_b[ax]) {
                        for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                            s_xform[0][elem] = s_cart6[3 + ax][elem];
                        }
                        __syncthreads();

                        double rem_scale = 1.0;
                        const double* s_ao = transform_1e_pair_2axis_block_device(
                            sa, sb, prescale, *tables.fused_xform,
                            s_xform[0], s_xform[1], rem_scale);
                        const auto xb = static_cast<std::size_t>(3 * sb.atom + ax);
                        const std::size_t plane_idx =
                            (xb - sub_c0) * static_cast<std::size_t>(ncomp) +
                            static_cast<std::size_t>(op);
                        store_1e_deriv1_pair_ao_block_device(
                            task.i, task.j, sa, sb, rem_scale,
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
// 1-body Kernel 3: `nuclear`-family (`l <= 5`, `sub_nc <= 3`) & relativistic
// 4-component `opVop` (`l <= 4`, `sub_nc == 1`) `d1` matrix assembly.
// Static shared memory: `(1350 + 3*588 + 364 + 3*286 + 2*364 + 13 + 3) * 8`
// = 40,640 B (39.69 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_opvop_deriv1_mat_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_opvop,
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
    __shared__ double s_cart_acc[1350];
    __shared__ double s_E_raw[3][588];
    __shared__ double s_R_sum[364];
    __shared__ double s_R_eff[3][286];
    __shared__ double s_r_ab[2][364];
    __shared__ double s_r000[13];
    __shared__ double s_pc[3];

    const int tid = static_cast<int>(threadIdx.x);
    const int ncomp = is_opvop ? 4 : 1;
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

        int c_pulay[3]{0, 0, 0};
        bool has_y[3]{false, false, false};
        bool has_r_eff[3]{false, false, false};
        bool active_u[3]{false, false, false};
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

        const int acc_elems = sub_nc * ncomp * cart_sz;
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
                const int imax_e = la + (is_opvop ? 1 : 0) + (X == 0 ? 1 : 0);
                const int jmax_e = lb + (is_opvop ? 1 : 0) + (X == 1 ? 1 : 0);

                if (tid < 3) {
                    const int ax = tid;
                    compute_e_coeffs_1d_device(
                        imax_e, jmax_e, stride_t, sigma,
                        -wb_pos * ab[ax], wa_pos * ab[ax], s_E_raw[ax]);
                }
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

                // Warp 0 evaluates charge Hermite recurrences in shared memory
                // (`0 B` local-memory spill, `0` floating-point atomics).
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
                            s_r000, s_pc, s_r_ab[0], s_r_ab[1]);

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

                if (!is_opvop) {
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
                            const int ax_d =
                                static_cast<int>((c_base + static_cast<std::size_t>(u)) % 3u);
                            const double val = contract_nuclear_deriv1_elem_from_r_device(
                                ca_c, cb_c, ax_d, c_pulay[u], has_r_eff[u],
                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz,
                                s_R_sum, s_R_eff[u], H);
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
                            accumulate_opvop_deriv1_elem4_from_r_device(
                                ca_c, cb_c, 0, 0, 0, pref,
                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz,
                                s_R_eff[0], H, out4);
                        }
                        if (c_pulay[0] != 0) {
                            accumulate_opvop_deriv1_elem4_from_r_device(
                                ca_c, cb_c, dx_o, dy_o, dz_o,
                                pref * static_cast<double>(c_pulay[0]),
                                s_E_raw[0], px, s_E_raw[1], py, s_E_raw[2], pz,
                                s_R_sum, H, out4);
                        }
                        for (int m = 0; m < 4; ++m) {
                            s_cart_acc[m * cart_sz + elem] += out4[m];
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Reuse `s_E_raw[0]` (588 doubles) and `s_E_raw[1]` (588 doubles) for 2-axis transform.
        double* s_xform0 = s_E_raw[0];
        double* s_xform1 = s_E_raw[1];

        for (int u = 0; u < sub_nc; ++u) {
            if (!active_u[u]) continue;
            for (int m = 0; m < ncomp; ++m) {
                const double* src = s_cart_acc + (u * ncomp + m) * cart_sz;
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    s_xform0[elem] = src[elem];
                }
                __syncthreads();

                double rem_scale = 1.0;
                const double* s_ao = transform_1e_pair_2axis_block_device(
                    sa, sb, prescale, *tables.fused_xform,
                    s_xform0, s_xform1, rem_scale);
                const std::size_t plane_idx =
                    static_cast<std::size_t>(u * ncomp + m);
                store_1e_deriv1_pair_ao_block_device(
                    task.i, task.j, sa, sb, rem_scale,
                    /*antisym_offdiag=*/(is_opvop && m > 0),
                    nbf, s_ao, d_out_base + plane_idx * plane_elems);
                __syncthreads();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 4: DSchwarz-`d1` + coordinate-window quartet screening
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_screen_bucket_window_kernel(
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    int bra_bucket_off,
    int bra_win_begin,
    int bra_win_count,
    int ket_bucket_off,
    int ket_win_begin,
    int ket_win_count,
    std::size_t sub_c0,
    std::size_t sub_c1,
    int nshells,
    const double* __restrict__ pair_l1,
    const double* __restrict__ row_l1_max,
    double global_l1_max,
    bool want_j,
    bool want_k,
    bool use_schwarz_d1,
    double third_eff_cutoff,
    double abs_ps,
    double ket_bucket_max_s0,
    double ket_bucket_max_s1,
    QuartetTask* __restrict__ tasks_out,
    unsigned int* __restrict__ task_count)
{
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = bra_win_count * ket_win_count;
    if (idx >= total) return;

    const int b_rel = idx / ket_win_count;
    const int k_rel = idx % ket_win_count;
    const int bp_idx = bra_bucket_off + bra_win_begin + b_rel;
    const int kp_idx = ket_bucket_off + ket_win_begin + k_rel;

    const GpuShellPairEntry bp = shell_pairs[bp_idx];
    const GpuShellPairEntry kp = shell_pairs[kp_idx];
    if (kp.tri_idx > bp.tri_idx) return;

    const int ai = shells[bp.i].atom;
    const int aj = shells[bp.j].atom;
    const int ak = shells[kp.i].atom;
    const int al = shells[kp.j].atom;
    if (ai >= 0 && ai == aj && ai == ak && ai == al) return;

    const int atoms[4] = {ai, aj, ak, al};
    bool any_in_win = false;
    for (int pos = 0; pos < 4; ++pos) {
        const int a = atoms[pos];
        if (a >= 0) {
            const auto c_lo = static_cast<std::size_t>(3 * a);
            const auto c_hi = c_lo + 3u;
            if (c_hi > sub_c0 && c_lo < sub_c1) {
                any_in_win = true;
                break;
            }
        }
    }
    if (!any_in_win) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double bra_d_max = gpu_fock_bra_bound(
            bp.i, bp.j, nshells, row_l1_max, global_l1_max, want_j, want_k);
        if (!(bra_d_max > 0.0)) return;
        const double b_cand1 = bp.max_d1_norm * ket_bucket_max_s0;
        const double b_cand2 = bp.schwarz_norm * ket_bucket_max_s1;
        const double bra_max_d1 = (b_cand1 > b_cand2) ? b_cand1 : b_cand2;
        if (bra_max_d1 * abs_ps * bra_d_max < third_eff_cutoff) return;
    }

    const double dfac = gpu_fock_quartet_factor(
        bp.i, bp.j, kp.i, kp.j, nshells, pair_l1, want_j, want_k);
    if (!(dfac > 0.0)) return;

    if (use_schwarz_d1 && third_eff_cutoff > 0.0) {
        const double c1 = bp.max_d1_norm * kp.schwarz_norm;
        const double c2 = bp.schwarz_norm * kp.max_d1_norm;
        const double q_bound_d1 = (c1 > c2) ? c1 : c2;
        if (q_bound_d1 * abs_ps * dfac < third_eff_cutoff) return;
    }

    const unsigned int dst = gpu_atomic_add_u32(task_count, 1u);
    tasks_out[dst] = QuartetTask{
        static_cast<std::uint32_t>(bp_idx),
        static_cast<std::uint32_t>(kp_idx),
    };
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 5: Tier-1 (`L_total <= 2`, 1 thread = 1 quartet)
// `ncart_4 <= 9`, `vrr_vol <= 24`, static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void fock_deriv1_tier1_kernel(
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out)
{
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int n_tasks = *d_num_tasks;
    if (tid >= n_tasks) return;

    double cart_loc[9 * 9];
    double xform_loc[2 * 9];
    double vrr_loc[3 * 24];

    const QuartetTask task = tasks[tid];
    eval_and_scatter_fock_deriv1_quartet_serial_device(
        shell_pairs[task.bra_pair_idx],
        shell_pairs[task.ket_pair_idx],
        shells, prim_pairs, rsh, prescale, tables,
        nbf, sub_c0, sub_c1, D, d_is_sym,
        cart_loc, xform_loc, vrr_loc,
        J_sub_out, K_sub_out);
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 6: Tier-2 (`L_total > 2, l <= 5`, 1 block = 1 quartet)
// Static shared memory: `3 * 1365 * 8 + 44 * 8 + 4` = 33,116 B (32.34 KB < 48 KB).
// ---------------------------------------------------------------------------
__device__ void scatter_fock_deriv1_ao_block_128_device(
    const GpuShellData& si,
    const GpuShellData& sj,
    const GpuShellData& sk,
    const GpuShellData& sl,
    double scale,
    std::size_t nbf,
    const double* __restrict__ ao_tensor,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ s_j_ab,
    double* __restrict__ J_plane,
    double* __restrict__ K_plane) noexcept
{
    const int d0 = si.dim_out;
    const int d1 = sj.dim_out;
    const int d2 = sk.dim_out;
    const int d3 = sl.dim_out;
    const int out_ab = d0 * d1;
    const int out_cd = d2 * d3;
    const int total_out = out_ab * out_cd;

    const auto off_i = static_cast<std::size_t>(si.bf_offset);
    const auto off_j = static_cast<std::size_t>(sj.bf_offset);
    const auto off_k = static_cast<std::size_t>(sk.bf_offset);
    const auto off_l = static_cast<std::size_t>(sl.bf_offset);

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            s_j_ab[ab] = 0.0;
        }
    }
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += kCphfFockTier2Threads) {
        const double g = scale * ao_tensor[idx];
        if (g == 0.0) continue;

        const int ab = idx / out_cd;
        const int cd = idx % out_cd;
        const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
        const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
        const std::size_t kap = off_k + static_cast<std::size_t>(cd / d3);
        const std::size_t lam = off_l + static_cast<std::size_t>(cd % d3);

        if (J_plane != nullptr) {
            const double d_ij_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + mu * nbf + nu))
                         : (gpu_ldg(D + mu * nbf + nu) + gpu_ldg(D + nu * nbf + mu));
            const double d_kl_sum =
                d_is_sym ? (2.0 * gpu_ldg(D + kap * nbf + lam))
                         : (gpu_ldg(D + kap * nbf + lam) + gpu_ldg(D + lam * nbf + kap));
            gpu_atomic_add_f64(s_j_ab + ab, g * d_kl_sum);
            gpu_atomic_add_f64(J_plane + kap * nbf + lam, g * d_ij_sum);
        }

        if (K_plane != nullptr) {
            gpu_atomic_add_f64(K_plane + mu * nbf + kap, g * gpu_ldg(D + nu * nbf + lam));
            gpu_atomic_add_f64(K_plane + nu * nbf + kap, g * gpu_ldg(D + mu * nbf + lam));
            gpu_atomic_add_f64(K_plane + mu * nbf + lam, g * gpu_ldg(D + nu * nbf + kap));
            gpu_atomic_add_f64(K_plane + nu * nbf + lam, g * gpu_ldg(D + mu * nbf + kap));
            if (!d_is_sym) {
                gpu_atomic_add_f64(K_plane + kap * nbf + mu, g * gpu_ldg(D + lam * nbf + nu));
                gpu_atomic_add_f64(K_plane + lam * nbf + mu, g * gpu_ldg(D + kap * nbf + nu));
                gpu_atomic_add_f64(K_plane + kap * nbf + nu, g * gpu_ldg(D + lam * nbf + mu));
                gpu_atomic_add_f64(K_plane + lam * nbf + nu, g * gpu_ldg(D + kap * nbf + mu));
            }
        }
    }
    __syncthreads();

    if (J_plane != nullptr) {
        for (int ab = static_cast<int>(threadIdx.x); ab < out_ab; ab += kCphfFockTier2Threads) {
            const double v = s_j_ab[ab];
            if (v != 0.0) {
                const std::size_t mu = off_i + static_cast<std::size_t>(ab / d1);
                const std::size_t nu = off_j + static_cast<std::size_t>(ab % d1);
                gpu_atomic_add_f64(J_plane + mu * nbf + nu, v);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kCphfFockTier2Threads) void fock_deriv1_tier2_kernel(
    int la, int lb, int lc, int ld,
    const QuartetTask* __restrict__ tasks,
    const unsigned int* __restrict__ d_num_tasks,
    const GpuShellPairEntry* __restrict__ shell_pairs,
    const GpuShellData* __restrict__ shells,
    const GpuRysPreparedPair* __restrict__ prim_pairs,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf,
    std::size_t sub_c0,
    std::size_t sub_c1,
    const double* __restrict__ D,
    bool d_is_sym,
    double* __restrict__ J_sub_out,
    double* __restrict__ K_sub_out,
    std::size_t block_cart_stride,
    std::size_t block_xform_stride,
    double* __restrict__ global_cart_scratch,
    double* __restrict__ global_xform_scratch,
    double* __restrict__ global_vrr_scratch)
{
    __shared__ double s_vrr[3 * kCphfFockSharedVrrMaxAxis];
    __shared__ double s_t2[2 * 11];
    __shared__ double s_pw[2 * 11];
    __shared__ int s_total_roots;

    const unsigned int n_tasks = *d_num_tasks;
    if (n_tasks == 0) return;

    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const int nc = gpu_ncart(lc);
    const int nd = gpu_ncart(ld);
    const int nCD = nc * nd;
    const int nBCD = nb * nCD;
    const int ncart_4 = na * nBCD;
    const int nroots = (la + lb + lc + ld + 1) / 2 + 1;
    const std::size_t mat_elems = nbf * nbf;

    double* block_cart =
        global_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_cart_stride;
    double* block_xform =
        global_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_xform_stride;
    double* xform_tmp = block_xform;
    double* ao_skip = block_xform + ncart_4;

    for (unsigned int t_idx = blockIdx.x; t_idx < n_tasks; t_idx += gridDim.x) {
        const QuartetTask task = tasks[t_idx];
        const GpuShellPairEntry bp_entry = shell_pairs[task.bra_pair_idx];
        const GpuShellPairEntry kp_entry = shell_pairs[task.ket_pair_idx];

        const int i = bp_entry.i;
        const int j = bp_entry.j;
        const int k = kp_entry.i;
        const int l = kp_entry.j;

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
        bool any_axis_needed = false;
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
                if (need_ao_kept[s][ax]) any_axis_needed = true;
            }
        }
        if (!any_axis_needed) continue;

        const int la_ext = la + static_cast<int>(plan.ext_pos[0]);
        const int lb_ext = lb + static_cast<int>(plan.ext_pos[1]);
        const int lc_ext = lc + static_cast<int>(plan.ext_pos[2]);
        const int ld_ext = ld + static_cast<int>(plan.ext_pos[3]);

        const int s_j = la_ext + 1;
        const int s_k = (lb_ext + 1) * s_j;
        const int s_l = (lc_ext + 1) * s_k;
        const int vrr_vol = (ld_ext + 1) * s_l;
        const int step_pos[4] = {1, s_j, s_k, s_l};

        double* vrr_base =
            (vrr_vol <= kCphfFockSharedVrrMaxAxis)
                ? s_vrr
                : (global_vrr_scratch + static_cast<std::size_t>(blockIdx.x) * 3u * 2058u);
        double* vrr_x = vrr_base;
        double* vrr_y = vrr_base + vrr_vol;
        double* vrr_z = vrr_base + 2 * vrr_vol;

        const int cart_kept_elems = 3 * n_kept * ncart_4;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < cart_kept_elems;
             idx += kCphfFockTier2Threads) {
            block_cart[idx] = 0.0;
        }
        __syncthreads();

        const GpuRysPreparedPair* bra_pp = prim_pairs + bp_entry.prim_pair_offset;
        const GpuRysPreparedPair* ket_pp = prim_pairs + kp_entry.prim_pair_offset;

        for (int ib = 0; ib < bp_entry.nprim_pairs; ++ib) {
            const GpuRysPreparedPair bp = bra_pp[ib];
            for (int ik = 0; ik < kp_entry.nprim_pairs; ++ik) {
                const GpuRysPreparedPair kp = ket_pp[ik];
                const double two_a[4] = {
                    bp.two_alpha_a, bp.two_alpha_b,
                    kp.two_alpha_a, kp.two_alpha_b,
                };
                const double pqx = bp.center[0] - kp.center[0];
                const double pqy = bp.center[1] - kp.center[1];
                const double pqz = bp.center[2] - kp.center[2];
                const double ex41 = 1.0 / (bp.zeta + kp.zeta);
                const double rho = bp.zeta * kp.zeta * ex41;
                const double base_pref = kGpuTwoPi52 * bp.pref * kp.pref * std::sqrt(ex41);
                const double T = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

                if (threadIdx.x == 0) {
                    s_total_roots = fill_rys_rsh_roots_device(
                        nroots, T, rho, base_pref, rsh, tables, s_t2, s_pw);
                }
                __syncthreads();

                const int total_roots = s_total_roots;
                const double ex41h = 0.5 * ex41;
                const double b10t = bp.zeta * kp.half_inv * ex41;
                const double bp01t = kp.zeta * bp.half_inv * ex41;
                const double cx[3] = {
                    bp.zeta * pqx * ex41,
                    bp.zeta * pqy * ex41,
                    bp.zeta * pqz * ex41,
                };
                const double cpx[3] = {
                    kp.zeta * pqx * ex41,
                    kp.zeta * pqy * ex41,
                    kp.zeta * pqz * ex41,
                };

                for (int r = 0; r < total_roots; ++r) {
                    if (threadIdx.x < 3u) {
                        const int ax = static_cast<int>(threadIdx.x);
                        const double tr = s_t2[r];
                        const double b00 = ex41h * tr;
                        const double b10 = std::fma(-b10t, tr, kp.half_inv);
                        const double bp01 = std::fma(-bp01t, tr, bp.half_inv);
                        const double seed = (ax == 1) ? s_pw[r] : 1.0;
                        double* axis_dst = (ax == 0) ? vrr_x : ((ax == 1) ? vrr_y : vrr_z);
                        build_rys_vrr_1d_device(
                            la_ext, lb_ext, lc_ext, ld_ext, seed,
                            std::fma(cx[ax], tr, kp.minus_first[ax]),
                            std::fma(cx[ax], tr, kp.minus_second[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_first[ax]),
                            std::fma(-cpx[ax], tr, bp.minus_second[ax]),
                            b10, b00, bp01, axis_dst);
                    }
                    __syncthreads();

                    for (int out_idx = static_cast<int>(threadIdx.x);
                         out_idx < ncart_4;
                         out_idx += kCphfFockTier2Threads) {
                        const int ia = out_idx / nBCD;
                        const int rem1 = out_idx % nBCD;
                        const int ib_c = rem1 / nCD;
                        const int rem2 = rem1 % nCD;
                        const int ic = rem2 / nd;
                        const int id = rem2 % nd;

                        const GpuCcaComp ca = gpu_cca_component(la, ia);
                        const GpuCcaComp cb = gpu_cca_component(lb, ib_c);
                        const GpuCcaComp cc = gpu_cca_component(lc, ic);
                        const GpuCcaComp cd = gpu_cca_component(ld, id);

                        const int ex = cd.lx * s_l + cc.lx * s_k + cb.lx * s_j + ca.lx;
                        const int ey = cd.ly * s_l + cc.ly * s_k + cb.ly * s_j + ca.ly;
                        const int ez = cd.lz * s_l + cc.lz * s_k + cb.lz * s_j + ca.lz;
                        const int pw_x[4] = {ca.lx, cb.lx, cc.lx, cd.lx};
                        const int pw_y[4] = {ca.ly, cb.ly, cc.ly, cd.ly};
                        const int pw_z[4] = {ca.lz, cb.lz, cc.lz, cd.lz};

                        const double ix0 = vrr_x[ex];
                        const double iy0 = vrr_y[ey];
                        const double iz0 = vrr_z[ez];

                        for (int m = 0; m < plan.n_act_pos; ++m) {
                            const int pos = plan.act_pos[m];
                            const int slot = plan.act_slot[m];
                            const int st = step_pos[pos];
                            const double ta = two_a[pos];

                            double dx = ta * vrr_x[ex + st];
                            if (pw_x[pos] > 0) dx -= static_cast<double>(pw_x[pos]) * vrr_x[ex - st];
                            double dy = ta * vrr_y[ey + st];
                            if (pw_y[pos] > 0) dy -= static_cast<double>(pw_y[pos]) * vrr_y[ey - st];
                            double dz = ta * vrr_z[ez + st];
                            if (pw_z[pos] > 0) dz -= static_cast<double>(pw_z[pos]) * vrr_z[ez - st];

                            double* b_x = block_cart + (3 * slot + 0) * ncart_4;
                            double* b_y = block_cart + (3 * slot + 1) * ncart_4;
                            double* b_z = block_cart + (3 * slot + 2) * ncart_4;
                            b_x[out_idx] = std::fma(dx * iy0, iz0, b_x[out_idx]);
                            b_y[out_idx] = std::fma(ix0 * dy, iz0, b_y[out_idx]);
                            b_z[out_idx] = std::fma(ix0 * iy0, dz, b_z[out_idx]);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        const double deg =
            ((i == j) ? 0.5 : 1.0) *
            ((k == l) ? 0.5 : 1.0) *
            ((i == k && j == l) ? 0.5 : 1.0);
        const double scale = deg * prescale;
        const int total_out = si.dim_out * sj.dim_out * sk.dim_out * sl.dim_out;
        const GpuAxisMode m_arr[4] = {
            static_cast<GpuAxisMode>(si.axis_mode),
            static_cast<GpuAxisMode>(sj.axis_mode),
            static_cast<GpuAxisMode>(sk.axis_mode),
            static_cast<GpuAxisMode>(sl.axis_mode),
        };

        for (int ax = 0; ax < 3; ++ax) {
            if (need_skip[ax]) {
                for (int m = static_cast<int>(threadIdx.x);
                     m < total_out;
                     m += kCphfFockTier2Threads) {
                    ao_skip[m] = 0.0;
                }
                __syncthreads();
            }

            for (int s = 0; s < n_kept; ++s) {
                if (!need_ao_kept[s][ax]) continue;

                int dims[4] = {na, nb, nc, nd};
                double* cur = block_cart + (3 * s + ax) * ncart_4;
                double* nxt = xform_tmp;
                for (int k_ax = 3; k_ax >= 0; --k_ax) {
                    const int l_ax = l_arr[k_ax];
                    const GpuAxisMode mode = m_arr[k_ax];
                    if (l_ax == 0 || mode == GpuAxisMode::xl_cartesian ||
                        (l_ax == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                        continue;
                    }
                    int outer = 1, inner = 1;
                    for (int q = 0; q < k_ax; ++q) outer *= dims[q];
                    for (int q = k_ax + 1; q < 4; ++q) inner *= dims[q];
                    transform_4c_axis_block_128_device(
                        l_ax, mode, outer, inner, *tables.fused_xform, cur, nxt);
                    __syncthreads();
                    dims[k_ax] = gpu_axis_output_dim(l_ax, mode);
                    double* tmp = cur;
                    cur = nxt;
                    nxt = tmp;
                }

                if (scatter_kept[s][ax]) {
                    const std::size_t rel_x =
                        static_cast<std::size_t>(3 * atom_of_slot[s] + ax) - sub_c0;
                    scatter_fock_deriv1_ao_block_128_device(
                        si, sj, sk, sl, scale, nbf, cur, D, d_is_sym, s_vrr,
                        (J_sub_out != nullptr) ? (J_sub_out + rel_x * mat_elems) : nullptr,
                        (K_sub_out != nullptr) ? (K_sub_out + rel_x * mat_elems) : nullptr);
                }
                if (need_skip[ax]) {
                    for (int m = static_cast<int>(threadIdx.x);
                         m < total_out;
                         m += kCphfFockTier2Threads) {
                        ao_skip[m] -= cur[m];
                    }
                    __syncthreads();
                }
            }

            if (need_skip[ax]) {
                const std::size_t rel_x =
                    static_cast<std::size_t>(3 * skip_atom + ax) - sub_c0;
                scatter_fock_deriv1_ao_block_128_device(
                    si, sj, sk, sl, scale, nbf, ao_skip, D, d_is_sym, s_vrr,
                    (J_sub_out != nullptr) ? (J_sub_out + rel_x * mat_elems) : nullptr,
                    (K_sub_out != nullptr) ? (K_sub_out + rel_x * mat_elems) : nullptr);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4c 2-body Kernel 7: Batched folded Fock symmetrization across `nplanes`
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ void symmetrize_fock_deriv1_batch_kernel(
    std::size_t nplanes,
    std::size_t nbf,
    double* __restrict__ M_batch)
{
    const std::size_t plane = static_cast<std::size_t>(blockIdx.y);
    if (plane >= nplanes) return;

    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (idx >= total_tri) return;

    const double disc = std::sqrt(8.0 * static_cast<double>(idx) + 1.0);
    std::size_t r = static_cast<std::size_t>((disc - 1.0) * 0.5);
    while ((r + 1u) * (r + 2u) / 2u <= idx) ++r;
    while (r * (r + 1u) / 2u > idx) --r;
    const std::size_t c = idx - r * (r + 1u) / 2u;

    double* M = M_batch + plane * (nbf * nbf);
    if (c == r) {
        M[r * nbf + r] *= 2.0;
    } else {
        const double s = M[c * nbf + r] + M[r * nbf + c];
        M[c * nbf + r] = s;
        M[r * nbf + c] = s;
    }
}

// ---------------------------------------------------------------------------
// CPU fallback for non-Coulomb two-body operators (`FallbackPolicy::cpu_fallback`)
// ---------------------------------------------------------------------------
void contract_fock_deriv1_cpu_fallback(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    bool d_is_sym,
    const ShellBlockNorms& dn,
    double eff_cutoff,
    double* J_deriv_out,
    double* K_deriv_out,
    ::libaoint::Workspace& cpu_ws)
{
    const BasisContext& basis = ev.bra_basis();
    const int nsh = basis.nshells();
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = nbf * nbf;
    const std::size_t sub_nc = coord_end - coord_begin;
    const bool want_J = (J_deriv_out != nullptr);
    const bool want_K = (K_deriv_out != nullptr);
    const auto& sh2bf = basis.shell2bf();
    const auto& sh2atom = basis.shell2atom();

    const std::size_t max_sz = ev.max_shellset_size();
    std::vector<double> grp_buf(13u * max_sz, 0.0);
    double* ao_skip = grp_buf.data() + 12u * max_sz;

    for (int i = 0; i < nsh; ++i) {
        const std::size_t ni = basis.shell_size(i);
        const std::size_t off_i = sh2bf[static_cast<std::size_t>(i)];
        for (int j = 0; j <= i; ++j) {
            const std::size_t nj = basis.shell_size(j);
            const std::size_t off_j = sh2bf[static_cast<std::size_t>(j)];
            const std::size_t tri_ij =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(i + 1) / 2u +
                static_cast<std::size_t>(j);

            for (int k = 0; k <= i; ++k) {
                const std::size_t nk = basis.shell_size(k);
                const std::size_t off_k = sh2bf[static_cast<std::size_t>(k)];
                const int l_max = (k == i) ? j : k;
                for (int l = 0; l <= l_max; ++l) {
                    const std::size_t tri_kl =
                        static_cast<std::size_t>(k) * static_cast<std::size_t>(k + 1) / 2u +
                        static_cast<std::size_t>(l);
                    if (tri_kl > tri_ij) continue;

                    const int atoms[4] = {
                        sh2atom[static_cast<std::size_t>(i)],
                        sh2atom[static_cast<std::size_t>(j)],
                        sh2atom[static_cast<std::size_t>(k)],
                        sh2atom[static_cast<std::size_t>(l)],
                    };
                    if (atoms[0] >= 0 && atoms[0] == atoms[1] &&
                        atoms[0] == atoms[2] && atoms[0] == atoms[3]) {
                        continue;
                    }
                    bool any_in_win = false;
                    for (int pos = 0; pos < 4; ++pos) {
                        if (atoms[pos] >= 0) {
                            const auto c_lo = static_cast<std::size_t>(3 * atoms[pos]);
                            if (c_lo + 3u > coord_begin && c_lo < coord_end) {
                                any_in_win = true;
                                break;
                            }
                        }
                    }
                    if (!any_in_win) continue;

                    const double dfac =
                        dn.fock_quartet_factor(i, j, k, l, want_J, want_K);
                    if (!(dfac > 0.0)) continue;

                    const QuartetAtomPlan plan = ev.plan_deriv1_atoms(i, j, k, l);
                    if (plan.group_count <= 1 || plan.active_axes == 0u) continue;

                    const std::size_t nl = basis.shell_size(l);
                    const std::size_t off_l = sh2bf[static_cast<std::size_t>(l)];
                    const std::size_t out_size = ni * nj * nk * nl;

                    std::array<double*, 12> group_ptrs{};
                    for (int g = 0; g < plan.group_count; ++g) {
                        if (g == plan.skipped_group) continue;
                        for (int ax = 0; ax < 3; ++ax) {
                            group_ptrs[static_cast<std::size_t>(3 * g + ax)] =
                                grp_buf.data() + static_cast<std::size_t>(3 * g + ax) * out_size;
                        }
                    }

                    const double q_cut =
                        (eff_cutoff > 0.0) ? (eff_cutoff / (3.0 * dfac)) : 0.0;
                    if (!ev.compute_deriv1_atoms(
                            i, j, k, l, plan, group_ptrs.data(), cpu_ws, q_cut)) {
                        continue;
                    }

                    const double deg =
                        ((i == j) ? 0.5 : 1.0) *
                        ((k == l) ? 0.5 : 1.0) *
                        ((i == k && j == l) ? 0.5 : 1.0);

                    auto scatter_plane = [&](std::size_t rel_x, const double* blk) {
                        double* Jp = want_J ? (J_deriv_out + rel_x * mat_elems) : nullptr;
                        double* Kp = want_K ? (K_deriv_out + rel_x * mat_elems) : nullptr;
                        std::size_t m = 0;
                        for (std::size_t a = 0; a < ni; ++a) {
                            const std::size_t mu = off_i + a;
                            for (std::size_t b = 0; b < nj; ++b) {
                                const std::size_t nu = off_j + b;
                                double j_acc = 0.0;
                                for (std::size_t c = 0; c < nk; ++c) {
                                    const std::size_t kap = off_k + c;
                                    for (std::size_t d = 0; d < nl; ++d, ++m) {
                                        const std::size_t lam = off_l + d;
                                        scatter_fock_element_atomic_device(
                                            nbf, mu, nu, kap, lam,
                                            deg * blk[m], D, d_is_sym,
                                            Jp, Kp, want_J ? &j_acc : nullptr);
                                    }
                                }
                                if (want_J && j_acc != 0.0) {
                                    Jp[mu * nbf + nu] += j_acc;
                                }
                            }
                        }
                    };

                    const int skip_g = plan.skipped_group;
                    const int skip_atom =
                        (skip_g >= 0 && skip_g < plan.group_count)
                            ? plan.atom_of_group[static_cast<std::size_t>(skip_g)]
                            : -1;

                    for (int ax = 0; ax < 3; ++ax) {
                        const bool need_s =
                            (skip_atom >= 0) &&
                            (static_cast<std::size_t>(3 * skip_atom + ax) >= coord_begin) &&
                            (static_cast<std::size_t>(3 * skip_atom + ax) < coord_end);
                        if (need_s) {
                            std::fill_n(ao_skip, out_size, 0.0);
                        }
                        for (int g = 0; g < plan.group_count; ++g) {
                            if (g == skip_g) continue;
                            const double* blk =
                                group_ptrs[static_cast<std::size_t>(3 * g + ax)];
                            const int atom_g =
                                plan.atom_of_group[static_cast<std::size_t>(g)];
                            if (atom_g >= 0) {
                                const auto xg = static_cast<std::size_t>(3 * atom_g + ax);
                                if (xg >= coord_begin && xg < coord_end) {
                                    scatter_plane(xg - coord_begin, blk);
                                }
                            }
                            if (need_s) {
                                for (std::size_t m = 0; m < out_size; ++m) {
                                    ao_skip[m] -= blk[m];
                                }
                            }
                        }
                        if (need_s) {
                            const auto xs = static_cast<std::size_t>(3 * skip_atom + ax);
                            scatter_plane(xs - coord_begin, ao_skip);
                        }
                    }
                }
            }
        }
    }

    if (want_J) {
        symmetrize_folded_fock_batch_serial_device(sub_nc, nbf, J_deriv_out);
    }
    if (want_K && d_is_sym) {
        symmetrize_folded_fock_batch_serial_device(sub_nc, nbf, K_deriv_out);
    }
}

}  // namespace

}  // namespace detail

// ---------------------------------------------------------------------------
// Public C++17 GPU Host Drivers
// ---------------------------------------------------------------------------
void compute_1body_deriv1_matrices(
    const Evaluator& ev,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    compute_1body_deriv1_matrices_coord_range(
        ev, 0u, ncoords, deriv_matrices_out, ws, charge_atoms);
}

void compute_1body_deriv1_matrices_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    double* deriv_matrices_out,
    Workspace& ws,
    const int* charge_atoms)
{
    constexpr const char* kCaller =
        "libaoint::gpu::compute_1body_deriv1_matrices_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);

    if (ev.braket() != BraKet::x_x) {
        throw std::logic_error(std::string(kCaller) + ": requires BraKet::x_x");
    }
    if (ev.deriv_order() != 1) {
        throw std::logic_error(std::string(kCaller) + ": requires deriv_order == 1");
    }
    const Operator oper = ev.oper();
    const std::size_t ncomp = detail::cphf_one_body_base_ncomp(oper);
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
        detail::checked_mul_cphf(3u, static_cast<std::size_t>(std::max(0, natoms)), kCaller);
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
    const std::size_t mat_elems = detail::checked_mul_cphf(nbf, nbf, kCaller);
    const std::size_t per_coord_elems = detail::checked_mul_cphf(ncomp, mat_elems, kCaller);
    const std::size_t total_out_elems =
        detail::checked_mul_cphf(ncoords_sub, per_coord_elems, kCaller);

    if (total_out_elems > 0) {
        if (deriv_matrices_out == nullptr) {
            throw std::invalid_argument(
                std::string(kCaller) + ": null deriv_matrices_out buffer");
        }
        std::fill_n(deriv_matrices_out, total_out_elems, 0.0);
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
                static_cast<std::size_t>(std::max(0, l_cap)),
                static_cast<std::size_t>(max_l_basis));
        }
    } else if (max_l_basis > LIBAOINT_MAX_AM) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM),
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
                        static_cast<std::size_t>(std::max(0, l_cap)),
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
        ws_impl.d_charge_atoms.upload(
            active_charge_atoms.data(), active_charge_atoms.size(), stream);
    }

    ws_impl.d_one_body_tasks.upload(tasks.data(), tasks.size(), stream);

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const unsigned int max_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const unsigned int grid =
        std::min(static_cast<unsigned int>(tasks.size()), max_blocks);
    const int num_tasks = static_cast<int>(tasks.size());

    // Bounded 256 MB VRAM coordinate sub-windowing (`32M` doubles = 256 MB)
    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, kMaxDeviceOutDoubles / per_coord_elems);

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t win_elems = (sub_c1 - sub_c0) * per_coord_elems;
        ws_impl.d_df_out.zero(win_elems, stream);

        if (oper == Operator::overlap || oper == Operator::kinetic) {
            detail::one_body_ovlp_kin_deriv1_mat_kernel<<<
                grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                oper == Operator::kinetic,
                sub_c0, sub_c1,
                cache.d_shells.data(),
                cache.d_prims.data(),
                nbf, prescale, tables_view,
                ws_impl.d_df_out.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else if (is_multipole) {
            const int order =
                (oper == Operator::emultipole1) ? 1
              : (oper == Operator::emultipole2) ? 2
              : (oper == Operator::emultipole3) ? 3 : 4;
            detail::one_body_multipole_deriv1_mat_kernel<<<
                grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                ws_impl.d_one_body_tasks.data(),
                num_tasks,
                order,
                oper == Operator::sphemultipole,
                mp_origin[0], mp_origin[1], mp_origin[2],
                sub_c0, sub_c1,
                cache.d_shells.data(),
                cache.d_prims.data(),
                nbf, prescale, tables_view,
                ws_impl.d_df_out.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        } else {
            const bool is_opvop = (oper == Operator::opVop);
            const std::size_t step_c = is_opvop ? 1u : 3u;
            for (std::size_t c_base = sub_c0; c_base < sub_c1; c_base += step_c) {
                const int sub_nc = static_cast<int>(std::min(step_c, sub_c1 - c_base));
                detail::one_body_nuclear_opvop_deriv1_mat_kernel<<<
                    grid, detail::kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    num_tasks,
                    is_opvop,
                    c_base, sub_nc,
                    cache.d_shells.data(),
                    cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(),
                    ws_impl.d_charge_atoms.data(),
                    ws_impl.charge_cache.active_ncharges,
                    nbf, rsh, prescale, tables_view,
                    ws_impl.d_df_out.data() + (c_base - sub_c0) * per_coord_elems);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        ws_impl.d_df_out.download(
            deriv_matrices_out + (sub_c0 - coord_begin) * per_coord_elems,
            win_elems, stream);
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void contract_fock_deriv1(
    const Evaluator& ev,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    const int natoms = ev.bra_basis().natoms();
    const std::size_t ncoords = static_cast<std::size_t>(3 * std::max(0, natoms));
    contract_fock_deriv1_coord_range(
        ev, 0u, ncoords, D, J_deriv_out, K_deriv_out, ws, cutoff, dnorms);
}

void contract_fock_deriv1_coord_range(
    const Evaluator& ev,
    std::size_t coord_begin,
    std::size_t coord_end,
    const double* D,
    double* J_deriv_out,
    double* K_deriv_out,
    Workspace& ws,
    double cutoff,
    const ShellBlockNorms* dnorms)
{
    constexpr const char* kCaller =
        "libaoint::gpu::contract_fock_deriv1_coord_range";
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const bool zero_op = ev.is_zero_operator();

    if (ev.braket() != BraKet::xx_xx || ev.deriv_order() != 1) {
        throw std::logic_error(
            std::string(kCaller) + ": requires BraKet::xx_xx and deriv_order == 1");
    }
    const BasisContext& basis = ev.bra_basis();
    if (!basis.same_shells(ev.ket_basis()) ||
        basis.shell2atom() != ev.ket_basis().shell2atom()) {
        throw std::logic_error(
            std::string(kCaller) + ": bra_basis and ket_basis (including shell2atom) must match");
    }
    if (!std::isfinite(cutoff)) {
        throw std::invalid_argument(std::string(kCaller) + ": cutoff must be finite");
    }

    const int natoms = basis.natoms();
    const std::size_t ncoords_tot =
        detail::checked_mul_cphf(3u, static_cast<std::size_t>(std::max(0, natoms)), kCaller);
    if (coord_begin > coord_end || coord_end > ncoords_tot) {
        throw std::out_of_range(
            std::string(kCaller) + ": coordinate range exceeds [0, 3 * natoms]");
    }

    const std::size_t ncoords_sub = coord_end - coord_begin;
    const std::size_t nbf = basis.nbf();
    const std::size_t mat_elems = detail::checked_mul_cphf(nbf, nbf, kCaller);
    const std::size_t out_elems = detail::checked_mul_cphf(ncoords_sub, mat_elems, kCaller);
    const bool want_J = (J_deriv_out != nullptr);
    const bool want_K = (K_deriv_out != nullptr);

    if (out_elems > 0) {
        if (!want_J && !want_K) {
            throw std::invalid_argument(
                std::string(kCaller) + ": at least one of J_deriv_out or K_deriv_out must be non-null");
        }
        if (D == nullptr) {
            throw std::invalid_argument(std::string(kCaller) + ": null density matrix D");
        }
        if ((want_J && detail::host_buffers_overlap_cphf(D, mat_elems, J_deriv_out, out_elems)) ||
            (want_K && detail::host_buffers_overlap_cphf(D, mat_elems, K_deriv_out, out_elems)) ||
            (want_J && want_K &&
             detail::host_buffers_overlap_cphf(J_deriv_out, out_elems, K_deriv_out, out_elems))) {
            throw std::invalid_argument(
                std::string(kCaller) + ": D, J_deriv_out, and K_deriv_out buffers must not overlap");
        }
    }

    ShellBlockNorms local_dn;
    const ShellBlockNorms* dn_ptr = dnorms;
    if (dn_ptr != nullptr) {
        const int nsh = basis.nshells();
        const auto n = static_cast<std::size_t>(nsh);
        if (dn_ptr->nshells != nsh ||
            dn_ptr->nbf != nbf ||
            dn_ptr->pair_max.size() != n * n ||
            dn_ptr->pair_l1.size() != n * n ||
            dn_ptr->row_max.size() != n ||
            dn_ptr->row_l1_max.size() != n) {
            throw std::invalid_argument(
                std::string(kCaller) + ": ShellBlockNorms dimension mismatch");
        }
        detail::validate_shell_block_norms_cphf(*dn_ptr, kCaller);
    }

    if (out_elems > 0) {
        if (want_J) std::fill_n(J_deriv_out, out_elems, 0.0);
        if (want_K) std::fill_n(K_deriv_out, out_elems, 0.0);
    }

    if (basis.max_l() > LIBAOINT_MAX_AM_DERIV1) {
        throw lmax_exceeded(
            kCaller,
            static_cast<std::size_t>(LIBAOINT_MAX_AM_DERIV1),
            static_cast<std::size_t>(basis.max_l()));
    }

    double rsh_full = 1.0, rsh_erf = 0.0, rsh_omega = 0.0;
    const bool is_coulomb_family = ev.try_get_rsh_params(rsh_full, rsh_erf, rsh_omega);
    if (!is_coulomb_family && ws_impl.policy != FallbackPolicy::cpu_fallback) {
        throw unsupported_operation(
            std::string(kCaller) +
            ": only Coulomb and range-separated Coulomb operators (coulomb, erf_coulomb, "
            "erfc_coulomb, erfx_coulomb) are supported on GPU (set FallbackPolicy::cpu_fallback "
            "to delegate other operators to CPU)");
    }

    if (out_elems == 0 || zero_op) return;

    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);
    if (!(abs_ps > 0.0)) return;

    if (dn_ptr == nullptr) {
        local_dn = compute_shell_block_norms(basis, D);
        dn_ptr = &local_dn;
    }
    const ShellBlockNorms& dn = *dn_ptr;
    if (!(dn.global_l1_max > 0.0)) return;

    const bool d_is_sym = detail::is_exact_symmetric_host_matrix_cphf(D, nbf);
    const double eff_cutoff = (cutoff >= 0.0) ? cutoff : ev.precision();

    if (!is_coulomb_family) {
        detail::contract_fock_deriv1_cpu_fallback(
            ev, coord_begin, coord_end, D, d_is_sym, dn, eff_cutoff,
            J_deriv_out, K_deriv_out, ws_impl.cpu_fallback_ws);
        return;
    }

    const detail::GpuRshParams rsh =
        detail::GpuRshParams::from_scales(rsh_full, rsh_erf, rsh_omega);
    if (rsh.is_zero()) return;

    const SchwarzBounds* ext_sb = ev.schwarz_bounds();
    const bool want_auto_schwarz = (eff_cutoff > 0.0);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    auto& bcache = ws_impl.basis_cache;
    bcache.prepare(
        basis, ev.precision(),
        ev.cartesian_shell_normalization(),
        ev.solid_harmonics_ordering(),
        ext_sb, want_auto_schwarz,
        rsh_full, rsh_erf, rsh_omega,
        stream,
        /*required_schwarz_deriv_order=*/((eff_cutoff > 0.0) ? 1 : 0));

    ws_impl.d_D.upload(D, mat_elems, stream);
    ws_impl.d_pair_max.upload(dn.pair_l1.data(), dn.pair_l1.size(), stream);
    ws_impl.d_row_max.upload(dn.row_l1_max.data(), dn.row_l1_max.size(), stream);

    constexpr int kMaxTaskChunk = 262144;
    ws_impl.d_tasks.ensure(static_cast<std::size_t>(kMaxTaskChunk));
    ws_impl.d_task_count.ensure(1u);

    const unsigned int max_sm_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    constexpr std::size_t kMaxTier2CartScratchDoubles = 16u * 1024u * 1024u;  // 128 MB cap

    bool need_global_vrr = false;
    if (bcache.max_l >= 1 && (4 * bcache.max_l) > 2) {
        const int max_ext1 = bcache.max_l + 2;
        const int max_base1 = bcache.max_l + 1;
        if (max_ext1 * max_ext1 * max_ext1 * max_base1 > detail::kCphfFockSharedVrrMaxAxis) {
            need_global_vrr = true;
            ws_impl.d_block_vrr_scratch.ensure(
                static_cast<std::size_t>(max_sm_blocks) * 3u * 2058u);
        }
    }

    const detail::GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_schwarz_d1 =
        bcache.cached_has_schwarz && bcache.cached_has_deriv1_schwarz && (eff_cutoff > 0.0);
    const double third_eff_cutoff = eff_cutoff / 3.0;
    const double max_global_fock_fac = 4.0 * dn.global_l1_max;

    // Bounded 256 MB VRAM coordinate sub-windowing (`32M` doubles per J/K buffer)
    constexpr std::size_t kMaxDeviceOutDoubles = 32u * 1024u * 1024u;
    const std::size_t coords_per_win =
        std::max<std::size_t>(1u, kMaxDeviceOutDoubles / mat_elems);

    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    constexpr unsigned int kSymThreads = 256u;
    const auto sym_blocks_x =
        static_cast<unsigned int>((total_tri + kSymThreads - 1u) / kSymThreads);

    for (std::size_t sub_c0 = coord_begin; sub_c0 < coord_end; sub_c0 += coords_per_win) {
        const std::size_t sub_c1 = std::min(coord_end, sub_c0 + coords_per_win);
        const std::size_t sub_nc = sub_c1 - sub_c0;
        const std::size_t win_elems = sub_nc * mat_elems;

        if (want_J) ws_impl.d_J.zero(win_elems, stream);
        if (want_K) ws_impl.d_K.zero(win_elems, stream);

        for (int b_bra = 0; b_bra < detail::kNumAmBuckets; ++b_bra) {
            const int n_bra = bcache.bucket_counts[static_cast<std::size_t>(b_bra)];
            if (n_bra <= 0) continue;
            const int la = b_bra / (detail::kGpuMaxL + 1);
            const int lb = b_bra % (detail::kGpuMaxL + 1);
            const double bra_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_bra)];
            const double bra_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_bra)];

            for (int b_ket = 0; b_ket < detail::kNumAmBuckets; ++b_ket) {
                const int n_ket = bcache.bucket_counts[static_cast<std::size_t>(b_ket)];
                if (n_ket <= 0) continue;
                const double ket_s0 = bcache.host_bucket_max_norm[static_cast<std::size_t>(b_ket)];
                const double ket_s1 = bcache.host_bucket_max_d1_norm[static_cast<std::size_t>(b_ket)];

                if (use_schwarz_d1) {
                    const double bkt_max_d1 = std::max(bra_s1 * ket_s0, bra_s0 * ket_s1);
                    if (bkt_max_d1 * abs_ps * max_global_fock_fac < third_eff_cutoff) {
                        continue;
                    }
                }

                const int lc = b_ket / (detail::kGpuMaxL + 1);
                const int ld = b_ket % (detail::kGpuMaxL + 1);
                const int l_total = la + lb + lc + ld;

                std::size_t bkt_cart_stride = 0;
                std::size_t bkt_xform_stride = 0;
                unsigned int max_bkt_blocks = max_sm_blocks;
                if (l_total > 2) {
                    const std::size_t ncart_4 =
                        static_cast<std::size_t>(detail::gpu_ncart(la)) *
                        static_cast<std::size_t>(detail::gpu_ncart(lb)) *
                        static_cast<std::size_t>(detail::gpu_ncart(lc)) *
                        static_cast<std::size_t>(detail::gpu_ncart(ld));
                    bkt_cart_stride = 9u * ncart_4;
                    bkt_xform_stride = 2u * ncart_4;
                    const std::size_t mem_blocks =
                        std::max<std::size_t>(4u, kMaxTier2CartScratchDoubles / bkt_cart_stride);
                    if (mem_blocks < max_bkt_blocks) {
                        max_bkt_blocks = static_cast<unsigned int>(mem_blocks);
                    }
                    ws_impl.d_block_cart_scratch.ensure(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_cart_stride);
                    ws_impl.d_block_xform_scratch.ensure(
                        static_cast<std::size_t>(max_bkt_blocks) * bkt_xform_stride);
                }

                const int bra_off = bcache.bucket_offsets[static_cast<std::size_t>(b_bra)];
                const int ket_off = bcache.bucket_offsets[static_cast<std::size_t>(b_ket)];

                const int ket_step = std::min(n_ket, 4096);
                const int bra_step = std::max(1, kMaxTaskChunk / ket_step);

                for (int k_win = 0; k_win < n_ket; k_win += ket_step) {
                    const int k_cnt = std::min(ket_step, n_ket - k_win);
                    for (int b_win = 0; b_win < n_bra; b_win += bra_step) {
                        const int b_cnt = std::min(bra_step, n_bra - b_win);
                        const auto window_pairs = static_cast<unsigned int>(b_cnt * k_cnt);

                        ws_impl.d_task_count.zero(1u, stream);
                        {
                            constexpr unsigned int kScrThreads = 256u;
                            const unsigned int scr_blocks =
                                (window_pairs + kScrThreads - 1u) / kScrThreads;
                            detail::fock_deriv1_screen_bucket_window_kernel<<<
                                scr_blocks, kScrThreads, 0, stream>>>(
                                bcache.d_shell_pairs.data(),
                                bcache.d_shells.data(),
                                bra_off, b_win, b_cnt,
                                ket_off, k_win, k_cnt,
                                sub_c0, sub_c1,
                                bcache.nshells,
                                ws_impl.d_pair_max.data(),
                                ws_impl.d_row_max.data(),
                                dn.global_l1_max,
                                want_J, want_K,
                                use_schwarz_d1,
                                third_eff_cutoff,
                                abs_ps,
                                ket_s0, ket_s1,
                                ws_impl.d_tasks.data(),
                                ws_impl.d_task_count.data());
                            LIBAOINT_CUDA_CHECK(cudaGetLastError());
                        }

                        if (l_total <= 2) {
                            constexpr unsigned int kT1Threads = 128u;
                            const unsigned int t1_blocks =
                                (window_pairs + kT1Threads - 1u) / kT1Threads;
                            if (t1_blocks > 0) {
                                detail::fock_deriv1_tier1_kernel<<<
                                    t1_blocks, kT1Threads, 0, stream>>>(
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, sub_c0, sub_c1,
                                    ws_impl.d_D.data(), d_is_sym,
                                    want_J ? ws_impl.d_J.data() : nullptr,
                                    want_K ? ws_impl.d_K.data() : nullptr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        } else {
                            const unsigned int blocks = std::min(window_pairs, max_bkt_blocks);
                            if (blocks > 0) {
                                detail::fock_deriv1_tier2_kernel<<<
                                    blocks, detail::kCphfFockTier2Threads, 0, stream>>>(
                                    la, lb, lc, ld,
                                    ws_impl.d_tasks.data(),
                                    ws_impl.d_task_count.data(),
                                    bcache.d_shell_pairs.data(),
                                    bcache.d_shells.data(),
                                    bcache.d_prim_pairs.data(),
                                    rsh, prescale, tables_view,
                                    nbf, sub_c0, sub_c1,
                                    ws_impl.d_D.data(), d_is_sym,
                                    want_J ? ws_impl.d_J.data() : nullptr,
                                    want_K ? ws_impl.d_K.data() : nullptr,
                                    bkt_cart_stride,
                                    bkt_xform_stride,
                                    ws_impl.d_block_cart_scratch.data(),
                                    ws_impl.d_block_xform_scratch.data(),
                                    need_global_vrr ? ws_impl.d_block_vrr_scratch.data() : nullptr);
                                LIBAOINT_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    }
                }
            }
        }

        // Batch-symmetrize planes across `[sub_c0, sub_c1)` (chunk `gridDim.y <= 65535`)
        auto launch_sym_batch = [&](double* d_M_batch) {
            constexpr std::size_t kMaxGridY = 65535u;
            for (std::size_t p0 = 0; p0 < sub_nc; p0 += kMaxGridY) {
                const std::size_t p_cnt = std::min(kMaxGridY, sub_nc - p0);
                const dim3 sym_grid(sym_blocks_x, static_cast<unsigned int>(p_cnt), 1u);
                detail::symmetrize_fock_deriv1_batch_kernel<<<
                    sym_grid, kSymThreads, 0, stream>>>(
                    p_cnt, nbf, d_M_batch + p0 * mat_elems);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        };

        if (want_J) {
            launch_sym_batch(ws_impl.d_J.data());
            ws_impl.d_J.download(
                J_deriv_out + (sub_c0 - coord_begin) * mat_elems, win_elems, stream);
        }
        if (want_K) {
            if (d_is_sym) {
                launch_sym_batch(ws_impl.d_K.data());
            }
            ws_impl.d_K.download(
                K_deriv_out + (sub_c0 - coord_begin) * mat_elems, win_elems, stream);
        }
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace libaoint::gpu
