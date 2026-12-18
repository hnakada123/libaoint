// SPDX-License-Identifier: Apache-2.0
//
// CUDA device kernels and host matrix/sub-block assembly driver for all 11
// one-electron operators (`BraKet::x_x`, `deriv_order == 0`) inside
// `libaoint::gpu::compute_matrix` and `libaoint::gpu::compute_matrix_block`.

#include "libaoint/gpu/evaluator.h"

#include "one_body_kernels.cuh"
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

namespace libaoint::gpu::detail {

namespace {

inline constexpr std::size_t kMaxOneBodyDeviceDoubles = 32u * 1024u * 1024u;  // 256 MB

std::size_t checked_mul_1e_gpu(std::size_t a, std::size_t b, const char* ctx)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(ctx) + ": buffer size overflow");
    }
    return a * b;
}

struct GpuOrigin3 {
    double v[3]{};
};

// ---------------------------------------------------------------------------
// Family A-1 Tier-1 kernel: `overlap` / `kinetic` (`la + lb <= 4`, 1 thread/pair)
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_ovlp_kin_tier1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const OneBodyPairTask task = tasks[tid];
    const GpuOneBodyShell sa = bra_shells[task.i];
    const GpuOneBodyShell sb = ket_shells[task.j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    double buf0[36];
    double buf1[36];
    evaluate_ovlp_kin_pair_serial_device(
        is_kinetic, sa, bra_prims, sb, ket_prims, buf0);

    transform_and_scatter_1e_serial_device(
        task,
        sa.l, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
        sb.l, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
        prescale, *tables.fused_xform, nbf_sub_ket, buf0, buf1, d_out);
}

// ---------------------------------------------------------------------------
// Family A-1 Tier-2 kernel: `overlap` / `kinetic` (`la + lb > 4`, `l <= 6`)
// Static shared memory: `(192 + 147 + 784 + 784) * 8` = 15,256 B (~14.9 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_ovlp_kin_tier2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    bool is_kinetic,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    __shared__ double s_1d[3][8][8];
    __shared__ double s_d1d[3][7][7];
    __shared__ double s_buf0[784];
    __shared__ double s_buf1[784];

    const int tid = static_cast<int>(threadIdx.x);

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

        for (int idx = tid; idx < cart_sz; idx += kOneBodyBlockThreads) {
            s_buf0[idx] = 0.0;
        }
        __syncthreads();

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

        const int kin_extra = is_kinetic ? 1 : 0;
        const int imax_s = la + kin_extra;
        const int jmax_s = lb + kin_extra;
        const double kin_scale = is_kinetic ? 0.5 : 1.0;

        for (int ipa = 0; ipa < sa.nprims; ++ipa) {
            const double alpha = pa_list[ipa].alpha;
            const double ca = pa_list[ipa].coeff;
            const double two_a = 2.0 * alpha;
            for (int ipb = 0; ipb < sb.nprims; ++ipb) {
                const double beta = pb_list[ipb].alpha;
                const double cacb = ca * pb_list[ipb].coeff;
                const double inv_z = 1.0 / (alpha + beta);
                const double mu = alpha * beta * inv_z;
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-mu * ab2);
                const double scale = cacb * exp_ab;
                if (scale == 0.0) continue;

                const double x = kGpuPi * inv_z;
                const double pref = kin_scale * (x * std::sqrt(x)) * scale;
                const double sigma = 0.5 * inv_z;
                const double wb_neg = -beta * inv_z;
                const double wa_pos = alpha * inv_z;
                const double two_b = 2.0 * beta;
                const double four_ab = two_a * two_b;

                if (tid < 3) {
                    const int ax = tid;
                    const double xpa = wb_neg * ab[ax];
                    const double xpb = wa_pos * ab[ax];
                    compute_overlap_1d_device<8>(imax_s, jmax_s, sigma, xpa, xpb, s_1d[ax]);
                    if (is_kinetic) {
                        for (int i = 0; i <= la; ++i) {
                            for (int j = 0; j <= lb; ++j) {
                                double dv = four_ab * s_1d[ax][i + 1][j + 1];
                                if (i > 0) {
                                    dv -= two_b * static_cast<double>(i) * s_1d[ax][i - 1][j + 1];
                                }
                                if (j > 0) {
                                    dv -= two_a * static_cast<double>(j) * s_1d[ax][i + 1][j - 1];
                                }
                                if (i > 0 && j > 0) {
                                    dv += static_cast<double>(i * j) * s_1d[ax][i - 1][j - 1];
                                }
                                s_d1d[ax][i][j] = dv;
                            }
                        }
                        const double g = two_a * xpa;
                        s_d1d[ax][0][0] = 2.0 * mu - g * g;
                    }
                }
                __syncthreads();

                for (int idx = tid; idx < cart_sz; idx += kOneBodyBlockThreads) {
                    const int ia = idx / nb;
                    const int ib = idx % nb;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double sx = s_1d[0][ca_c.lx][cb_c.lx];
                    const double sy = s_1d[1][ca_c.ly][cb_c.ly];
                    const double sz = s_1d[2][ca_c.lz][cb_c.lz];
                    if (!is_kinetic) {
                        s_buf0[idx] = std::fma(pref, sx * sy * sz, s_buf0[idx]);
                    } else {
                        const double dx = s_d1d[0][ca_c.lx][cb_c.lx];
                        const double dy = s_d1d[1][ca_c.ly][cb_c.ly];
                        const double dz = s_d1d[2][ca_c.lz][cb_c.lz];
                        const double v = dx * sy * sz + sx * dy * sz + sx * sy * dz;
                        s_buf0[idx] = std::fma(pref, v, s_buf0[idx]);
                    }
                }
                __syncthreads();
            }
        }

        transform_and_scatter_1e_block_device(
            task,
            la, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
            lb, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
            prescale, *tables.fused_xform, nbf_sub_ket, s_buf0, s_buf1, d_out);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Family A-2 kernel: `emultipole1..3` & `sphemultipole` (`l <= 6`)
// Static shared memory: `(1155 + 2240 + 784 + 784) * 8` = 39,704 B (~38.8 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_multipole_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    int order,
    bool is_spherical,
    GpuOrigin3 origin,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_cart_scratch,
    std::size_t block_scratch_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_mom[3][kGpuMaxMultipoleOrder + 1][7][11];
    __shared__ double s_cart_fast[kFastMultipoleBufDoubles];
    __shared__ double s_buf0[784];
    __shared__ double s_buf1[784];

    const int tid = static_cast<int>(threadIdx.x);
    const int nmom = gpu_num_multipoles(order);
    const int ncomp = is_spherical ? 25 : nmom;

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
        const int total_mom_elems = nmom * cart_sz;

        double* mom_acc =
            (total_mom_elems <= kFastMultipoleBufDoubles)
                ? s_cart_fast
                : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_scratch_stride);

        for (int idx = tid; idx < total_mom_elems; idx += kOneBodyBlockThreads) {
            mom_acc[idx] = 0.0;
        }
        __syncthreads();

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const double bo[3] = {
            sb.center[0] - origin.v[0],
            sb.center[1] - origin.v[1],
            sb.center[2] - origin.v[2],
        };
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;
        const int jmax = lb + order;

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
                const double sigma = 0.5 * inv_z;
                const double wb_neg = -beta * inv_z;
                const double wa_pos = alpha * inv_z;

                if (tid < 3) {
                    const int ax = tid;
                    compute_overlap_1d_device<11>(
                        la, jmax, sigma, wb_neg * ab[ax], wa_pos * ab[ax], s_mom[ax][0]);
                    const double vbo = bo[ax];
                    for (int n = 1; n <= order; ++n) {
                        const int jlim = jmax - n;
                        for (int i = 0; i <= la; ++i) {
                            for (int j = 0; j <= jlim; ++j) {
                                s_mom[ax][n][i][j] = std::fma(
                                    vbo, s_mom[ax][n - 1][i][j], s_mom[ax][n - 1][i][j + 1]);
                            }
                        }
                    }
                }
                __syncthreads();

                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    const int ia = elem / nb;
                    const int ib = elem % nb;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    for (int m = 0; m < nmom; ++m) {
                        const GpuMultipoleTriple1e mt =
                            kGpuMultipoleTriples1e[static_cast<std::size_t>(m)];
                        const double mx = s_mom[0][mt.kx][ca_c.lx][cb_c.lx];
                        const double my = s_mom[1][mt.ky][ca_c.ly][cb_c.ly];
                        const double mz = s_mom[2][mt.kz][ca_c.lz][cb_c.lz];
                        double* dst_m = mom_acc + m * cart_sz;
                        dst_m[elem] = std::fma(pref, mx * my * mz, dst_m[elem]);
                    }
                }
                __syncthreads();
            }
        }

        const auto* sphe_csr = tables.sphe_multipole_csr;
        for (int op = 0; op < ncomp; ++op) {
            if (!is_spherical) {
                const double* src_op = mom_acc + op * cart_sz;
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    s_buf0[elem] = src_op[elem];
                }
            } else {
                const int p0 = sphe_csr->row_ptr[static_cast<std::size_t>(op)];
                const int p1 = sphe_csr->row_ptr[static_cast<std::size_t>(op + 1)];
                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    double sum = 0.0;
                    for (int p = p0; p < p1; ++p) {
                        const int mom_idx = sphe_csr->moment[static_cast<std::size_t>(p)];
                        const double cf = sphe_csr->coef[static_cast<std::size_t>(p)];
                        sum = std::fma(cf, mom_acc[mom_idx * cart_sz + elem], sum);
                    }
                    s_buf0[elem] = sum;
                }
            }
            __syncthreads();

            transform_and_scatter_1e_block_device(
                task,
                la, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
                lb, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
                prescale, *tables.fused_xform, nbf_sub_ket,
                s_buf0, s_buf1,
                d_out + static_cast<std::size_t>(op) * chunk_plane_elems);
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Family B Tier-1 kernel: `nuclear`-family (`la + lb <= 4`, `ncharges <= 64`)
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_tier1_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    const OneBodyPairTask task = tasks[tid];
    const GpuOneBodyShell sa = bra_shells[task.i];
    const GpuOneBodyShell sb = ket_shells[task.j];
    if (sa.nprims <= 0 || sb.nprims <= 0) return;

    double buf0[36];
    double buf1[36];
    evaluate_nuclear_pair_tier1_serial_device(
        sa, bra_prims, sb, ket_prims, charges, ncharges, rsh, tables, buf0);

    transform_and_scatter_1e_serial_device(
        task,
        sa.l, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
        sb.l, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
        prescale, *tables.fused_xform, nbf_sub_ket, buf0, buf1, d_out);
}

// ---------------------------------------------------------------------------
// Family B Tier-2 kernel: `nuclear`-family (`l <= 6`, arbitrary QM/MM `ncharges`)
// Static shared memory: `(1911 + 455 + 1820 + 52 + 12 + 4 + 784) * 8` = 40,304 B (~39.4 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_nuclear_tier2_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    double* __restrict__ d_out)
{
    __shared__ double s_E[3][7 * 7 * 13];
    __shared__ double s_r_sum[455];
    __shared__ double s_r_work[1820];
    __shared__ double s_r000[4][13];
    __shared__ double s_pc[4][3];
    __shared__ const double* s_r_res[4];
    __shared__ double s_buf0[784];

    const int tid = static_cast<int>(threadIdx.x);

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
        const int L_tot = la + lb;
        const int stride_t = L_tot + 1;

        for (int idx = tid; idx < cart_sz; idx += kOneBodyBlockThreads) {
            s_buf0[idx] = 0.0;
        }
        __syncthreads();

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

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

                if (tid < 3) {
                    const int ax = tid;
                    compute_e_coeffs_1d_device(
                        la, lb, stride_t, sigma,
                        -wb_pos * ab[ax], wa_pos * ab[ax], s_E[ax]);
                }
                accumulate_charges_hermite_r_block_device(
                    L_tot, zeta, wa_pos, wb_pos, sa.center, sb.center,
                    charges, ncharges, rsh, tables,
                    s_r_sum, s_r_work, s_r000, s_pc, s_r_res);

                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    const int ia = elem / nb;
                    const int ib = elem % nb;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    const double val = contract_nuclear_elem_from_r_device(
                        lb, stride_t, ca_c, cb_c,
                        s_E[0], s_E[1], s_E[2], s_r_sum, *tables.hermite12);
                    s_buf0[elem] = std::fma(pref, val, s_buf0[elem]);
                }
                __syncthreads();
            }
        }

        // `s_r_work` (1820 doubles >= 784) is no longer live after primitive pairs complete.
        double* s_buf1 = s_r_work;
        transform_and_scatter_1e_block_device(
            task,
            la, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
            lb, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
            prescale, *tables.fused_xform, nbf_sub_ket, s_buf0, s_buf1, d_out);
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Family C kernel: relativistic 4-component `opVop` (`l <= 5`, `L_ext <= 12`)
// Static shared memory: `(1911 + 455 + 1820 + 52 + 12 + 4 + 900) * 8` = 41,232 B (~40.3 KB < 48 KB).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOneBodyBlockThreads) void one_body_opvop_kernel(
    const OneBodyPairTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ bra_shells,
    const GpuOneBodyPrim* __restrict__ bra_prims,
    const GpuOneBodyShell* __restrict__ ket_shells,
    const GpuOneBodyPrim* __restrict__ ket_prims,
    const GpuCharge1e* __restrict__ charges,
    std::size_t ncharges,
    GpuRshParams rsh,
    double prescale,
    GpuMathTablesView tables,
    std::size_t nbf_sub_ket,
    std::size_t chunk_plane_elems,
    double* __restrict__ d_cart_scratch,
    std::size_t block_scratch_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_E[3][7 * 7 * 13];
    __shared__ double s_r_sum[455];
    __shared__ double s_r_work[1820];
    __shared__ double s_r000[4][13];
    __shared__ double s_pc[4][3];
    __shared__ const double* s_r_res[4];
    __shared__ double s_acc4_fast[4 * kFastOpVopCartLimit];

    const int tid = static_cast<int>(threadIdx.x);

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
        const int L_ext = la + lb + 2;
        const int stride_t = L_ext + 1;

        double* acc4 =
            (cart_sz <= kFastOpVopCartLimit)
                ? s_acc4_fast
                : (d_cart_scratch + static_cast<std::size_t>(blockIdx.x) * block_scratch_stride);

        for (int idx = tid; idx < 4 * cart_sz; idx += kOneBodyBlockThreads) {
            acc4[idx] = 0.0;
        }
        __syncthreads();

        const double ab[3] = {
            sa.center[0] - sb.center[0],
            sa.center[1] - sb.center[1],
            sa.center[2] - sb.center[2],
        };
        const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        const GpuOneBodyPrim* pa_list = bra_prims + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = ket_prims + sb.prim_offset;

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
                const double pa[3] = {
                    -wb_pos * ab[0],
                    -wb_pos * ab[1],
                    -wb_pos * ab[2],
                };
                const double pb[3] = {
                    wa_pos * ab[0],
                    wa_pos * ab[1],
                    wa_pos * ab[2],
                };

                if (tid < 3) {
                    const int ax = tid;
                    compute_e_coeffs_1d_device(
                        la + 1, lb + 1, stride_t, sigma, pa[ax], pb[ax], s_E[ax]);
                }
                accumulate_charges_hermite_r_block_device(
                    L_ext, zeta, wa_pos, wb_pos, sa.center, sb.center,
                    charges, ncharges, rsh, tables,
                    s_r_sum, s_r_work, s_r000, s_pc, s_r_res);

                const OpVopAxisParams1e px =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[0]);
                const OpVopAxisParams1e py =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[1]);
                const OpVopAxisParams1e pz =
                    make_opvop_axis_params_device(lb, stride_t, alpha, beta, sigma, pa[2]);

                for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                    const int ia = elem / nb;
                    const int ib = elem % nb;
                    const GpuCcaComp ca_c = gpu_cca_component(la, ia);
                    const GpuCcaComp cb_c = gpu_cca_component(lb, ib);
                    double o0 = 0.0, o1 = 0.0, o2 = 0.0, o3 = 0.0;
                    contract_opvop_elem4_from_r_device(
                        ca_c, cb_c,
                        s_E[0], px, s_E[1], py, s_E[2], pz,
                        s_r_sum, *tables.hermite12,
                        o0, o1, o2, o3);
                    acc4[0 * cart_sz + elem] = std::fma(pref, o0, acc4[0 * cart_sz + elem]);
                    acc4[1 * cart_sz + elem] = std::fma(pref, o1, acc4[1 * cart_sz + elem]);
                    acc4[2 * cart_sz + elem] = std::fma(pref, o2, acc4[2 * cart_sz + elem]);
                    acc4[3 * cart_sz + elem] = std::fma(pref, o3, acc4[3 * cart_sz + elem]);
                }
                __syncthreads();
            }
        }

        // `s_E` (1911 doubles) and `s_r_work` (1820 doubles) are dead; reuse for 2-axis transform.
        double* s_xform0 = &s_E[0][0];
        double* s_xform1 = s_r_work;
        for (int m = 0; m < 4; ++m) {
            const double* src_m = acc4 + m * cart_sz;
            for (int elem = tid; elem < cart_sz; elem += kOneBodyBlockThreads) {
                s_xform0[elem] = src_m[elem];
            }
            __syncthreads();

            transform_and_scatter_1e_block_device(
                task,
                la, static_cast<GpuAxisMode>(sa.axis_mode), sa.dim_out,
                lb, static_cast<GpuAxisMode>(sb.axis_mode), sb.dim_out,
                prescale, *tables.fused_xform, nbf_sub_ket,
                s_xform0, s_xform1,
                d_out + static_cast<std::size_t>(m) * chunk_plane_elems);
            __syncthreads();
        }
    }
}

}  // namespace

void compute_one_body_matrix_block(
    const Evaluator& ev,
    int bra_sh_begin,
    int bra_sh_end,
    int ket_sh_begin,
    int ket_sh_end,
    double* out,
    Workspace& ws,
    bool out_is_device)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const std::size_t ncomp = ev.nshellsets();
    const bool zero_op = ev.is_zero_operator();

    const BasisContext& bra_basis = ev.bra_basis();
    const BasisContext& ket_basis = ev.ket_basis();
    const std::size_t nbf_sub_bra = bra_basis.shell_range_nbf(bra_sh_begin, bra_sh_end);
    const std::size_t nbf_sub_ket = ket_basis.shell_range_nbf(ket_sh_begin, ket_sh_end);
    const std::size_t mat_elems = checked_mul_1e_gpu(
        nbf_sub_bra, nbf_sub_ket, "libaoint::gpu::compute_matrix_block");
    const std::size_t total_elems = checked_mul_1e_gpu(
        ncomp, mat_elems, "libaoint::gpu::compute_matrix_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_matrix_block: null output buffer");
    }

    const Operator oper = ev.oper();
    const double prescale = ev.prescaled_by();
    const double abs_ps = std::abs(prescale);

    enum class Family { ovlp_kin, multipole, nuclear, opvop };
    Family family = Family::ovlp_kin;
    bool is_kinetic = false;
    int multipole_order = 0;
    bool is_spherical_mp = false;
    GpuOrigin3 mp_origin{};
    GpuRshParams rsh{};
    const GaussianCharge* host_charges = nullptr;
    std::size_t host_ncharges = 0;

    switch (oper) {
    case Operator::overlap:
        family = Family::ovlp_kin;
        is_kinetic = false;
        break;
    case Operator::kinetic:
        family = Family::ovlp_kin;
        is_kinetic = true;
        break;
    case Operator::emultipole1:
    case Operator::emultipole2:
    case Operator::emultipole3:
    case Operator::sphemultipole: {
        family = Family::multipole;
        is_spherical_mp = (oper == Operator::sphemultipole);
        multipole_order =
            (oper == Operator::emultipole1) ? 1
          : (oper == Operator::emultipole2) ? 2
          : (oper == Operator::emultipole3) ? 3
                                            : 4;
        std::array<double, 3> orig{{0.0, 0.0, 0.0}};
        if (!ev.try_get_multipole_origin(orig)) {
            throw std::logic_error(
                "libaoint::gpu::compute_matrix_block: failed to query multipole origin");
        }
        mp_origin.v[0] = orig[0];
        mp_origin.v[1] = orig[1];
        mp_origin.v[2] = orig[2];
        break;
    }
    case Operator::nuclear:
    case Operator::erf_nuclear:
    case Operator::erfc_nuclear:
    case Operator::erfx_nuclear:
    case Operator::opVop: {
        family = (oper == Operator::opVop) ? Family::opvop : Family::nuclear;
        double full_s = 0.0;
        double erf_s = 0.0;
        double omega_s = 0.0;
        if (!ev.try_get_nuclear_params(full_s, erf_s, omega_s, host_charges, host_ncharges)) {
            throw std::logic_error(
                "libaoint::gpu::compute_matrix_block: failed to query 1-body charge parameters");
        }
        rsh = GpuRshParams::from_scales(full_s, erf_s, omega_s);
        break;
    }
    default:
        throw unsupported_operation(
            "libaoint::gpu::compute_matrix_block: unsupported one-body operator");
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

    if (zero_op || !(abs_ps > 0.0)) {
        zero_return();
        return;
    }
    if ((family == Family::nuclear || family == Family::opvop) &&
        (rsh.is_zero() || host_ncharges == 0)) {
        zero_return();
        return;
    }

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    if (family == Family::nuclear || family == Family::opvop) {
        ws_impl.charge_cache.prepare(host_charges, host_ncharges, stream);
        if (ws_impl.charge_cache.active_ncharges == 0) {
            if (out_is_device) {
                LIBAOINT_CUDA_CHECK(
                    cudaMemsetAsync(out, 0, total_elems * sizeof(double), stream));
            } else {
                std::fill_n(out, total_elems, 0.0);
            }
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

    // `opVop` components 1..3 (`p x Vp`) are skew-symmetric under `i <-> j`;
    // all other 1-body operators are symmetric on every component plane.
    const bool sym_oper = same_shells && (oper != Operator::opVop);
    const bool single_pass = out_is_device || (total_elems <= kMaxOneBodyDeviceDoubles);

    const auto& b_sh2bf = bra_basis.shell2bf();
    const auto& k_sh2bf = ket_basis.shell2bf();
    const std::size_t bf_bra_base = b_sh2bf[static_cast<std::size_t>(bra_sh_begin)];
    const std::size_t bf_ket_base = k_sh2bf[static_cast<std::size_t>(ket_sh_begin)];

    const unsigned int max_coop_blocks =
        static_cast<unsigned int>(std::max(1, 4 * ws_impl.multi_processor_count));
    const GpuMathTablesView tables_view = *ws_impl.tables;
    const std::size_t active_ncharges = ws_impl.charge_cache.active_ncharges;

    std::vector<OneBodyPairTask> tier1_tasks;
    std::vector<OneBodyPairTask> tier2_tasks;

    int cur_bra = bra_sh_begin;
    while (cur_bra < bra_sh_end) {
        int next_bra = bra_sh_end;
        if (!single_pass) {
            next_bra = cur_bra + 1;
            while (next_bra < bra_sh_end) {
                const std::size_t rows = bra_basis.shell_range_nbf(cur_bra, next_bra + 1);
                if (ncomp * rows * nbf_sub_ket > kMaxOneBodyDeviceDoubles) break;
                ++next_bra;
            }
        }

        const std::size_t chunk_bra_nbf = bra_basis.shell_range_nbf(cur_bra, next_bra);
        const std::size_t chunk_plane_elems = chunk_bra_nbf * nbf_sub_ket;
        const std::size_t chunk_total_elems = ncomp * chunk_plane_elems;
        const std::size_t bf_chunk_base = b_sh2bf[static_cast<std::size_t>(cur_bra)];

        const bool use_sym = single_pass && sym_oper;
        const int ov_begin = std::max(cur_bra, ket_sh_begin);
        const int ov_end = std::min(next_bra, ket_sh_end);

        tier1_tasks.clear();
        tier2_tasks.clear();
        int max_tier2_cart_sz = 0;

        for (int i = cur_bra; i < next_bra; ++i) {
            const auto si = static_cast<std::size_t>(i);
            const auto& sa = bra_cache.host_shells[si];
            if (sa.nprims <= 0) continue;

            const int off_i = static_cast<int>(b_sh2bf[si] - bf_chunk_base);
            const bool i_in_ov = use_sym && (i >= ov_begin && i < ov_end);

            for (int j = ket_sh_begin; j < ket_sh_end; ++j) {
                const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
                if (both_in_ov && j > i) continue;

                const auto sj = static_cast<std::size_t>(j);
                const auto& sb = ket_cache.host_shells[sj];
                if (sb.nprims <= 0) continue;

                OneBodyPairTask t{};
                t.i = i;
                t.j = j;
                t.row_off = off_i;
                t.col_off = static_cast<int>(k_sh2bf[sj] - bf_ket_base);
                if (both_in_ov && i != j) {
                    t.mirror_row_off = static_cast<int>(b_sh2bf[sj] - bf_chunk_base);
                    t.mirror_col_off = static_cast<int>(k_sh2bf[si] - bf_ket_base);
                }

                const bool is_t1 =
                    (family == Family::ovlp_kin && (sa.l + sb.l <= 4)) ||
                    (family == Family::nuclear && (sa.l + sb.l <= 4) && (active_ncharges <= 64u));

                if (is_t1) {
                    tier1_tasks.push_back(t);
                } else {
                    tier2_tasks.push_back(t);
                    const int csz = gpu_ncart(sa.l) * gpu_ncart(sb.l);
                    if (csz > max_tier2_cart_sz) max_tier2_cart_sz = csz;
                }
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

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<OneBodyPairTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_one_body_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            if (family == Family::ovlp_kin) {
                if (n_t1 > 0) {
                    const unsigned int grid = static_cast<unsigned int>(
                        (n_t1 + kOneBodyBlockThreads - 1u) / kOneBodyBlockThreads);
                    one_body_ovlp_kin_tier1_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                        ws_impl.d_one_body_tasks.data(),
                        static_cast<int>(n_t1),
                        is_kinetic,
                        bra_cache.d_shells.data(),
                        bra_cache.d_prims.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prims.data(),
                        prescale, tables_view,
                        nbf_sub_ket, d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_coop_blocks);
                    one_body_ovlp_kin_tier2_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                        ws_impl.d_one_body_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        is_kinetic,
                        bra_cache.d_shells.data(),
                        bra_cache.d_prims.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prims.data(),
                        prescale, tables_view,
                        nbf_sub_ket, d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else if (family == Family::multipole) {
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_coop_blocks);
                const int nmom = gpu_num_multipoles(multipole_order);
                const std::size_t need_per_blk =
                    static_cast<std::size_t>(nmom * max_tier2_cart_sz);
                std::size_t blk_stride = 0;
                double* scratch_ptr = nullptr;
                if (need_per_blk > static_cast<std::size_t>(kFastMultipoleBufDoubles)) {
                    blk_stride = need_per_blk;
                    ws_impl.d_block_cart_scratch.ensure(
                        static_cast<std::size_t>(grid) * blk_stride);
                    scratch_ptr = ws_impl.d_block_cart_scratch.data();
                }
                one_body_multipole_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(n_t2),
                    multipole_order,
                    is_spherical_mp,
                    mp_origin,
                    bra_cache.d_shells.data(),
                    bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prims.data(),
                    prescale, tables_view,
                    nbf_sub_ket, chunk_plane_elems,
                    scratch_ptr, blk_stride,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            } else if (family == Family::nuclear) {
                if (n_t1 > 0) {
                    const unsigned int grid = static_cast<unsigned int>(
                        (n_t1 + kOneBodyBlockThreads - 1u) / kOneBodyBlockThreads);
                    one_body_nuclear_tier1_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                        ws_impl.d_one_body_tasks.data(),
                        static_cast<int>(n_t1),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prims.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prims.data(),
                        ws_impl.charge_cache.d_charges.data(),
                        active_ncharges,
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
                if (n_t2 > 0) {
                    const unsigned int grid = std::min(
                        static_cast<unsigned int>(n_t2), max_coop_blocks);
                    one_body_nuclear_tier2_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                        ws_impl.d_one_body_tasks.data() + n_t1,
                        static_cast<int>(n_t2),
                        bra_cache.d_shells.data(),
                        bra_cache.d_prims.data(),
                        ket_cache.d_shells.data(),
                        ket_cache.d_prims.data(),
                        ws_impl.charge_cache.d_charges.data(),
                        active_ncharges,
                        rsh, prescale, tables_view,
                        nbf_sub_ket, d_out_target);
                    LIBAOINT_CUDA_CHECK(cudaGetLastError());
                }
            } else {
                // `Family::opvop` (`ncomp == 4`)
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_coop_blocks);
                std::size_t blk_stride = 0;
                double* scratch_ptr = nullptr;
                if (max_tier2_cart_sz > kFastOpVopCartLimit) {
                    blk_stride = static_cast<std::size_t>(4 * max_tier2_cart_sz);
                    ws_impl.d_block_cart_scratch.ensure(
                        static_cast<std::size_t>(grid) * blk_stride);
                    scratch_ptr = ws_impl.d_block_cart_scratch.data();
                }
                one_body_opvop_kernel<<<grid, kOneBodyBlockThreads, 0, stream>>>(
                    ws_impl.d_one_body_tasks.data(),
                    static_cast<int>(n_t2),
                    bra_cache.d_shells.data(),
                    bra_cache.d_prims.data(),
                    ket_cache.d_shells.data(),
                    ket_cache.d_prims.data(),
                    ws_impl.charge_cache.d_charges.data(),
                    active_ncharges,
                    rsh, prescale, tables_view,
                    nbf_sub_ket, chunk_plane_elems,
                    scratch_ptr, blk_stride,
                    d_out_target);
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        if (!out_is_device) {
            const std::size_t dst_row_off = bf_chunk_base - bf_bra_base;
            if (single_pass) {
                ws_impl.d_df_out.download(out, chunk_total_elems, stream);
            } else {
                for (std::size_t m = 0; m < ncomp; ++m) {
                    LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                        out + m * mat_elems + dst_row_off * nbf_sub_ket,
                        ws_impl.d_df_out.data() + m * chunk_plane_elems,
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

}  // namespace libaoint::gpu::detail
