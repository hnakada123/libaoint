// SPDX-License-Identifier: Apache-2.0
//
// CUDA device kernels and host driver for `libaoint::gpu::compute_overlap_3c_block`
// (`d0`: `l <= 7`, `d1`: `l <= 6`, `d2`: `l <= 5`).

#include "libaoint/gpu/overlap_3c.h"

#include "libaoint/operator_params.h"

#include "overlap_3c_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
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

inline constexpr std::size_t kMaxOverlap3cDeviceDoubles = 16u * 1024u * 1024u;  // 128 MB

std::size_t checked_mul_ovlp3c(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

__device__ void transform_ovlp3c_axis_block_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_in = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);

    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int total = outer * dim_in * inner;
        if (scale == 1.0) {
            if (src != dst) {
                for (int idx = static_cast<int>(threadIdx.x);
                     idx < total;
                     idx += kOverlap3cBlockThreads) {
                    dst[idx] = src[idx];
                }
            }
        } else {
            for (int idx = static_cast<int>(threadIdx.x);
                 idx < total;
                 idx += kOverlap3cBlockThreads) {
                dst[idx] = scale * src[idx];
            }
        }
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        const int total = outer * dim_in * inner;
        for (int idx = static_cast<int>(threadIdx.x);
             idx < total;
             idx += kOverlap3cBlockThreads) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    const int total_out = outer * dim_out * inner;
    for (int idx = static_cast<int>(threadIdx.x);
         idx < total_out;
         idx += kOverlap3cBlockThreads) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner + in], sum);
        }
        dst[idx] = scale * sum;
    }
}

// ---------------------------------------------------------------------------
// Tier-1 kernel (`1` thread = `1` triplet):
//   `d0`: `L_tot <= 4` (`ncart3 <= 54`),
//   `d1`: `L_tot <= 2` (`6 * ncart3 <= 54`),
//   `d2`: `L_tot <= 1` (`21 * ncart3 <= 63`).
// Static shared memory: 0 bytes.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOverlap3cBlockThreads) void overlap_3c_tier1_kernel(
    int deriv_order,
    const Overlap3cTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells1,
    const GpuOneBodyPrim* __restrict__ prims1,
    const GpuOneBodyShell* __restrict__ shells2,
    const GpuOneBodyPrim* __restrict__ prims2,
    const GpuOneBodyShell* __restrict__ shells3,
    const GpuOneBodyPrim* __restrict__ prims3,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_out)
{
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= num_tasks) return;

    double cart_acc[64];
    double xform_tmp[64];
    evaluate_overlap_3c_triplet_serial_device(
        deriv_order, tasks[tid],
        shells1, prims1, shells2, prims2, shells3, prims3,
        prescale, tables, n2, n3, set_vol,
        cart_acc, xform_tmp, d_out);
}

// ---------------------------------------------------------------------------
// Tier-2 block-cooperative kernel (`128` threads = `1` triplet, `d0..d2`, `l <= 7/6/5`)
// Static shared memory: `(1536 + 3360) * 8` = 39,168 B (`38.25 KB < 48 KB`).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kOverlap3cBlockThreads) void overlap_3c_tier2_kernel(
    int deriv_order,
    const Overlap3cTask* __restrict__ tasks,
    int num_tasks,
    const GpuOneBodyShell* __restrict__ shells1,
    const GpuOneBodyPrim* __restrict__ prims1,
    const GpuOneBodyShell* __restrict__ shells2,
    const GpuOneBodyPrim* __restrict__ prims2,
    const GpuOneBodyShell* __restrict__ shells3,
    const GpuOneBodyPrim* __restrict__ prims3,
    double prescale,
    GpuMathTablesView tables,
    std::size_t n2,
    std::size_t n3,
    std::size_t set_vol,
    double* __restrict__ d_cart_scratch,
    double* __restrict__ d_xform_scratch,
    std::size_t block_scratch_stride,
    double* __restrict__ d_out)
{
    __shared__ double s_1d[3][512];
    __shared__ double s_fast[kOverlap3cFastSharedDoubles];

    const int tid = static_cast<int>(threadIdx.x);
    const int n_active = (deriv_order == 0) ? 1 : ((deriv_order == 1) ? 6 : 21);

    for (int t_idx = static_cast<int>(blockIdx.x);
         t_idx < num_tasks;
         t_idx += static_cast<int>(gridDim.x)) {
        const Overlap3cTask task = tasks[t_idx];
        const GpuOneBodyShell sa = shells1[task.s1];
        const GpuOneBodyShell sb = shells2[task.s2];
        const GpuOneBodyShell sc = shells3[task.s3];
        if (sa.nprims <= 0 || sb.nprims <= 0 || sc.nprims <= 0) continue;

        const int la = sa.l;
        const int lb = sb.l;
        const int lc = sc.l;
        const int na = gpu_ncart(la);
        const int nb = gpu_ncart(lb);
        const int nc = gpu_ncart(lc);
        const int ncart3 = na * nb * nc;
        const int active_elems = n_active * ncart3;

        const bool use_fast = ((active_elems + ncart3) <= kOverlap3cFastSharedDoubles);
        double* cart_acc =
            use_fast
                ? s_fast
                : (d_cart_scratch +
                   static_cast<std::size_t>(blockIdx.x) *
                       static_cast<std::size_t>(n_active) * block_scratch_stride);
        double* xform_tmp =
            use_fast
                ? (s_fast + active_elems)
                : (d_xform_scratch + static_cast<std::size_t>(blockIdx.x) * block_scratch_stride);

        for (int idx = tid; idx < active_elems; idx += kOverlap3cBlockThreads) {
            cart_acc[idx] = 0.0;
        }
        __syncthreads();

        int Z = 0;
        if (lb > la && lb >= lc) Z = 1;
        else if (lc > la && lc > lb) Z = 2;
        const int X = (Z == 0) ? 1 : 0;
        const int Y = (Z == 2) ? 1 : 2;

        const int imax = la + (deriv_order > 0 && Z != 0 ? deriv_order : 0);
        const int jmax = lb + (deriv_order > 0 && Z != 1 ? deriv_order : 0);
        const int kmax = lc + (deriv_order > 0 && Z != 2 ? deriv_order : 0);
        const int sj_raw = kmax + 1;
        const int si_raw = (jmax + 1) * sj_raw;

        const double ba[3] = {
            sb.center[0] - sa.center[0],
            sb.center[1] - sa.center[1],
            sb.center[2] - sa.center[2],
        };
        const double ca_d[3] = {
            sc.center[0] - sa.center[0],
            sc.center[1] - sa.center[1],
            sc.center[2] - sa.center[2],
        };
        const double cb_d[3] = {
            sc.center[0] - sb.center[0],
            sc.center[1] - sb.center[1],
            sc.center[2] - sb.center[2],
        };
        const double ab2 = ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2];
        const double cb2 = cb_d[0] * cb_d[0] + cb_d[1] * cb_d[1] + cb_d[2] * cb_d[2];
        const bool all_colocated = (ab2 == 0.0) && (cb2 == 0.0);

        const GpuOneBodyPrim* pa_list = prims1 + sa.prim_offset;
        const GpuOneBodyPrim* pb_list = prims2 + sb.prim_offset;
        const GpuOneBodyPrim* pc_list = prims3 + sc.prim_offset;

        for (int ia = 0; ia < sa.nprims; ++ia) {
            const double alpha = pa_list[ia].alpha;
            const double ca_p = pa_list[ia].coeff;
            for (int ib = 0; ib < sb.nprims; ++ib) {
                const double beta = pb_list[ib].alpha;
                const double cb_p = pb_list[ib].coeff;
                const double p = alpha + beta;
                const double inv_p = 1.0 / p;
                const double arg_ab = (ab2 == 0.0) ? 0.0 : (alpha * beta * inv_p * ab2);
                const double exp_ab = (ab2 == 0.0) ? 1.0 : std::exp(-arg_ab);
                const double kab = (ca_p * cb_p) * exp_ab;
                if (kab == 0.0) continue;

                const double beta_ba[3] = {beta * ba[0], beta * ba[1], beta * ba[2]};
                const double neg_alpha_ba[3] = {-alpha * ba[0], -alpha * ba[1], -alpha * ba[2]};
                const double num_gc[3] = {
                    -(alpha * ca_d[0] + beta * cb_d[0]),
                    -(alpha * ca_d[1] + beta * cb_d[1]),
                    -(alpha * ca_d[2] + beta * cb_d[2]),
                };
                const double pc0 = num_gc[0] * inv_p;
                const double pc1 = num_gc[1] * inv_p;
                const double pc2_z = num_gc[2] * inv_p;
                const double pc2 = pc0 * pc0 + pc1 * pc1 + pc2_z * pc2_z;

                for (int ic = 0; ic < sc.nprims; ++ic) {
                    const double gamma = pc_list[ic].alpha;
                    const double cc_p = pc_list[ic].coeff;
                    const double inv_eta = 1.0 / (p + gamma);
                    const double arg_pc = (pc2 == 0.0) ? 0.0 : (p * gamma * inv_eta * pc2);
                    if (!all_colocated && (arg_ab + arg_pc) > 40.0) {
                        const double amp_a = prim_amp_bound_3c_device(ca_p, alpha, la, deriv_order);
                        const double amp_b = prim_amp_bound_3c_device(cb_p, beta, lb, deriv_order);
                        const double amp_c = prim_amp_bound_3c_device(cc_p, gamma, lc, deriv_order);
                        const double bnd = amp_a * amp_b * amp_c * 6.2 *
                                           (inv_eta * std::sqrt(inv_eta)) *
                                           std::exp(-0.9375 * (arg_ab + arg_pc));
                        if (bnd < 1.0e-19) continue;
                    }
                    const double exp_pc = (pc2 == 0.0) ? 1.0 : std::exp(-arg_pc);
                    const double kabc = kab * cc_p * exp_pc;
                    if (kabc == 0.0) continue;

                    const double pi_eta = kGpuPi * inv_eta;
                    const double pref = (pi_eta * std::sqrt(pi_eta)) * kabc;
                    const double sigma = 0.5 * inv_eta;
                    const double two_exps[3] = {2.0 * alpha, 2.0 * beta, 2.0 * gamma};
                    const double two_aX = two_exps[X];
                    const double two_aY = two_exps[Y];

                    if (tid < 3) {
                        const int ax = tid;
                        const double ga = std::fma(gamma, ca_d[ax], beta_ba[ax]) * inv_eta;
                        const double gb = std::fma(gamma, cb_d[ax], neg_alpha_ba[ax]) * inv_eta;
                        const double gc = (kmax > 0) ? (num_gc[ax] * inv_eta) : 0.0;
                        const double seed = (ax == 0) ? pref : 1.0;
                        compute_overlap_3c_1d_device(
                            imax, jmax, kmax, seed, sigma, ga, gb, gc, s_1d[ax]);
                    }
                    __syncthreads();

                    for (int elem = tid; elem < ncart3; elem += kOverlap3cBlockThreads) {
                        accumulate_overlap_3c_elem_from_1d_device(
                            deriv_order, la, lb, lc, nb, nc, si_raw, sj_raw,
                            X, Y, two_aX, two_aY,
                            s_1d[0], s_1d[1], s_1d[2], ncart3, elem, cart_acc);
                    }
                    __syncthreads();
                }
            }
        }

        const int l_arr[3] = {la, lb, lc};
        const GpuAxisMode m_arr[3] = {
            static_cast<GpuAxisMode>(sa.axis_mode),
            static_cast<GpuAxisMode>(sb.axis_mode),
            static_cast<GpuAxisMode>(sc.axis_mode),
        };
        const int dim1 = sa.dim_out;
        const int dim2 = sb.dim_out;
        const int dim3 = sc.dim_out;
        const int total_out = dim1 * dim2 * dim3;

        for (int s = 0; s < n_active; ++s) {
            double* slot_buf = cart_acc + s * ncart3;
            int dims[3] = {na, nb, nc};
            double* cur = slot_buf;
            double* nxt = xform_tmp;
            bool scaled = false;

            for (int ax = 2; ax >= 0; --ax) {
                const int l = l_arr[ax];
                const GpuAxisMode mode = m_arr[ax];
                if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
                    (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
                    continue;
                }
                int outer = 1, inner = 1;
                for (int k = 0; k < ax; ++k) outer *= dims[k];
                for (int k = ax + 1; k < 3; ++k) inner *= dims[k];
                transform_ovlp3c_axis_block_device(
                    l, mode, outer, inner, scaled ? 1.0 : prescale,
                    *tables.fused_xform, cur, nxt);
                __syncthreads();
                dims[ax] = gpu_axis_output_dim(l, mode);
                scaled = true;
                double* tmp = cur;
                cur = nxt;
                nxt = tmp;
            }

            if (cur != slot_buf) {
                for (int idx = tid; idx < total_out; idx += kOverlap3cBlockThreads) {
                    slot_buf[idx] = cur[idx];
                }
                __syncthreads();
            } else if (!scaled && prescale != 1.0) {
                for (int idx = tid; idx < total_out; idx += kOverlap3cBlockThreads) {
                    slot_buf[idx] *= prescale;
                }
                __syncthreads();
            }
        }

        if (deriv_order == 0) {
            for (int idx = tid; idx < total_out; idx += kOverlap3cBlockThreads) {
                scatter_overlap_3c_element_device(
                    dim2, dim3, task.r1, task.r2, task.r3, task.mirror_r1, task.mirror_r2,
                    n2, n3, idx, cart_acc[idx], d_out);
            }
        } else if (deriv_order == 1) {
            for (int ax = 0; ax < 3; ++ax) {
                const double* vX = cart_acc + (0 + ax) * ncart3;
                const double* vY = cart_acc + (3 + ax) * ncart3;
                double* dst_X = d_out + static_cast<std::size_t>(3 * X + ax) * set_vol;
                double* dst_Y = d_out + static_cast<std::size_t>(3 * Y + ax) * set_vol;
                double* dst_Z = d_out + static_cast<std::size_t>(3 * Z + ax) * set_vol;
                for (int idx = tid; idx < total_out; idx += kOverlap3cBlockThreads) {
                    const double gX = vX[idx];
                    const double gY = vY[idx];
                    const double gZ = -(gX + gY);
                    scatter_overlap_3c_element_device(
                        dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gX, dst_X);
                    scatter_overlap_3c_element_device(
                        dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gY, dst_Y);
                    scatter_overlap_3c_element_device(
                        dim2, dim3, task.r1, task.r2, task.r3, -1, -1, n2, n3, idx, gZ, dst_Z);
                }
            }
        } else {
            for (int idx = tid; idx < total_out; idx += kOverlap3cBlockThreads) {
                reconstruct_and_scatter_3c_hess45_elem_device(
                    cart_acc, ncart3, idx, X, Y, Z,
                    [&](int plane, double val) noexcept {
                        scatter_overlap_3c_element_device(
                            dim2, dim3, task.r1, task.r2, task.r3, -1, -1,
                            n2, n3, idx, val,
                            d_out + static_cast<std::size_t>(plane) * set_vol);
                    });
            }
        }
        __syncthreads();
    }
}

void validate_slice_max_l(
    const BasisContext& ctx,
    int sh_begin,
    int sh_end,
    int eng_max_l)
{
    const auto& shells = ctx.shells();
    for (int s = sh_begin; s < sh_end; ++s) {
        const int l = shells[static_cast<std::size_t>(s)].contr[0].l;
        if (l > eng_max_l) {
            throw lmax_exceeded(
                "overlap_3c",
                static_cast<std::size_t>(eng_max_l + 1),
                static_cast<std::size_t>(l));
        }
    }
}

}  // namespace

}  // namespace detail

void compute_overlap_3c_block(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx,
    int s1_begin,
    int s1_end,
    int s2_begin,
    int s2_end,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws)
{
    compute_overlap_3c_block(
        eng, ctx, s1_begin, s1_end, ctx, s2_begin, s2_end, ctx, s3_begin, s3_end, out, ws);
}

void compute_overlap_3c_block(
    const ThreeCenterOverlapEngine& eng,
    const BasisContext& ctx1,
    int s1_begin,
    int s1_end,
    const BasisContext& ctx2,
    int s2_begin,
    int s2_end,
    const BasisContext& ctx3,
    int s3_begin,
    int s3_end,
    double* out,
    Workspace& ws)
{
    auto& ws_impl = detail::GpuInternalAccess::impl(ws);
    const std::size_t nsets = eng.nderiv_sets();  // validates non-moved-from `eng`
    const double prescale = eng.prescaled_by();
    if (!std::isfinite(prescale)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_overlap_3c_block: prescale must be finite");
    }

    const std::size_t n1 = ctx1.shell_range_nbf(s1_begin, s1_end);
    const std::size_t n2 = ctx2.shell_range_nbf(s2_begin, s2_end);
    const std::size_t n3 = ctx3.shell_range_nbf(s3_begin, s3_end);
    const std::size_t n23 = detail::checked_mul_ovlp3c(
        n2, n3, "libaoint::gpu::compute_overlap_3c_block");
    const std::size_t vol = detail::checked_mul_ovlp3c(
        n1, n23, "libaoint::gpu::compute_overlap_3c_block");
    const std::size_t total_elems = detail::checked_mul_ovlp3c(
        nsets, vol, "libaoint::gpu::compute_overlap_3c_block");
    if (total_elems == 0) return;
    if (out == nullptr) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_overlap_3c_block: null output buffer");
    }

    const int eng_max_l = static_cast<int>(eng.max_l());
    detail::validate_slice_max_l(ctx1, s1_begin, s1_end, eng_max_l);
    detail::validate_slice_max_l(ctx2, s2_begin, s2_end, eng_max_l);
    detail::validate_slice_max_l(ctx3, s3_begin, s3_end, eng_max_l);

    if (!(std::abs(prescale) > 0.0)) {
        std::fill_n(out, total_elems, 0.0);
        return;
    }

    const int deriv = eng.deriv_order();
    const int n_active = (deriv == 0) ? 1 : ((deriv == 1) ? 6 : 21);
    const int tier1_limit = (deriv == 0) ? 4 : ((deriv == 1) ? 2 : 1);

    detail::ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;

    const CartesianShellNormalization cart_norm = eng.cartesian_shell_normalization();
    const SHGShellOrdering shg_order = eng.solid_harmonics_ordering();

    auto& cache1 = ws_impl.one_body_cache_a;
    cache1.prepare(ctx1, cart_norm, shg_order, stream);

    const bool same12 = ctx1.same_shells(ctx2);
    auto& cache2 = same12 ? ws_impl.one_body_cache_a : ws_impl.one_body_cache_b;
    if (!same12) {
        cache2.prepare(ctx2, cart_norm, shg_order, stream);
    }

    const bool same13 = ctx1.same_shells(ctx3);
    const bool same23 = !same13 && ctx2.same_shells(ctx3);
    auto& cache3 =
        same13 ? cache1
      : (same23 ? cache2 : ws_impl.one_body_cache_c);
    if (!same13 && !same23) {
        cache3.prepare(ctx3, cart_norm, shg_order, stream);
    }

    const auto& sh2bf1 = ctx1.shell2bf();
    const auto& sh2bf2 = ctx2.shell2bf();
    const auto& sh2bf3 = ctx3.shell2bf();
    const std::size_t bf1_base = sh2bf1[static_cast<std::size_t>(s1_begin)];
    const std::size_t bf2_base = sh2bf2[static_cast<std::size_t>(s2_begin)];
    const std::size_t bf3_base = sh2bf3[static_cast<std::size_t>(s3_begin)];

    const bool single_pass = (total_elems <= detail::kMaxOverlap3cDeviceDoubles);
    const unsigned int max_tier2_blocks =
        static_cast<unsigned int>(std::max(1, 2 * ws_impl.multi_processor_count));
    const detail::GpuMathTablesView tables_view = *ws_impl.tables;

    std::vector<detail::Overlap3cTask> tier1_tasks;
    std::vector<detail::Overlap3cTask> tier2_tasks;

    int cur_s1 = s1_begin;
    while (cur_s1 < s1_end) {
        int next_s1 = s1_end;
        if (!single_pass) {
            next_s1 = cur_s1 + 1;
            while (next_s1 < s1_end) {
                const std::size_t rows1 = ctx1.shell_range_nbf(cur_s1, next_s1 + 1);
                if (nsets * rows1 * n23 > detail::kMaxOverlap3cDeviceDoubles) break;
                ++next_s1;
            }
        }

        const std::size_t chunk_n1 = ctx1.shell_range_nbf(cur_s1, next_s1);
        const std::size_t chunk_vol = chunk_n1 * n23;
        const std::size_t chunk_total = nsets * chunk_vol;
        const std::size_t bf1_chunk_base = sh2bf1[static_cast<std::size_t>(cur_s1)];

        const bool use_sym12 = (deriv == 0) && single_pass && same12;
        const int ov_begin = std::max(cur_s1, s2_begin);
        const int ov_end = std::min(next_s1, s2_end);

        tier1_tasks.clear();
        tier2_tasks.clear();
        int max_tier2_ncart3 = 0;

        for (int i = cur_s1; i < next_s1; ++i) {
            const auto ui = static_cast<std::size_t>(i);
            const auto& sa = cache1.host_shells[ui];
            if (sa.nprims <= 0) continue;
            const int r1 = static_cast<int>(sh2bf1[ui] - bf1_chunk_base);
            const bool i_in_ov = use_sym12 && (i >= ov_begin && i < ov_end);

            for (int j = s2_begin; j < s2_end; ++j) {
                const bool both_in_ov = i_in_ov && (j >= ov_begin && j < ov_end);
                if (both_in_ov && j > i) continue;

                const auto uj = static_cast<std::size_t>(j);
                const auto& sb = cache2.host_shells[uj];
                if (sb.nprims <= 0) continue;
                const int r2 = static_cast<int>(sh2bf2[uj] - bf2_base);
                const int mirror_r1 =
                    (both_in_ov && i != j)
                        ? static_cast<int>(sh2bf2[uj] - bf1_chunk_base)
                        : -1;
                const int mirror_r2 =
                    (both_in_ov && i != j)
                        ? static_cast<int>(sh2bf1[ui] - bf2_base)
                        : -1;
                const int nc_ab = detail::gpu_ncart(sa.l) * detail::gpu_ncart(sb.l);

                for (int k = s3_begin; k < s3_end; ++k) {
                    const auto uk = static_cast<std::size_t>(k);
                    const auto& sc = cache3.host_shells[uk];
                    if (sc.nprims <= 0) continue;

                    detail::Overlap3cTask t{};
                    t.s1 = i;
                    t.s2 = j;
                    t.s3 = k;
                    t.r1 = r1;
                    t.r2 = r2;
                    t.r3 = static_cast<int>(sh2bf3[uk] - bf3_base);
                    t.mirror_r1 = mirror_r1;
                    t.mirror_r2 = mirror_r2;

                    if (sa.l + sb.l + sc.l <= tier1_limit) {
                        tier1_tasks.push_back(t);
                    } else {
                        tier2_tasks.push_back(t);
                        const int nc3 = nc_ab * detail::gpu_ncart(sc.l);
                        if (nc3 > max_tier2_ncart3) max_tier2_ncart3 = nc3;
                    }
                }
            }
        }

        ws_impl.d_df_out.zero(chunk_total, stream);

        const std::size_t n_t1 = tier1_tasks.size();
        const std::size_t n_t2 = tier2_tasks.size();
        if (n_t1 + n_t2 > 0) {
            std::vector<detail::Overlap3cTask> all_tasks;
            all_tasks.reserve(n_t1 + n_t2);
            all_tasks.insert(all_tasks.end(), tier1_tasks.begin(), tier1_tasks.end());
            all_tasks.insert(all_tasks.end(), tier2_tasks.begin(), tier2_tasks.end());
            ws_impl.d_overlap_3c_tasks.upload(all_tasks.data(), all_tasks.size(), stream);

            if (n_t1 > 0) {
                const unsigned int grid = static_cast<unsigned int>(
                    (n_t1 + detail::kOverlap3cBlockThreads - 1u) /
                    detail::kOverlap3cBlockThreads);
                detail::overlap_3c_tier1_kernel<<<
                    grid, detail::kOverlap3cBlockThreads, 0, stream>>>(
                    deriv,
                    ws_impl.d_overlap_3c_tasks.data(),
                    static_cast<int>(n_t1),
                    cache1.d_shells.data(),
                    cache1.d_prims.data(),
                    cache2.d_shells.data(),
                    cache2.d_prims.data(),
                    cache3.d_shells.data(),
                    cache3.d_prims.data(),
                    prescale, tables_view,
                    n2, n3, chunk_vol, ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }

            if (n_t2 > 0) {
                const unsigned int grid = std::min(
                    static_cast<unsigned int>(n_t2), max_tier2_blocks);
                std::size_t stride = 0;
                double* cart_scr = nullptr;
                double* xform_scr = nullptr;
                if ((n_active + 1) * max_tier2_ncart3 > detail::kOverlap3cFastSharedDoubles) {
                    stride = static_cast<std::size_t>(max_tier2_ncart3);
                    ws_impl.d_block_cart_scratch.ensure(
                        static_cast<std::size_t>(grid) *
                        static_cast<std::size_t>(n_active) * stride);
                    ws_impl.d_block_xform_scratch.ensure(
                        static_cast<std::size_t>(grid) * stride);
                    cart_scr = ws_impl.d_block_cart_scratch.data();
                    xform_scr = ws_impl.d_block_xform_scratch.data();
                }
                detail::overlap_3c_tier2_kernel<<<
                    grid, detail::kOverlap3cBlockThreads, 0, stream>>>(
                    deriv,
                    ws_impl.d_overlap_3c_tasks.data() + n_t1,
                    static_cast<int>(n_t2),
                    cache1.d_shells.data(),
                    cache1.d_prims.data(),
                    cache2.d_shells.data(),
                    cache2.d_prims.data(),
                    cache3.d_shells.data(),
                    cache3.d_prims.data(),
                    prescale, tables_view,
                    n2, n3, chunk_vol,
                    cart_scr, xform_scr, stride,
                    ws_impl.d_df_out.data());
                LIBAOINT_CUDA_CHECK(cudaGetLastError());
            }
        }

        const std::size_t r1_dst_off = (bf1_chunk_base - bf1_base) * n23;
        if (single_pass) {
            ws_impl.d_df_out.download(out, chunk_total, stream);
        } else {
            for (std::size_t set = 0; set < nsets; ++set) {
                LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                    out + set * vol + r1_dst_off,
                    ws_impl.d_df_out.data() + set * chunk_vol,
                    chunk_vol * sizeof(double),
                    cudaMemcpyDeviceToHost,
                    stream));
            }
        }
        LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));

        cur_s1 = next_s1;
    }
}

}  // namespace libaoint::gpu
