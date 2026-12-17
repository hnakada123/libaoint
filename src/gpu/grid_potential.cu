// SPDX-License-Identifier: Apache-2.0

#include "libaoint/gpu/grid_potential.h"

#include "libaoint/config.h"
#include "libaoint/operator_params.h"

#include "grid_potential_kernels.cuh"
#include "workspace_gpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace libaoint::gpu {

namespace detail {

namespace {

// Tier 1: `deriv_order == 0` and `la + lb <= 4` (num_hermite(4) == 35, na * nb <= 15).
// 1 GPU thread = 1 grid point; all R_tuv and Cartesian accumulators stay in registers!
__global__ void grid_potential_tier1_d0_kernel(
    GpuGridPoolMeta meta,
    const double* __restrict__ pool_buf,
    const double* __restrict__ grids_xyz,
    std::size_t chunk_n,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ cart_out)
{
    const std::size_t g =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (g >= chunk_n) return;

    const double gx = grids_xyz[3 * g + 0];
    const double gy = grids_xyz[3 * g + 1];
    const double gz = grids_xyz[3 * g + 2];
    const double ac[3] = {meta.A[0] - gx, meta.A[1] - gy, meta.A[2] - gz};
    const double bc[3] = {meta.B[0] - gx, meta.B[1] - gy, meta.B[2] - gz};

    const int na = gpu_ncart(meta.la);
    const int nb = gpu_ncart(meta.lb);
    const int cart_sz = na * nb;
    const int L_ext = meta.la + meta.lb;

    // Max cart_sz for la + lb <= 4 is max(15*1, 10*3, 6*6) = 36.
    double acc[36];
    for (int i = 0; i < cart_sz; ++i) acc[i] = 0.0;

    double r_a[35];
    double r_b[35];
    for (int p = 0; p < meta.npairs; ++p) {
        const double* R = eval_coulomb_1e_grid_r_device(
            L_ext,
            pool_buf[meta.off_zeta + p],
            pool_buf[meta.off_wa + p],
            pool_buf[meta.off_wb + p],
            ac, bc, rsh, tables, r_a, r_b);

        for (int ia = 0; ia < na; ++ia) {
            for (int ib = 0; ib < nb; ++ib) {
                double elem_val = acc[ia * nb + ib];
                accumulate_grid_elem_from_r_device(
                    meta, pool_buf, p, ia, ib, R, *tables.hermite12, &elem_val);
                acc[ia * nb + ib] = elem_val;
            }
        }
    }

    double* dst = cart_out + g * static_cast<std::size_t>(cart_sz);
    for (int i = 0; i < cart_sz; ++i) dst[i] = acc[i];
}

// Tier 2: Block-cooperative shared-memory Hermite R_tuv kernel for `L_ext <= 12`, `d0..d2`.
// 2 grid points per block x 64 threads per grid point = 128 threads/block.
// Shared memory: 2 * 2 * 455 * sizeof(double) = 14,560 bytes (< 48 KB on all GPUs incl. sm_61).
inline constexpr int kTier2GridsPerBlock = 2;
inline constexpr int kTier2ThreadsPerGrid = 64;
inline constexpr int kTier2BlockThreads = kTier2GridsPerBlock * kTier2ThreadsPerGrid;

__global__ __launch_bounds__(kTier2BlockThreads) void grid_potential_tier2_coop_kernel(
    GpuGridPoolMeta meta,
    const double* __restrict__ pool_buf,
    const double* __restrict__ grids_xyz,
    std::size_t chunk_n,
    GpuRshParams rsh,
    GpuMathTablesView tables,
    double* __restrict__ cart_out)
{
    __shared__ double s_ra[kTier2GridsPerBlock][455];
    __shared__ double s_rb[kTier2GridsPerBlock][455];
    __shared__ const double* s_rptr[kTier2GridsPerBlock];

    const int g_loc = static_cast<int>(threadIdx.x) / kTier2ThreadsPerGrid;
    const int lane = static_cast<int>(threadIdx.x) % kTier2ThreadsPerGrid;
    const std::size_t g =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(kTier2GridsPerBlock) +
        static_cast<std::size_t>(g_loc);
    const bool valid_g = (g < chunk_n);

    const int na = gpu_ncart(meta.la);
    const int nb = gpu_ncart(meta.lb);
    const int cart_sz = na * nb;
    const int n_active = (meta.deriv_order == 0) ? 1 : (meta.deriv_order == 1 ? 6 : 21);
    const int L_ext = meta.la + meta.lb + meta.deriv_order;

    double ac[3] = {0.0, 0.0, 0.0};
    double bc[3] = {0.0, 0.0, 0.0};
    if (valid_g) {
        const double gx = grids_xyz[3 * g + 0];
        const double gy = grids_xyz[3 * g + 1];
        const double gz = grids_xyz[3 * g + 2];
        ac[0] = meta.A[0] - gx; ac[1] = meta.A[1] - gy; ac[2] = meta.A[2] - gz;
        bc[0] = meta.B[0] - gx; bc[1] = meta.B[1] - gy; bc[2] = meta.B[2] - gz;
    }

    if (cart_sz <= kTier2ThreadsPerGrid) {
        // Pure register accumulation across all primitive pairs (covers up to (f|d)=60, (g|p)=45).
        double reg_acc[21];
        for (int a = 0; a < n_active; ++a) reg_acc[a] = 0.0;

        for (int p = 0; p < meta.npairs; ++p) {
            if (valid_g && lane == 0) {
                s_rptr[g_loc] = eval_coulomb_1e_grid_r_device(
                    L_ext,
                    pool_buf[meta.off_zeta + p],
                    pool_buf[meta.off_wa + p],
                    pool_buf[meta.off_wb + p],
                    ac, bc, rsh, tables, s_ra[g_loc], s_rb[g_loc]);
            }
            __syncthreads();
            if (valid_g && lane < cart_sz) {
                const int ia = lane / nb;
                const int ib = lane % nb;
                accumulate_grid_elem_from_r_device(
                    meta, pool_buf, p, ia, ib, s_rptr[g_loc], *tables.hermite12, reg_acc);
            }
            __syncthreads();
        }

        if (valid_g && lane < cart_sz) {
            for (int a = 0; a < n_active; ++a) {
                cart_out[(static_cast<std::size_t>(a) * chunk_n + g) *
                             static_cast<std::size_t>(cart_sz) +
                         static_cast<std::size_t>(lane)] = reg_acc[a];
            }
        }
    } else {
        // High-L Cartesian pairs (`cart_sz > 64`, up to (i|i)=784): zero output slice,
        // evaluate R_tuv once per primitive pair in shared memory, and accumulate across tiles.
        if (valid_g) {
            for (int a = 0; a < n_active; ++a) {
                double* dst_a = cart_out + (static_cast<std::size_t>(a) * chunk_n + g) *
                                               static_cast<std::size_t>(cart_sz);
                for (int elem = lane; elem < cart_sz; elem += kTier2ThreadsPerGrid) {
                    dst_a[elem] = 0.0;
                }
            }
        }
        __syncthreads();

        for (int p = 0; p < meta.npairs; ++p) {
            if (valid_g && lane == 0) {
                s_rptr[g_loc] = eval_coulomb_1e_grid_r_device(
                    L_ext,
                    pool_buf[meta.off_zeta + p],
                    pool_buf[meta.off_wa + p],
                    pool_buf[meta.off_wb + p],
                    ac, bc, rsh, tables, s_ra[g_loc], s_rb[g_loc]);
            }
            __syncthreads();
            if (valid_g) {
                const double* R = s_rptr[g_loc];
                for (int elem = lane; elem < cart_sz; elem += kTier2ThreadsPerGrid) {
                    double tmp_acc[21];
                    for (int a = 0; a < n_active; ++a) tmp_acc[a] = 0.0;
                    accumulate_grid_elem_from_r_device(
                        meta, pool_buf, p, elem / nb, elem % nb, R, *tables.hermite12, tmp_acc);
                    for (int a = 0; a < n_active; ++a) {
                        cart_out[(static_cast<std::size_t>(a) * chunk_n + g) *
                                     static_cast<std::size_t>(cart_sz) +
                                 static_cast<std::size_t>(elem)] += tmp_acc[a];
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Transforms `n_active` sets of `[chunk_n, na * nb]` into `[nsets, chunk_n, out_size]`
// at `active_map[a_idx]`.
__global__ void grid_potential_transform_2axis_kernel(
    int la,
    int lb,
    int deriv_order,
    int X,
    GpuAxisMode mode_a,
    GpuAxisMode mode_b,
    double prescale,
    std::size_t chunk_n,
    int cart_sz,
    int out_sz,
    const ::libaoint::detail::GpuFusedTransformTables* __restrict__ ftab,
    const double* __restrict__ cart_in,
    double* __restrict__ out_sets)
{
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    const int n_active = (deriv_order == 0) ? 1 : (deriv_order == 1 ? 6 : 21);
    const std::size_t total = static_cast<std::size_t>(n_active) * chunk_n;
    if (idx >= total) return;

    int active_map[21];
    build_gpu_grid_active_map(deriv_order, X, active_map);

    const std::size_t a_idx = idx / chunk_n;
    const std::size_t g = idx % chunk_n;
    const std::size_t dst_set = static_cast<std::size_t>(active_map[a_idx]);

    const double* src = cart_in + (a_idx * chunk_n + g) * static_cast<std::size_t>(cart_sz);
    double* dst = out_sets + (dst_set * chunk_n + g) * static_cast<std::size_t>(out_sz);
    transform_grid_pair_point_device(la, lb, mode_a, mode_b, prescale, *ftab, src, dst);
}

// Recovers the omitted shell centre `Y = 1 - X` derivatives in `[nsets, chunk_n, out_sz]`
// via exact translational invariance (`d1`: 3 sets, `d2`: 24 sets).
__global__ void grid_potential_trans_inv_kernel(
    int deriv_order,
    int X,
    std::size_t len,  // chunk_n * out_sz
    double* __restrict__ out_sets)
{
    const std::size_t k =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
        static_cast<std::size_t>(threadIdx.x);
    if (k >= len || deriv_order == 0) return;

    const int Y = 1 - X;
    auto slot = [&](int d) -> double* {
        return out_sets + static_cast<std::size_t>(d) * len;
    };

    if (deriv_order == 1) {
        for (int ax = 0; ax < 3; ++ax) {
            const double dx = slot(3 * X + ax)[k];
            const double dg = slot(6 + ax)[k];
            slot(3 * Y + ax)[k] = -(dx + dg);
        }
        return;
    }

    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double xgv = slot(gpu_grid_hess_idx(3 * X + i, 6 + j))[k];
            const double ggv = slot(gpu_grid_hess_idx(6 + i, 6 + j))[k];
            const double xxv = slot(gpu_grid_hess_idx(3 * X + i, 3 * X + j))[k];
            slot(gpu_grid_hess_idx(3 * Y + i, 6 + j))[k] = -(xgv + ggv);
            slot(gpu_grid_hess_idx(3 * X + i, 3 * Y + j))[k] = -(xxv + xgv);
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i; j < 3; ++j) {
            const double xy_ji = slot(gpu_grid_hess_idx(3 * X + j, 3 * Y + i))[k];
            const double yg = slot(gpu_grid_hess_idx(3 * Y + i, 6 + j))[k];
            slot(gpu_grid_hess_idx(3 * Y + i, 3 * Y + j))[k] = -(xy_ji + yg);
        }
    }
}

std::size_t checked_mul_gpu(std::size_t a, std::size_t b, const char* caller)
{
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(std::string(caller) + ": buffer size overflow");
    }
    return a * b;
}

void validate_public_shell_for_grid_gpu(
    const Shell& s,
    int max_l_eng,
    int deriv_order)
{
    if (s.contr.size() != 1) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: generally contracted shells are not supported");
    }
    const auto& c = s.contr[0];
    if (c.l < 0 || c.l > max_shell_am) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: angular momentum out of valid range");
    }
    if (s.alpha.empty()) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: shell has zero primitives");
    }
    if (s.alpha.size() > max_shell_nprim || c.coeff.size() != s.alpha.size()) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: invalid primitive array lengths");
    }
    if (!std::isfinite(s.O[0]) || !std::isfinite(s.O[1]) || !std::isfinite(s.O[2])) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: shell center coordinates must be finite");
    }
    for (std::size_t p = 0; p < s.alpha.size(); ++p) {
        if (!std::isfinite(s.alpha[p]) || !(s.alpha[p] > 0.0) || !std::isfinite(c.coeff[p])) {
            throw std::invalid_argument(
                "libaoint::gpu::compute_grid_potential: primitive parameters must be finite and exponents positive");
        }
    }
    if (c.l > max_l_eng) {
        throw lmax_exceeded("grid_potential", static_cast<std::size_t>(max_l_eng + 1),
                            static_cast<std::size_t>(c.l));
    }
    const int deriv_lim = max_am(deriv_order);
    if (c.l > deriv_lim) {
        throw lmax_exceeded("grid_potential", static_cast<std::size_t>(deriv_lim + 1),
                            static_cast<std::size_t>(c.l));
    }
}

GpuAxisMode resolve_shell_axis_mode_gpu(
    const Shell& s,
    CartesianShellNormalization cart_norm,
    SHGShellOrdering shg_order) noexcept
{
    const int l = s.contr[0].l;
    if (l <= 0) return GpuAxisMode::xl_cartesian;
    if (s.contr[0].pure) {
        return (shg_order != SHGShellOrdering_Standard)
                   ? GpuAxisMode::pure_gaussian
                   : GpuAxisMode::pure_standard;
    }
    return (cart_norm == CartesianShellNormalization::uniform)
               ? GpuAxisMode::uniform_cartesian
               : GpuAxisMode::xl_cartesian;
}

void execute_grid_potential_gpu(
    const GridPotentialEngine& eng,
    const Shell& s1,
    const Shell& s2,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws)
{
    auto& ws_impl = GpuInternalAccess::impl(ws);
    const double prescale = eng.prescaled_by();
    if (!std::isfinite(prescale)) {
        throw std::invalid_argument("libaoint::gpu::compute_grid_potential: prescale must be finite");
    }
    if (ngrids > 0 && (grids == nullptr || out == nullptr)) {
        throw std::invalid_argument(
            "libaoint::gpu::compute_grid_potential: grids and output pointers must not be null when ngrids > 0");
    }

    const int deriv_order = eng.deriv_order();
    const int max_l_eng = static_cast<int>(eng.max_l());
    validate_public_shell_for_grid_gpu(s1, max_l_eng, deriv_order);
    validate_public_shell_for_grid_gpu(s2, max_l_eng, deriv_order);

    const std::size_t s1_sz = s1.size();
    const std::size_t s2_sz = s2.size();
    const std::size_t nsets = eng.nderiv_sets();
    const std::size_t out_sz = checked_mul_gpu(s1_sz, s2_sz, "libaoint::gpu::compute_grid_potential");
    const std::size_t sets_x_grids =
        checked_mul_gpu(nsets, ngrids, "libaoint::gpu::compute_grid_potential");
    const std::size_t total_elems =
        checked_mul_gpu(sets_x_grids, out_sz, "libaoint::gpu::compute_grid_potential");

    if (ngrids == 0) return;

    for (std::size_t g = 0; g < ngrids; ++g) {
        if (!std::isfinite(grids[g][0]) || !std::isfinite(grids[g][1]) ||
            !std::isfinite(grids[g][2])) {
            throw std::invalid_argument(
                "libaoint::gpu::compute_grid_potential: grid coordinates must be finite");
        }
    }

    const GpuRshParams rsh =
        GpuRshParams::from_scales(eng.full_scale(), eng.erf_scale(), eng.omega());
    std::vector<double> flat_pool;
    const GpuGridPoolMeta meta = build_gpu_grid_hermite_pool(
        s1.contr[0].l, s1.O, s1.alpha.data(), s1.contr[0].coeff.data(), s1.alpha.size(),
        s2.contr[0].l, s2.O, s2.alpha.data(), s2.contr[0].coeff.data(), s2.alpha.size(),
        deriv_order, flat_pool);

    if (meta.npairs == 0 || rsh.is_zero() || prescale == 0.0) {
        std::fill_n(out, total_elems, 0.0);
        return;
    }

    const GpuAxisMode mode_a = resolve_shell_axis_mode_gpu(
        s1, eng.cartesian_shell_normalization(), eng.solid_harmonics_ordering());
    const GpuAxisMode mode_b = resolve_shell_axis_mode_gpu(
        s2, eng.cartesian_shell_normalization(), eng.solid_harmonics_ordering());

    ScopedCudaDevice dev_guard(ws_impl.device_id);
    cudaStream_t stream = ws_impl.stream;
    ws_impl.d_grid_pool.upload(flat_pool.data(), flat_pool.size(), stream);

    const int la = meta.la;
    const int lb = meta.lb;
    const int cart_sz = gpu_ncart(la) * gpu_ncart(lb);
    const std::size_t n_active = (deriv_order == 0) ? 1u : (deriv_order == 1 ? 6u : 21u);

    constexpr std::size_t kChunkGrids = 65536u;
    const std::size_t max_chunk = std::min(kChunkGrids, ngrids);
    ws_impl.d_grids_xyz.ensure(3u * max_chunk);
    ws_impl.d_grid_cart.ensure(n_active * max_chunk * static_cast<std::size_t>(cart_sz));
    ws_impl.d_grid_out.ensure(nsets * max_chunk * out_sz);

    const GpuMathTablesView tables_view = *ws_impl.tables;
    const bool use_tier1 = (deriv_order == 0 && (la + lb) <= 4);

    for (std::size_t g0 = 0; g0 < ngrids; g0 += kChunkGrids) {
        const std::size_t chunk_n = std::min(kChunkGrids, ngrids - g0);
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            ws_impl.d_grids_xyz.data(),
            grids[g0].data(),
            3u * chunk_n * sizeof(double),
            cudaMemcpyHostToDevice,
            stream));

        if (use_tier1) {
            constexpr unsigned int kThreads = 128u;
            const auto blocks = static_cast<unsigned int>((chunk_n + kThreads - 1u) / kThreads);
            grid_potential_tier1_d0_kernel<<<blocks, kThreads, 0, stream>>>(
                meta,
                ws_impl.d_grid_pool.data(),
                ws_impl.d_grids_xyz.data(),
                chunk_n,
                rsh,
                tables_view,
                ws_impl.d_grid_cart.data());
        } else {
            const auto blocks = static_cast<unsigned int>(
                (chunk_n + static_cast<std::size_t>(kTier2GridsPerBlock) - 1u) /
                static_cast<std::size_t>(kTier2GridsPerBlock));
            grid_potential_tier2_coop_kernel<<<blocks, kTier2BlockThreads, 0, stream>>>(
                meta,
                ws_impl.d_grid_pool.data(),
                ws_impl.d_grids_xyz.data(),
                chunk_n,
                rsh,
                tables_view,
                ws_impl.d_grid_cart.data());
        }
        LIBAOINT_CUDA_CHECK(cudaGetLastError());

        {
            constexpr unsigned int kThreads = 128u;
            const std::size_t xform_items = n_active * chunk_n;
            const auto blocks =
                static_cast<unsigned int>((xform_items + kThreads - 1u) / kThreads);
            grid_potential_transform_2axis_kernel<<<blocks, kThreads, 0, stream>>>(
                la, lb, deriv_order, meta.X,
                mode_a, mode_b, prescale,
                chunk_n, cart_sz, static_cast<int>(out_sz),
                tables_view.fused_xform,
                ws_impl.d_grid_cart.data(),
                ws_impl.d_grid_out.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        if (deriv_order >= 1) {
            constexpr unsigned int kThreads = 256u;
            const std::size_t len = chunk_n * out_sz;
            const auto blocks = static_cast<unsigned int>((len + kThreads - 1u) / kThreads);
            grid_potential_trans_inv_kernel<<<blocks, kThreads, 0, stream>>>(
                deriv_order, meta.X, len, ws_impl.d_grid_out.data());
            LIBAOINT_CUDA_CHECK(cudaGetLastError());
        }

        const std::size_t slice_elems = chunk_n * out_sz;
        for (std::size_t d = 0; d < nsets; ++d) {
            LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
                out + (d * ngrids + g0) * out_sz,
                ws_impl.d_grid_out.data() + d * slice_elems,
                slice_elems * sizeof(double),
                cudaMemcpyDeviceToHost,
                stream));
        }
    }

    LIBAOINT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

}  // namespace

}  // namespace detail

void compute_grid_potential(
    const GridPotentialEngine& eng,
    const Shell& s1,
    const Shell& s2,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws)
{
    detail::execute_grid_potential_gpu(eng, s1, s2, grids, ngrids, out, ws);
}

void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& ctx,
    int i,
    int j,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws)
{
    compute_grid_potential(eng, ctx, i, ctx, j, grids, ngrids, out, ws);
}

void compute_grid_potential(
    const GridPotentialEngine& eng,
    const BasisContext& bra_ctx,
    int i,
    const BasisContext& ket_ctx,
    int j,
    const std::array<double, 3>* grids,
    std::size_t ngrids,
    double* out,
    Workspace& ws)
{
    if (i < 0 || i >= bra_ctx.nshells() || j < 0 || j >= ket_ctx.nshells()) {
        throw std::out_of_range(
            "libaoint::gpu::compute_grid_potential: shell index out of range");
    }
    detail::execute_grid_potential_gpu(
        eng, bra_ctx.shell(i), ket_ctx.shell(j), grids, ngrids, out, ws);
}

}  // namespace libaoint::gpu
