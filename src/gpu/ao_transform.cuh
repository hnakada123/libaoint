// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU Cartesian <-> target AO block-cooperative axis transformations
// (forward & transposed for 2-, 3-, and 4-axis shell blocks, agnostic to
// `blockDim.x`), folded Fock matrix symmetrization (single & device-masked
// batch), device-resident matrix symmetry detection, device-resident shell L1
// norm & MO column L1 norm builders, and 2D submatrix column slicing helpers.

#pragma once

#include "cuda_common.cuh"
#include "device_tables.cuh"
#include "fock_types.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

// ---------------------------------------------------------------------------
// 1. Block-cooperative forward (`xl_cartesian` -> `GpuAxisMode`) & transposed
//    (`GpuAxisMode` -> `xl_cartesian`) N-axis transformations (`blockDim.x`-agnostic)
// ---------------------------------------------------------------------------

LIBAOINT_GPU_DEVICE inline void block_transform_single_axis_device(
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
    const int total_out = outer * dim_out * inner;
    const int stride = static_cast<int>(blockDim.x);

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += stride) {
            const int c = (idx / inner) % dim_in;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_out; idx += stride) {
        const int in = idx % inner;
        const int tmp = idx / inner;
        const int r = tmp % dim_out;
        const int o = tmp / dim_out;
        const double* s_blk = src + o * dim_in * inner + in;
        const int p0 = csr.row_ptr[r];
        const int p1 = csr.row_ptr[r + 1];
        double sum = 0.0;
        for (int p = p0; p < p1; ++p) {
            sum = std::fma(csr.vals[p], s_blk[csr.cols[p] * inner], sum);
        }
        dst[idx] = scale * sum;
    }
}

template <int Rank>
LIBAOINT_GPU_DEVICE inline const double* block_transform_naxis_scaled_device(
    const int (&l_arr)[Rank],
    const GpuAxisMode (&m_arr)[Rank],
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    int dims[Rank];
    for (int ax = 0; ax < Rank; ++ax) {
        dims[ax] = gpu_ncart(l_arr[ax]);
    }

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = Rank - 1; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < Rank; ++k) inner *= dims[k];
        block_transform_single_axis_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        int tot = 1;
        for (int ax = 0; ax < Rank; ++ax) tot *= dims[ax];
        for (int idx = static_cast<int>(threadIdx.x);
             idx < tot;
             idx += static_cast<int>(blockDim.x)) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

LIBAOINT_GPU_DEVICE inline const double* block_transform_2axis_scaled_device(
    int la, int lb,
    GpuAxisMode ma, GpuAxisMode mb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[2] = {la, lb};
    const GpuAxisMode m_arr[2] = {ma, mb};
    return block_transform_naxis_scaled_device<2>(l_arr, m_arr, prescale, ftab, buf0, buf1);
}

LIBAOINT_GPU_DEVICE inline const double* block_transform_3axis_scaled_device(
    int la, int lb, int lc,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[3] = {la, lb, lc};
    const GpuAxisMode m_arr[3] = {ma, mb, mc};
    return block_transform_naxis_scaled_device<3>(l_arr, m_arr, prescale, ftab, buf0, buf1);
}

LIBAOINT_GPU_DEVICE inline const double* block_transform_4axis_scaled_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    return block_transform_naxis_scaled_device<4>(l_arr, m_arr, prescale, ftab, buf0, buf1);
}

LIBAOINT_GPU_DEVICE inline void block_transform_single_axis_transpose_device(
    int l,
    GpuAxisMode mode,
    int outer,
    int inner,
    double scale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    const double* __restrict__ src,
    double* __restrict__ dst) noexcept
{
    const int dim_cart = gpu_ncart(l);
    const int dim_out = gpu_axis_output_dim(l, mode);
    const int total_cart = outer * dim_cart * inner;
    const int stride = static_cast<int>(blockDim.x);

    if (mode == GpuAxisMode::uniform_cartesian) {
        const double* corr = ftab.corr[l].data();
        for (int idx = static_cast<int>(threadIdx.x); idx < total_cart; idx += stride) {
            const int c = (idx / inner) % dim_cart;
            dst[idx] = (scale * corr[c]) * src[idx];
        }
        return;
    }

    const auto& csr = (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    for (int idx = static_cast<int>(threadIdx.x); idx < total_cart; idx += stride) {
        dst[idx] = 0.0;
    }
    __syncthreads();

    for (int idx = static_cast<int>(threadIdx.x); idx < outer * inner; idx += stride) {
        const int o = idx / inner;
        const int in = idx % inner;
        const double* s_blk = src + o * dim_out * inner + in;
        double* d_blk = dst + o * dim_cart * inner + in;
        for (int r = 0; r < dim_out; ++r) {
            const double sv_r = scale * s_blk[r * inner];
            if (sv_r == 0.0) continue;
            const int p0 = csr.row_ptr[r];
            const int p1 = csr.row_ptr[r + 1];
            for (int p = p0; p < p1; ++p) {
                d_blk[csr.cols[p] * inner] =
                    std::fma(csr.vals[p], sv_r, d_blk[csr.cols[p] * inner]);
            }
        }
    }
}

template <int Rank>
LIBAOINT_GPU_DEVICE inline const double* block_transform_naxis_transpose_device(
    const int (&l_arr)[Rank],
    const GpuAxisMode (&m_arr)[Rank],
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    int dims[Rank];
    for (int ax = 0; ax < Rank; ++ax) {
        dims[ax] = gpu_axis_output_dim(l_arr[ax], m_arr[ax]);
    }

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = Rank - 1; ax >= 0; --ax) {
        const int l = l_arr[ax];
        const GpuAxisMode mode = m_arr[ax];
        if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            continue;
        }
        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < Rank; ++k) inner *= dims[k];
        block_transform_single_axis_transpose_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        __syncthreads();
        dims[ax] = gpu_ncart(l);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        int tot = 1;
        for (int ax = 0; ax < Rank; ++ax) tot *= dims[ax];
        for (int idx = static_cast<int>(threadIdx.x);
             idx < tot;
             idx += static_cast<int>(blockDim.x)) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

LIBAOINT_GPU_DEVICE inline const double* block_transform_4axis_transpose_device(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    return block_transform_naxis_transpose_device<4>(l_arr, m_arr, prescale, ftab, buf0, buf1);
}

// ---------------------------------------------------------------------------
// 2. Folded Fock symmetrization (single & device-masked batch: zero stream sync!)
// ---------------------------------------------------------------------------

template <int Threads = 256>
__global__ void symmetrize_folded_fock_batch_kernel(
    std::size_t plane_offset,
    std::size_t nbf,
    const std::uint8_t* __restrict__ d_plane_mask_opt,
    double* __restrict__ M_batch)
{
    const std::size_t plane = plane_offset + static_cast<std::size_t>(blockIdx.y);
    if (d_plane_mask_opt != nullptr && d_plane_mask_opt[plane] == 0u) return;

    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    const std::size_t idx =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(Threads) + threadIdx.x;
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

inline void launch_symmetrize_folded_fock_batch(
    std::size_t nplanes,
    std::size_t nbf,
    double* d_M_batch,
    const std::uint8_t* d_plane_mask_opt,
    cudaStream_t stream)
{
    if (nplanes == 0 || nbf == 0 || d_M_batch == nullptr) return;
    constexpr unsigned int kThreads = 256u;
    const std::size_t total_tri = nbf * (nbf + 1u) / 2u;
    const unsigned int blocks_x =
        static_cast<unsigned int>((total_tri + kThreads - 1u) / kThreads);
    constexpr std::size_t kMaxGridY = 65535u;
    for (std::size_t p0 = 0; p0 < nplanes; p0 += kMaxGridY) {
        const unsigned int grid_y =
            static_cast<unsigned int>(std::min(kMaxGridY, nplanes - p0));
        const dim3 grid(blocks_x, grid_y, 1u);
        symmetrize_folded_fock_batch_kernel<256><<<grid, kThreads, 0, stream>>>(
            p0, nbf, d_plane_mask_opt, d_M_batch);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

inline void launch_symmetrize_folded_fock(
    std::size_t nbf,
    double* d_M,
    cudaStream_t stream)
{
    launch_symmetrize_folded_fock_batch(1u, nbf, d_M, nullptr, stream);
}

// ---------------------------------------------------------------------------
// 3. Device-resident matrix symmetry detection & shell-block L1 norm kernels
// ---------------------------------------------------------------------------

template <int Threads = 256>
__global__ void detect_device_sym_flags_kernel(
    std::size_t plane_offset,
    std::size_t nbf,
    const double* __restrict__ d_D_batch,
    std::uint8_t* __restrict__ d_sym_flags)
{
    __shared__ unsigned int s_asym;
    if (threadIdx.x == 0) s_asym = 0u;
    __syncthreads();

    const std::size_t dm = plane_offset + static_cast<std::size_t>(blockIdx.x);
    const double* D = d_D_batch + dm * nbf * nbf;
    const std::size_t n2 = nbf * nbf;
    for (std::size_t idx = threadIdx.x; idx < n2; idx += static_cast<std::size_t>(Threads)) {
        const std::size_t p = idx / nbf;
        const std::size_t q = idx % nbf;
        if (p < q && D[p * nbf + q] != D[q * nbf + p]) {
            gpu_atomic_add_u32(&s_asym, 1u);
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d_sym_flags[dm] = (s_asym == 0u) ? 1u : 0u;
    }
}

inline void launch_detect_device_sym_flags(
    std::size_t ndens,
    std::size_t nbf,
    const double* d_D_batch,
    std::uint8_t* d_sym_flags_out,
    cudaStream_t stream)
{
    if (ndens == 0 || d_sym_flags_out == nullptr) return;
    if (nbf <= 1 || d_D_batch == nullptr) {
        LIBAOINT_CUDA_CHECK(cudaMemsetAsync(d_sym_flags_out, 1, ndens, stream));
        return;
    }
    constexpr std::size_t kMaxBlocks = 65535u;
    for (std::size_t p0 = 0; p0 < ndens; p0 += kMaxBlocks) {
        const unsigned int grid =
            static_cast<unsigned int>(std::min(kMaxBlocks, ndens - p0));
        detect_device_sym_flags_kernel<256><<<grid, 256u, 0, stream>>>(
            p0, nbf, d_D_batch, d_sym_flags_out);
        LIBAOINT_CUDA_CHECK(cudaGetLastError());
    }
}

template <int Threads = 256>
__global__ void compute_device_batch_l1_norms_kernel(
    int nshells,
    std::size_t nbf,
    std::size_t ndens,
    const GpuShellData* __restrict__ shells,
    const double* __restrict__ d_D_batch,
    const double* __restrict__ d_D_beta,
    double* __restrict__ d_pair_l1)
{
    const std::size_t tid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(Threads) + threadIdx.x;
    const std::size_t n2 =
        static_cast<std::size_t>(nshells) * static_cast<std::size_t>(nshells);
    if (tid >= n2) return;

    const int i = static_cast<int>(tid / static_cast<std::size_t>(nshells));
    const int j = static_cast<int>(tid % static_cast<std::size_t>(nshells));
    const GpuShellData si = shells[i];
    const GpuShellData sj = shells[j];

    double best = 0.0;
    for (std::size_t dm = 0; dm < ndens; ++dm) {
        const double* D = d_D_batch + dm * nbf * nbf;
        double l1 = 0.0;
        for (int a = 0; a < si.dim_out; ++a) {
            const std::size_t mu = static_cast<std::size_t>(si.bf_offset + a);
            for (int b = 0; b < sj.dim_out; ++b) {
                const std::size_t nu = static_cast<std::size_t>(sj.bf_offset + b);
                const double v1 = std::abs(D[mu * nbf + nu]);
                const double v2 = std::abs(D[nu * nbf + mu]);
                l1 += (v1 > v2) ? v1 : v2;
            }
        }
        if (l1 > best) best = l1;
    }
    if (d_D_beta != nullptr) {
        double l1_b = 0.0;
        for (int a = 0; a < si.dim_out; ++a) {
            const std::size_t mu = static_cast<std::size_t>(si.bf_offset + a);
            for (int b = 0; b < sj.dim_out; ++b) {
                const std::size_t nu = static_cast<std::size_t>(sj.bf_offset + b);
                const double v1 = std::abs(d_D_beta[mu * nbf + nu]);
                const double v2 = std::abs(d_D_beta[nu * nbf + mu]);
                l1_b += (v1 > v2) ? v1 : v2;
            }
        }
        best += l1_b;
    }
    d_pair_l1[tid] = best;
}

template <int Threads = 256>
__global__ void reduce_device_row_l1_max_kernel(
    int nshells,
    const double* __restrict__ d_pair_l1,
    double* __restrict__ d_row_l1_max,
    double* __restrict__ d_global_l1_max_opt)
{
    __shared__ double s_max[Threads];
    double local_max = 0.0;
    for (int i = static_cast<int>(threadIdx.x); i < nshells; i += Threads) {
        double rmax = 0.0;
        const double* row =
            d_pair_l1 + static_cast<std::size_t>(i) * static_cast<std::size_t>(nshells);
        for (int j = 0; j < nshells; ++j) {
            const double v = row[j];
            if (v > rmax) rmax = v;
        }
        d_row_l1_max[i] = rmax;
        if (rmax > local_max) local_max = rmax;
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = Threads >> 1; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) {
            if (s_max[threadIdx.x + s] > s_max[threadIdx.x]) {
                s_max[threadIdx.x] = s_max[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && d_global_l1_max_opt != nullptr) {
        *d_global_l1_max_opt = s_max[0];
    }
}

inline void launch_compute_device_shell_l1_norms(
    int nshells,
    std::size_t nbf,
    std::size_t ndens,
    const GpuShellData* d_shells,
    const double* d_D_batch,
    const double* d_D_beta_opt,
    double* d_pair_l1_out,
    double* d_row_l1_max_out,
    double* d_global_l1_max_out_opt,
    cudaStream_t stream)
{
    if (nshells <= 0) {
        if (d_global_l1_max_out_opt != nullptr) {
            LIBAOINT_CUDA_CHECK(
                cudaMemsetAsync(d_global_l1_max_out_opt, 0, sizeof(double), stream));
        }
        return;
    }
    const std::size_t n2 =
        static_cast<std::size_t>(nshells) * static_cast<std::size_t>(nshells);
    const unsigned int blocks = static_cast<unsigned int>((n2 + 255u) / 256u);
    compute_device_batch_l1_norms_kernel<256><<<blocks, 256u, 0, stream>>>(
        nshells, nbf, ndens, d_shells, d_D_batch, d_D_beta_opt, d_pair_l1_out);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
    reduce_device_row_l1_max_kernel<256><<<1u, 256u, 0, stream>>>(
        nshells, d_pair_l1_out, d_row_l1_max_out, d_global_l1_max_out_opt);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 4. 2D submatrix column slicing / scattering helpers (`host` or `device` source)
// ---------------------------------------------------------------------------

template <int Threads = 256>
__global__ void copy_strided_cols_kernel(
    std::size_t rows,
    const double* __restrict__ src,
    std::size_t src_ld,
    std::size_t src_col0,
    double* __restrict__ dst,
    std::size_t dst_ld,
    std::size_t dst_col0,
    std::size_t ncols)
{
    const std::size_t total = rows * ncols;
    const std::size_t gid =
        static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(Threads) + threadIdx.x;
    if (gid >= total) return;
    const std::size_t r = gid / ncols;
    const std::size_t c = gid % ncols;
    dst[r * dst_ld + dst_col0 + c] = src[r * src_ld + src_col0 + c];
}

inline void copy_strided_cols_device(
    std::size_t rows,
    const double* d_src,
    std::size_t src_ld,
    std::size_t src_col0,
    double* d_dst,
    std::size_t dst_ld,
    std::size_t dst_col0,
    std::size_t ncols,
    cudaStream_t stream)
{
    const std::size_t elems = rows * ncols;
    if (elems == 0 || d_src == nullptr || d_dst == nullptr) return;
    constexpr unsigned int kThreads = 256u;
    const unsigned int blocks =
        static_cast<unsigned int>((elems + kThreads - 1u) / kThreads);
    copy_strided_cols_kernel<256><<<blocks, kThreads, 0, stream>>>(
        rows, d_src, src_ld, src_col0, d_dst, dst_ld, dst_col0, ncols);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

inline void slice_matrix_cols_to_device_ptr(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    double* d_dst,
    cudaStream_t stream)
{
    const std::size_t elems = rows * ncols;
    if (elems == 0 || d_dst == nullptr) return;
    if (src_is_device) {
        copy_strided_cols_device(rows, src_or_d, src_ld, col0, d_dst, ncols, 0u, ncols, stream);
    } else if (col0 == 0 && ncols == src_ld) {
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_dst, src_or_d, elems * sizeof(double), cudaMemcpyHostToDevice, stream));
    } else {
        std::vector<double> tmp(elems);
        for (std::size_t r = 0; r < rows; ++r) {
            std::memcpy(
                tmp.data() + r * ncols,
                src_or_d + r * src_ld + col0,
                ncols * sizeof(double));
        }
        LIBAOINT_CUDA_CHECK(cudaMemcpyAsync(
            d_dst, tmp.data(), elems * sizeof(double), cudaMemcpyHostToDevice, stream));
    }
}

inline void slice_matrix_cols_to_device(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    DeviceBuffer<double>& d_dst,
    cudaStream_t stream)
{
    const std::size_t elems = rows * ncols;
    if (elems == 0) return;
    d_dst.ensure(elems, stream);
    slice_matrix_cols_to_device_ptr(
        src_or_d, src_is_device, rows, src_ld, col0, ncols, d_dst.data(), stream);
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
