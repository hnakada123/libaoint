// SPDX-License-Identifier: Apache-2.0
//
// Single-TU implementation of shared `libaoint_gpu` utility CUDA kernels:
//   - folded Fock matrix symmetrization (single & device-masked batch)
//   - device-resident density matrix symmetry flag detection
//   - device-resident shell-pair L1 norm & row-max builders
//   - strided 2D submatrix column slicing / scattering helpers
//   - per-coordinate VJP direction envelope and 4-index MO tile permutation.

#include "core/ao_transform.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace libaoint::gpu::detail {

#if defined(__CUDACC__) || defined(__CUDA__)

namespace {

template <int Threads = 256>
__global__ __launch_bounds__(Threads) void symmetrize_folded_fock_batch_kernel(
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

template <int Threads = 256>
__global__ __launch_bounds__(Threads) void detect_device_sym_flags_kernel(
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

template <int Threads = 256>
__global__ __launch_bounds__(Threads) void compute_device_batch_l1_norms_kernel(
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
                l1 += (std::isnan(v1) || v1 > v2) ? v1 : v2;
            }
        }
        if (std::isnan(l1) || l1 > best) best = l1;
    }
    if (d_D_beta != nullptr) {
        double l1_b = 0.0;
        for (int a = 0; a < si.dim_out; ++a) {
            const std::size_t mu = static_cast<std::size_t>(si.bf_offset + a);
            for (int b = 0; b < sj.dim_out; ++b) {
                const std::size_t nu = static_cast<std::size_t>(sj.bf_offset + b);
                const double v1 = std::abs(d_D_beta[mu * nbf + nu]);
                const double v2 = std::abs(d_D_beta[nu * nbf + mu]);
                l1_b += (std::isnan(v1) || v1 > v2) ? v1 : v2;
            }
        }
        best += l1_b;
    }
    d_pair_l1[tid] = best;
}

template <int Threads = 256>
__global__ __launch_bounds__(Threads) void reduce_device_row_l1_max_kernel(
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
            if (std::isnan(v) || v > rmax) rmax = v;
        }
        d_row_l1_max[i] = rmax;
        if (std::isnan(rmax) || rmax > local_max) local_max = rmax;
    }
    s_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = Threads >> 1; s > 0; s >>= 1) {
        if (static_cast<int>(threadIdx.x) < s) {
            const double other = s_max[threadIdx.x + s];
            if (std::isnan(other) || other > s_max[threadIdx.x]) {
                s_max[threadIdx.x] = other;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && d_global_l1_max_opt != nullptr) {
        *d_global_l1_max_opt = s_max[0];
    }
}

template <int Threads = 256>
__global__ __launch_bounds__(Threads) void copy_strided_cols_kernel(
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

__global__ void build_vjp_coord_envelope_kernel(
    std::size_t ndens,
    std::size_t ncoords,
    const double* __restrict__ d_v_batch,
    double* __restrict__ d_v_env,
    double* __restrict__ d_v_max)
{
    __shared__ double s_max[256];
    const int tid = static_cast<int>(threadIdx.x);
    double local_max = 0.0;
    for (std::size_t x = static_cast<std::size_t>(tid); x < ncoords; x += 256u) {
        double m = 0.0;
        for (std::size_t dm = 0; dm < ndens; ++dm) {
            const double val = std::abs(d_v_batch[dm * ncoords + x]);
            if (!std::isfinite(val) || val > m) m = val;
        }
        d_v_env[x] = m;
        if (!std::isfinite(m) || m > local_max) local_max = m;
    }
    s_max[tid] = local_max;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const double a = s_max[tid];
            const double b = s_max[tid + stride];
            if (!std::isfinite(b) || b > a) s_max[tid] = b;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_v_max = s_max[0];
    }
}

// Stage 4 permute kernel: `W[(p * k_rs + rs) * q_len + q]` ->
// `d_out[(((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s)]`.
__global__ void eri4c_stage4_permute_kernel(
    const double* __restrict__ W_in,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* __restrict__ d_out)
{
    const std::size_t k_rs = r_len * s_len;
    const std::size_t total = p_len * q_len * k_rs;
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const std::size_t rs = idx % k_rs;
    const std::size_t pq = idx / k_rs;
    const std::size_t q = pq % q_len;
    const std::size_t p = pq / q_len;
    const std::size_t r = rs / s_len;
    const std::size_t s = rs % s_len;
    const std::size_t dst_idx =
        (((p_off + p) * dst_nmo2 + (q_off + q)) * dst_nmo3 + (r_off + r)) * dst_nmo4 + (s_off + s);
    d_out[dst_idx] = W_in[(p * k_rs + rs) * q_len + q];
}

}  // namespace

void launch_symmetrize_folded_fock_batch(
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

void launch_symmetrize_folded_fock(
    std::size_t nbf,
    double* d_M,
    cudaStream_t stream)
{
    launch_symmetrize_folded_fock_batch(1u, nbf, d_M, nullptr, stream);
}

void launch_detect_device_sym_flags(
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

void launch_compute_device_shell_l1_norms(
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

void copy_strided_cols_device(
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

void slice_matrix_cols_to_device_ptr(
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

void slice_matrix_cols_to_device(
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

void launch_build_vjp_coord_envelope(
    std::size_t ndens,
    std::size_t ncoords,
    const double* d_v_batch,
    double* d_v_env,
    double* d_v_max,
    cudaStream_t stream)
{
    build_vjp_coord_envelope_kernel<<<1u, 256u, 0, stream>>>(
        ndens, ncoords, d_v_batch, d_v_env, d_v_max);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

void launch_eri4c_stage4_permute(
    const double* d_W,
    std::size_t p_len,
    std::size_t q_len,
    std::size_t r_len,
    std::size_t s_len,
    std::size_t dst_nmo2,
    std::size_t dst_nmo3,
    std::size_t dst_nmo4,
    std::size_t p_off,
    std::size_t q_off,
    std::size_t r_off,
    std::size_t s_off,
    double* d_out,
    cudaStream_t stream)
{
    const std::size_t total = p_len * q_len * r_len * s_len;
    if (total == 0) return;
    constexpr unsigned int kThreads = 256u;
    const unsigned int grid = static_cast<unsigned int>((total + kThreads - 1u) / kThreads);
    eri4c_stage4_permute_kernel<<<grid, kThreads, 0, stream>>>(
        d_W, p_len, q_len, r_len, s_len,
        dst_nmo2, dst_nmo3, dst_nmo4,
        p_off, q_off, r_off, s_off,
        d_out);
    LIBAOINT_CUDA_CHECK(cudaGetLastError());
}

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
