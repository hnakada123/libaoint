// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU Cartesian <-> target AO block-cooperative axis transformations
// (forward & transposed for 2-, 3-, and 4-axis shell blocks, agnostic to
// `blockDim.x`), folded Fock matrix symmetrization (single & device-masked
// batch), device-resident matrix symmetry detection, device-resident shell L1
// norm & MO column L1 norm builders, and 2D submatrix column slicing helpers.

#pragma once

#include "core/cuda_common.cuh"
#include "core/device_tables.cuh"
#include "core/fock_types.cuh"
#include "core/gpu_matrix_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace libaoint::gpu::detail {

// ---------------------------------------------------------------------------
// Serial 2-axis `xl_cartesian` -> `GpuAxisMode` transformation + `prescale`
// for `[na, nb]` -> `[dim_a, dim_b]` (`l_a, l_b <= 7`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_2c_axes_serial_device(
    int la,
    int lb,
    GpuAxisMode ma,
    GpuAxisMode mb,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int na = gpu_ncart(la);
    const int nb = gpu_ncart(lb);
    const bool xform_b =
        !(lb == 0 || mb == GpuAxisMode::xl_cartesian ||
          (lb == 1 && mb == GpuAxisMode::uniform_cartesian));
    const bool xform_a =
        !(la == 0 || ma == GpuAxisMode::xl_cartesian ||
          (la == 1 && ma == GpuAxisMode::uniform_cartesian));

    double* cur = buf0;
    double* nxt = buf1;
    int dim_b = nb;
    bool scaled = false;

    if (xform_b) {
        transform_xl_axis_serial_device(lb, mb, na, 1, prescale, ftab, cur, nxt);
        dim_b = gpu_axis_output_dim(lb, mb);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (xform_a) {
        transform_xl_axis_serial_device(
            la, ma, 1, dim_b, scaled ? 1.0 : prescale, ftab, cur, nxt);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = na * dim_b;
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}

// ---------------------------------------------------------------------------
// Serial 3-axis `xl_cartesian` -> `GpuAxisMode` transformation + `prescale`
// for `[na, nb, nc]` -> `[dim_a, dim_b, dim_c]` (`la <= 7, lb <= 6, lc <= 6`).
// ---------------------------------------------------------------------------
LIBAOINT_GPU_HOST_DEVICE inline const double* transform_3c_axes_serial_device(
    int la,
    int lb,
    int lc,
    GpuAxisMode ma,
    GpuAxisMode mb,
    GpuAxisMode mc,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[3] = {la, lb, lc};
    const GpuAxisMode m_arr[3] = {ma, mb, mc};
    int dims[3] = {gpu_ncart(la), gpu_ncart(lb), gpu_ncart(lc)};

    double* cur = buf0;
    double* nxt = buf1;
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
        transform_xl_axis_serial_device(
            l, mode, outer, inner, scaled ? 1.0 : prescale, ftab, cur, nxt);
        dims[ax] = gpu_axis_output_dim(l, mode);
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2];
        for (int idx = 0; idx < tot; ++idx) cur[idx] *= prescale;
    }
    return cur;
}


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

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
