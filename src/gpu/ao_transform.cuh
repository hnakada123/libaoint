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

// ---------------------------------------------------------------------------
// 1b. Pople-Hehre (PH) rotated-frame geometry & block-cooperative fused 4-axis
//     back-rotation + AO-mode transformation (`src/engine/ph_frame.hpp` &
//     `src/engine/axis_transform.cpp` exact device mirror for PH-CYL Direct Rys).
// ---------------------------------------------------------------------------

LIBAOINT_GPU_HOST_DEVICE inline void compute_ph_rotation_device(
    const double xyz_i[3],
    const double xyz_j[3],
    const double xyz_k[3],
    const double xyz_l[3],
    double rot[3][3],
    bool& is_coplanar) noexcept
{
    double ij[3], kl[3], ik[3];
    for (int a = 0; a < 3; ++a) {
        ij[a] = xyz_j[a] - xyz_i[a];
        kl[a] = xyz_l[a] - xyz_k[a];
        ik[a] = xyz_k[a] - xyz_i[a];
    }

    const double len_ij2 = ij[0] * ij[0] + ij[1] * ij[1] + ij[2] * ij[2];
    const double len_kl2 = kl[0] * kl[0] + kl[1] * kl[1] + kl[2] * kl[2];
    const double len_ik2 = ik[0] * ik[0] + ik[1] * ik[1] + ik[2] * ik[2];
    const double scale2 = len_ij2 + len_kl2 + len_ik2;

    auto gs_reorth = [](double zx, double zy, double zz,
                        double& yx, double& yy, double& yz) noexcept -> bool {
        const double d = yx * zx + yy * zy + yz * zz;
        yx -= d * zx;
        yy -= d * zy;
        yz -= d * zz;
        const double yn2 = yx * yx + yy * yy + yz * yz;
        if (!(yn2 > 0.25)) return false;
        const double inv_yn = 1.0 / std::sqrt(yn2);
        yx *= inv_yn;
        yy *= inv_yn;
        yz *= inv_yn;
        return true;
    };

    auto perp_fallback = [&](double zx, double zy, double zz,
                             double& yx, double& yy, double& yz) noexcept {
        if (std::fabs(zx) <= 0.7) {
            const double inv = 1.0 / std::sqrt(1.0 - zx * zx);
            yx = 0.0;
            yy = zz * inv;
            yz = -zy * inv;
        } else {
            const double inv = 1.0 / std::sqrt(1.0 - zz * zz);
            yx = zy * inv;
            yy = -zx * inv;
            yz = 0.0;
        }
        (void)gs_reorth(zx, zy, zz, yx, yy, yz);
    };

    auto try_unit_cross = [&](double zx, double zy, double zz,
                              const double v[3], double len_v2,
                              double& yx, double& yy, double& yz) noexcept -> bool {
        yx = zy * v[2] - zz * v[1];
        yy = zz * v[0] - zx * v[2];
        yz = zx * v[1] - zy * v[0];
        const double cross_len2 = yx * yx + yy * yy + yz * yz;
        if (!(cross_len2 > 1.0e-30 * len_v2 && cross_len2 > 1.0e-300)) {
            return false;
        }
        const double inv_y = 1.0 / std::sqrt(cross_len2);
        yx *= inv_y;
        yy *= inv_y;
        yz *= inv_y;
        return gs_reorth(zx, zy, zz, yx, yy, yz);
    };

    auto align_y_with_ik = [&](double zx, double zy, double zz,
                               double& yx, double& yy, double& yz) noexcept {
        if (!try_unit_cross(zx, zy, zz, ik, len_ik2, yx, yy, yz)) {
            perp_fallback(zx, zy, zz, yx, yy, yz);
        }
    };

    auto store_rot = [&](double xx, double xhy, double xhz,
                         double yx, double yy, double yz,
                         double zx, double zy, double zz) noexcept {
        rot[0][0] = xx;  rot[0][1] = xhy; rot[0][2] = xhz;
        rot[1][0] = yx;  rot[1][1] = yy;  rot[1][2] = yz;
        rot[2][0] = zx;  rot[2][1] = zy;  rot[2][2] = zz;
        const double ik_y = ik[0] * yx + ik[1] * yy + ik[2] * yz;
        is_coplanar = (ik_y * ik_y <= 1.0e-28 * scale2);
    };

    if (len_ij2 == 0.0 && len_kl2 > 0.0) {
        const double inv_kl = 1.0 / std::sqrt(len_kl2);
        const double zx = kl[0] * inv_kl, zy = kl[1] * inv_kl, zz = kl[2] * inv_kl;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        store_rot(
            yy * zz - yz * zy, yz * zx - yx * zz, yx * zy - yy * zx,
            yx, yy, yz, zx, zy, zz);
        is_coplanar = true;
        return;
    }

    if (len_ij2 > 0.0 && len_kl2 == 0.0) {
        const double inv_ij = 1.0 / std::sqrt(len_ij2);
        const double zx = ij[0] * inv_ij, zy = ij[1] * inv_ij, zz = ij[2] * inv_ij;
        double yx, yy, yz;
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
        store_rot(
            yy * zz - yz * zy, yz * zx - yx * zz, yx * zy - yy * zx,
            yx, yy, yz, zx, zy, zz);
        is_coplanar = true;
        return;
    }

    if (len_ij2 == 0.0 && len_kl2 == 0.0) {
        if (ik[1] == 0.0 || !(len_ik2 > 1.0e-300)) {
            rot[0][0] = 1.0; rot[0][1] = 0.0; rot[0][2] = 0.0;
            rot[1][0] = 0.0; rot[1][1] = 1.0; rot[1][2] = 0.0;
            rot[2][0] = 0.0; rot[2][1] = 0.0; rot[2][2] = 1.0;
        } else {
            const double inv_ik = 1.0 / std::sqrt(len_ik2);
            const double zx = ik[0] * inv_ik, zy = ik[1] * inv_ik, zz = ik[2] * inv_ik;
            double yx, yy, yz;
            perp_fallback(zx, zy, zz, yx, yy, yz);
            rot[0][0] = yy * zz - yz * zy;
            rot[0][1] = yz * zx - yx * zz;
            rot[0][2] = yx * zy - yy * zx;
            rot[1][0] = yx; rot[1][1] = yy; rot[1][2] = yz;
            rot[2][0] = zx; rot[2][1] = zy; rot[2][2] = zz;
        }
        is_coplanar = true;
        return;
    }

    const double inv_ij = 1.0 / std::sqrt(len_ij2);
    const double zx = ij[0] * inv_ij, zy = ij[1] * inv_ij, zz = ij[2] * inv_ij;
    double yx, yy, yz;
    if (!try_unit_cross(zx, zy, zz, kl, len_kl2, yx, yy, yz)) {
        align_y_with_ik(zx, zy, zz, yx, yy, yz);
    }
    store_rot(
        yy * zz - yz * zy, yz * zx - yx * zz, yx * zy - yy * zx,
        yx, yy, yz, zx, zy, zz);
}

// Builds `d_raw[1..max_l]` (`1 <= max_l <= 6`, total `<= 1,595` doubles) in `s_draw_pool`,
// filling `d_ptrs[1..max_l]`. Exact mirror of `build_d_raw_matrices_ptrs` (`axis_transform.cpp`).
LIBAOINT_GPU_HOST_DEVICE inline void build_d_raw_matrices_serial_device(
    const double rot[3][3],
    int max_l,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_draw_pool,
    double* (&d_ptrs)[7]) noexcept
{
    int off = 0;
    for (int l = 1; l <= max_l; ++l) {
        const int nc = gpu_ncart(l);
        d_ptrs[l] = s_draw_pool + off;
        off += nc * nc;
    }
    if (max_l < 1) return;

    {
        double* d1 = d_ptrs[1];
        for (int g = 0; g < 3; ++g) {
            for (int r = 0; r < 3; ++r) {
                d1[g * 3 + r] = rot[r][g];
            }
        }
    }
    if (max_l < 2) return;

    {
        constexpr int axis1[6] = {0, 0, 0, 1, 1, 2};
        constexpr int axis2[6] = {0, 1, 2, 1, 2, 2};
        double* d2 = d_ptrs[2];
        for (int i = 0; i < 6; ++i) {
            const int a = axis1[i];
            const int b = axis2[i];
            double* row = d2 + i * 6;
            row[0] = rot[0][a] * rot[0][b];
            row[1] = rot[0][a] * rot[1][b] + rot[1][a] * rot[0][b];
            row[2] = rot[0][a] * rot[2][b] + rot[2][a] * rot[0][b];
            row[3] = rot[1][a] * rot[1][b];
            row[4] = rot[1][a] * rot[2][b] + rot[2][a] * rot[1][b];
            row[5] = rot[2][a] * rot[2][b];
        }
    }
    for (int l = 3; l <= max_l; ++l) {
        const int n_prev = gpu_ncart(l - 1);
        const int n_cur = gpu_ncart(l);
        const double* prev = d_ptrs[l - 1];
        double* cur = d_ptrs[l];
        for (int idx = 0; idx < n_cur * n_cur; ++idx) cur[idx] = 0.0;
        const auto& p_idx = ftab.parent_idx[static_cast<std::size_t>(l)];
        const auto& p_ax = ftab.parent_axis[static_cast<std::size_t>(l)];
        const auto& scol = ftab.shift_col[static_cast<std::size_t>(l - 1)];
        for (int i = 0; i < n_cur; ++i) {
            const int ax = p_ax[static_cast<std::size_t>(i)];
            const double rx = rot[0][ax], ry = rot[1][ax], rz = rot[2][ax];
            const double* srow = prev + p_idx[static_cast<std::size_t>(i)] * n_prev;
            double* drow = cur + i * n_cur;
            for (int j = 0; j < n_prev; ++j) {
                const double v = srow[j];
                const auto& sc = scol[static_cast<std::size_t>(j)];
                drow[sc[0]] += v * rx;
                drow[sc[1]] += v * ry;
                drow[sc[2]] += v * rz;
            }
        }
    }
}

// Block-cooperative 4-axis fused PH rotated-Cartesian -> global target AO transformation.
// Reuses `s_work_pool` (`>= 2,400` doubles, e.g. dead `s_vrr[4095]`!) for `d_raw` + `M_ax`.
LIBAOINT_GPU_DEVICE inline const double* block_ph_transform_4axis_scaled_device(
    const double rot[3][3],
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    double* __restrict__ s_work_pool,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int max_l = 0;
    int dims[4];
    for (int ax = 0; ax < 4; ++ax) {
        if (l_arr[ax] > max_l) max_l = l_arr[ax];
        dims[ax] = gpu_ncart(l_arr[ax]);
    }

    double* d_ptrs[7]{};
    if (threadIdx.x == 0) {
        build_d_raw_matrices_serial_device(rot, max_l, ftab, s_work_pool, d_ptrs);
    } else {
        int off = 0;
        for (int l = 1; l <= max_l; ++l) {
            const int nc = gpu_ncart(l);
            d_ptrs[l] = s_work_pool + off;
            off += nc * nc;
        }
    }
    __syncthreads();

    double* s_mat = s_work_pool + 1600;  // up to 28 * 28 = 784 doubles (<= 2384 total)
    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;
    const int bdim = static_cast<int>(blockDim.x);
    const int tid = static_cast<int>(threadIdx.x);

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        if (l <= 0) continue;
        const GpuAxisMode mode = m_arr[ax];
        const int dim_in = gpu_ncart(l);
        const int dim_out = gpu_axis_output_dim(l, mode);
        const double sc = scaled ? 1.0 : prescale;
        const double* dr = d_ptrs[l];

        // Build fused matrix `s_mat[dim_out x dim_in]` cooperatively across threads
        const int mat_elems = dim_out * dim_in;
        if (mode == GpuAxisMode::xl_cartesian ||
            (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
            for (int idx = tid; idx < mat_elems; idx += bdim) {
                s_mat[idx] = sc * dr[idx];
            }
        } else if (mode == GpuAxisMode::uniform_cartesian) {
            const double* corr = ftab.corr[l].data();
            for (int idx = tid; idx < mat_elems; idx += bdim) {
                const int row = idx / dim_in;
                s_mat[idx] = (sc * corr[row]) * dr[idx];
            }
        } else {
            const auto& csr =
                (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
            for (int idx = tid; idx < mat_elems; idx += bdim) {
                const int m_out = idx / dim_in;
                const int r_in = idx % dim_in;
                const int p0 = csr.row_ptr[m_out];
                const int p1 = csr.row_ptr[m_out + 1];
                double sum = 0.0;
                for (int p = p0; p < p1; ++p) {
                    sum = std::fma(csr.vals[p], dr[csr.cols[p] * dim_in + r_in], sum);
                }
                s_mat[idx] = sc * sum;
            }
        }
        __syncthreads();

        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        const int total_out = outer * dim_out * inner;

        for (int idx = tid; idx < total_out; idx += bdim) {
            const int in = idx % inner;
            const int tmp = idx / inner;
            const int row = tmp % dim_out;
            const int o = tmp / dim_out;
            const double* s_blk = cur + o * dim_in * inner + in;
            const double* m_row = s_mat + row * dim_in;
            double sum = 0.0;
            for (int r = 0; r < dim_in; ++r) {
                sum = std::fma(m_row[r], s_blk[r * inner], sum);
            }
            nxt[idx] = sum;
        }
        __syncthreads();

        dims[ax] = dim_out;
        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (!scaled && prescale != 1.0) {
        int tot = 1;
        for (int ax = 0; ax < 4; ++ax) tot *= dims[ax];
        for (int idx = tid; idx < tot; idx += bdim) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
}

// ---------------------------------------------------------------------------
// 1c. Pinchon-Hoggan real SO(3) Wigner-D 4-axis solid-harmonic back-rotation
//     for high-L pure PH-CYL Direct Rys (`l <= 6`, exact device mirror of
//     `src/engine/wigner_so3.cpp`).
// ---------------------------------------------------------------------------

LIBAOINT_GPU_HOST_DEVICE constexpr bool gpu_modes_all_pure_so3(
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    for (int k = 0; k < 4; ++k) {
        if (l_arr[k] > GpuWignerSo3Tables::kMaxL) return false;
        if (l_arr[k] >= 1 &&
            m_arr[k] != GpuAxisMode::pure_standard &&
            m_arr[k] != GpuAxisMode::pure_gaussian) {
            return false;
        }
    }
    return true;
}

struct GpuZyzTrig {
    double ca, sa;
    double cb, sb;
    double cg, sg;
};

LIBAOINT_GPU_HOST_DEVICE inline bool gpu_rotation_is_identity_device(
    const double rot[3][3]) noexcept
{
    return std::fabs(rot[0][0] - 1.0) <= 1.0e-15 &&
           std::fabs(rot[1][1] - 1.0) <= 1.0e-15 &&
           std::fabs(rot[2][2] - 1.0) <= 1.0e-15 &&
           std::fabs(rot[0][1]) <= 1.0e-15 && std::fabs(rot[0][2]) <= 1.0e-15 &&
           std::fabs(rot[1][0]) <= 1.0e-15 && std::fabs(rot[1][2]) <= 1.0e-15 &&
           std::fabs(rot[2][0]) <= 1.0e-15 && std::fabs(rot[2][1]) <= 1.0e-15;
}

// Trig-free, gimbal-lock-free ZYZ Euler cos/sin extraction for A = rot^T in SO(3).
LIBAOINT_GPU_HOST_DEVICE inline GpuZyzTrig extract_zyz_from_rot_device(
    const double rot[3][3]) noexcept
{
    const double a00 = rot[0][0], a01 = rot[1][0], a02 = rot[2][0];
    const double a10 = rot[0][1], a11 = rot[1][1], a12 = rot[2][1];
    const double a20 = rot[0][2], a21 = rot[1][2], a22 = rot[2][2];

    const double sb_a = std::sqrt(a02 * a02 + a12 * a12);
    const double sb_g = std::sqrt(a20 * a20 + a21 * a21);
    GpuZyzTrig z{};

    if (sb_a >= 1.0e-6 && sb_g >= 1.0e-6) {
        z.ca = a02 / sb_a;
        z.sa = a12 / sb_a;
        z.cg = -a20 / sb_g;
        z.sg = a21 / sb_g;
        z.sb = 0.5 * (sb_a + sb_g);
        const double cb2 = 1.0 - z.sb * z.sb;
        z.cb = (std::fabs(a22) <= 0.7)
                   ? a22
                   : std::copysign(std::sqrt((cb2 > 0.0) ? cb2 : 0.0), a22);
        return z;
    }

    if (a22 >= 0.0) {
        const double sum_c = a00 + a11;
        const double sum_s = a10 - a01;
        const double sum_n = std::sqrt(sum_c * sum_c + sum_s * sum_s);
        const double uc = (sum_n > 0.0) ? (sum_c / sum_n) : 1.0;
        const double us = (sum_n > 0.0) ? (sum_s / sum_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            const double cb2 = 1.0 - z.sb * z.sb;
            z.cb = std::sqrt((cb2 > 0.0) ? cb2 : 0.0);
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = 1.0;
        }
        z.cg = uc * z.ca + us * z.sa;
        z.sg = us * z.ca - uc * z.sa;
    } else {
        const double dif_c = -(a00 - a11);
        const double dif_s = -(a10 + a01);
        const double dif_n = std::sqrt(dif_c * dif_c + dif_s * dif_s);
        const double dc = (dif_n > 0.0) ? (dif_c / dif_n) : 1.0;
        const double ds = (dif_n > 0.0) ? (dif_s / dif_n) : 0.0;
        if (sb_a > 1.0e-16) {
            z.ca = a02 / sb_a;
            z.sa = a12 / sb_a;
            z.sb = 0.5 * (sb_a + sb_g);
            const double cb2 = 1.0 - z.sb * z.sb;
            z.cb = -std::sqrt((cb2 > 0.0) ? cb2 : 0.0);
        } else {
            z.ca = 1.0;
            z.sa = 0.0;
            z.sb = 0.0;
            z.cb = -1.0;
        }
        z.cg = z.ca * dc + z.sa * ds;
        z.sg = z.sa * dc - z.ca * ds;
    }
    return z;
}

// Block-cooperative Pinchon-Hoggan real SO(3) Wigner-D builder (`1 <= l <= 6`).
// Computes `D_std(alpha, beta, gamma) = R_z(alpha) J^T R_z(beta) J R_z(gamma)` into `s_D_out[np*np]`.
LIBAOINT_GPU_DEVICE inline void build_wigner_d_pinchon_hoggan_block_device(
    int l,
    const double ca_m[7], const double sa_m[7],
    const double cb_m[7], const double sb_m[7],
    const double cg_m[7], const double sg_m[7],
    const GpuWignerSo3Tables& wtab,
    double* __restrict__ s_T1,
    double* __restrict__ s_D_out) noexcept
{
    const int np = 2 * l + 1;
    const int n2 = np * np;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const double* Jd = wtab.J_dense[l];

    // 1. s_T1 = R_z(beta) * J_dense[l]
    for (int idx = tid; idx < n2; idx += bdim) {
        const int row = idx / np;
        const int col = idx % np;
        const int m = row - l;
        double v = 0.0;
        if (m == 0) {
            v = gpu_ldg(Jd + l * np + col);
        } else if (m > 0) {
            const double vp = gpu_ldg(Jd + (l + m) * np + col);
            const double vm = gpu_ldg(Jd + (l - m) * np + col);
            v = std::fma(cb_m[m], vp, -sb_m[m] * vm);
        } else {
            const int k = -m;
            const double vp = gpu_ldg(Jd + (l + k) * np + col);
            const double vm = gpu_ldg(Jd + (l - k) * np + col);
            v = std::fma(sb_m[k], vp, cb_m[k] * vm);
        }
        s_T1[idx] = v;
    }
    __syncthreads();

    // 2. s_D_out = J_dense[l]^T * s_T1 via even/odd x-parity block-diagonal subblocks
    const int ne = static_cast<int>(wtab.neven[l]);
    const int no = static_cast<int>(wtab.nodd[l]);
    const double* Je = wtab.J_even[l];
    const double* Jo = wtab.J_odd[l];
    for (int idx = tid; idx < n2; idx += bdim) {
        const int r_ord = idx / np;
        const int col = idx % np;
        if (r_ord < ne) {
            const int i = r_ord;
            const int dst_row = static_cast<int>(wtab.even_idx[l][i]);
            double acc = 0.0;
            for (int k = 0; k < ne; ++k) {
                const double jv = gpu_ldg(Je + k * ne + i);
                if (jv != 0.0) {
                    acc = std::fma(
                        jv, s_T1[static_cast<int>(wtab.even_idx[l][k]) * np + col], acc);
                }
            }
            s_D_out[dst_row * np + col] = acc;
        } else {
            const int i = r_ord - ne;
            const int dst_row = static_cast<int>(wtab.odd_idx[l][i]);
            double acc = 0.0;
            for (int k = 0; k < no; ++k) {
                const double jv = gpu_ldg(Jo + k * no + i);
                if (jv != 0.0) {
                    acc = std::fma(
                        jv, s_T1[static_cast<int>(wtab.odd_idx[l][k]) * np + col], acc);
                }
            }
            s_D_out[dst_row * np + col] = acc;
        }
    }
    __syncthreads();

    // 3. s_T1 = R_z(alpha) * s_D_out
    for (int idx = tid; idx < n2; idx += bdim) {
        const int row = idx / np;
        const int col = idx % np;
        const int m = row - l;
        double v = 0.0;
        if (m == 0) {
            v = s_D_out[idx];
        } else if (m > 0) {
            v = std::fma(ca_m[m], s_D_out[(l + m) * np + col],
                         -sa_m[m] * s_D_out[(l - m) * np + col]);
        } else {
            const int k = -m;
            v = std::fma(sa_m[k], s_D_out[(l + k) * np + col],
                         ca_m[k] * s_D_out[(l - k) * np + col]);
        }
        s_T1[idx] = v;
    }
    __syncthreads();

    // 4. s_D_out = s_T1 * R_z(gamma)
    for (int idx = tid; idx < n2; idx += bdim) {
        const int row = idx / np;
        const int col = idx % np;
        const int m = col - l;
        double v = 0.0;
        if (m == 0) {
            v = s_T1[row * np + l];
        } else if (m > 0) {
            v = std::fma(cg_m[m], s_T1[row * np + (l + m)],
                         sg_m[m] * s_T1[row * np + (l - m)]);
        } else {
            const int k = -m;
            v = std::fma(-sg_m[k], s_T1[row * np + (l + k)],
                         cg_m[k] * s_T1[row * np + (l - k)]);
        }
        s_D_out[idx] = v;
    }
    __syncthreads();
}

// Block-cooperative 4-axis Pinchon-Hoggan SO(3) Wigner-D rotation on a
// rotated-frame standard solid-harmonic tensor `[2la+1][2lb+1][2lc+1][2ld+1]`.
// Reuses `s_work_pool` (`>= 1,600` doubles, e.g. dead `sh.vrr[4095]`) with 0 B extra shared.
LIBAOINT_GPU_DEVICE inline const double* block_wigner_so3_transform_4axis_scaled_device(
    const double rot[3][3],
    int la, int lb, int lc, int ld,
    GpuAxisMode ma, GpuAxisMode mb, GpuAxisMode mc, GpuAxisMode md,
    double prescale,
    const GpuWignerSo3Tables& wtab,
    double* __restrict__ s_work_pool,
    double* __restrict__ buf0,
    double* __restrict__ buf1) noexcept
{
    const int l_arr[4] = {la, lb, lc, ld};
    const GpuAxisMode m_arr[4] = {ma, mb, mc, md};
    int dims[4];
    int max_l = 0;
    for (int ax = 0; ax < 4; ++ax) {
        dims[ax] = 2 * l_arr[ax] + 1;
        if (l_arr[ax] > max_l) max_l = l_arr[ax];
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);
    const bool is_id = gpu_rotation_is_identity_device(rot);

    // Build standard Wigner-D once per distinct angular momentum `l >= 1` in `{la..ld}`.
    double* s_T1 = s_work_pool;              // [169]
    double* s_D_pool = s_work_pool + 200;    // [6 * 169 = 1014]
    double* s_mat = s_work_pool + 1400;      // [169]
    bool built_l[7]{};
    if (!is_id && max_l >= 1) {
        const GpuZyzTrig z = extract_zyz_from_rot_device(rot);
        double ca_m[7], sa_m[7], cb_m[7], sb_m[7], cg_m[7], sg_m[7];
        ca_m[0] = 1.0; sa_m[0] = 0.0;
        cb_m[0] = 1.0; sb_m[0] = 0.0;
        cg_m[0] = 1.0; sg_m[0] = 0.0;
        for (int m = 1; m <= max_l; ++m) {
            ca_m[m] = std::fma(ca_m[m - 1], z.ca, -sa_m[m - 1] * z.sa);
            sa_m[m] = std::fma(sa_m[m - 1], z.ca, ca_m[m - 1] * z.sa);
            cb_m[m] = std::fma(cb_m[m - 1], z.cb, -sb_m[m - 1] * z.sb);
            sb_m[m] = std::fma(sb_m[m - 1], z.cb, cb_m[m - 1] * z.sb);
            cg_m[m] = std::fma(cg_m[m - 1], z.cg, -sg_m[m - 1] * z.sg);
            sg_m[m] = std::fma(sg_m[m - 1], z.cg, cg_m[m - 1] * z.sg);
        }
        for (int ax = 0; ax < 4; ++ax) {
            const int l = l_arr[ax];
            if (l <= 0 || built_l[l]) continue;
            built_l[l] = true;
            build_wigner_d_pinchon_hoggan_block_device(
                l, ca_m, sa_m, cb_m, sb_m, cg_m, sg_m,
                wtab, s_T1, s_D_pool + (l - 1) * 169);
        }
    }

    double* cur = buf0;
    double* nxt = buf1;
    bool scaled = false;

    for (int ax = 3; ax >= 0; --ax) {
        const int l = l_arr[ax];
        if (l <= 0) continue;
        const GpuAxisMode mode = m_arr[ax];
        const int np = 2 * l + 1;
        if (is_id && mode == GpuAxisMode::pure_standard) {
            continue;
        }

        int outer = 1;
        int inner = 1;
        for (int k = 0; k < ax; ++k) outer *= dims[k];
        for (int k = ax + 1; k < 4; ++k) inner *= dims[k];
        const int total_out = outer * np * inner;
        const double sc = scaled ? 1.0 : prescale;

        if (is_id) {
            // Identity rotation with `pure_gaussian` ordering: direct row permutation + scale
            for (int idx = tid; idx < total_out; idx += bdim) {
                const int in = idx % inner;
                const int tmp = idx / inner;
                const int row = tmp % np;
                const int o = tmp / np;
                const int grow = ::libaoint::engine::standard_to_gaussian_row(l, row);
                nxt[(o * np + grow) * inner + in] = sc * cur[idx];
            }
            __syncthreads();
            scaled = true;
            double* tmp = cur;
            cur = nxt;
            nxt = tmp;
            continue;
        }

        const double* s_D_std = s_D_pool + (l - 1) * 169;
        const double* m_ptr = s_D_std;
        if (sc != 1.0 || mode == GpuAxisMode::pure_gaussian) {
            const int n2 = np * np;
            for (int idx = tid; idx < n2; idx += bdim) {
                const int row = idx / np;
                const int col = idx % np;
                const int dst_row =
                    (mode == GpuAxisMode::pure_gaussian)
                        ? ::libaoint::engine::standard_to_gaussian_row(l, row)
                        : row;
                s_mat[dst_row * np + col] = sc * s_D_std[idx];
            }
            __syncthreads();
            m_ptr = s_mat;
        }

        for (int idx = tid; idx < total_out; idx += bdim) {
            const int in = idx % inner;
            const int tmp = idx / inner;
            const int row = tmp % np;
            const int o = tmp / np;
            const double* s_blk = cur + o * np * inner + in;
            const double* m_row = m_ptr + row * np;
            double sum = 0.0;
            for (int r = 0; r < np; ++r) {
                sum = std::fma(m_row[r], s_blk[r * inner], sum);
            }
            nxt[idx] = sum;
        }
        __syncthreads();

        scaled = true;
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (!scaled && prescale != 1.0) {
        const int tot = dims[0] * dims[1] * dims[2] * dims[3];
        for (int idx = tid; idx < tot; idx += bdim) {
            cur[idx] *= prescale;
        }
        __syncthreads();
    }
    return cur;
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
// 2. Host-callable utility kernel launchers (defined once in `ao_transform.cu`)
// ---------------------------------------------------------------------------

void launch_symmetrize_folded_fock_batch(
    std::size_t nplanes,
    std::size_t nbf,
    double* d_M_batch,
    const std::uint8_t* d_plane_mask_opt,
    cudaStream_t stream);

void launch_symmetrize_folded_fock(
    std::size_t nbf,
    double* d_M,
    cudaStream_t stream);

void launch_detect_device_sym_flags(
    std::size_t ndens,
    std::size_t nbf,
    const double* d_D_batch,
    std::uint8_t* d_sym_flags_out,
    cudaStream_t stream);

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
    cudaStream_t stream);

void copy_strided_cols_device(
    std::size_t rows,
    const double* d_src,
    std::size_t src_ld,
    std::size_t src_col0,
    double* d_dst,
    std::size_t dst_ld,
    std::size_t dst_col0,
    std::size_t ncols,
    cudaStream_t stream);

void slice_matrix_cols_to_device_ptr(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    double* d_dst,
    cudaStream_t stream);

void slice_matrix_cols_to_device(
    const double* src_or_d,
    bool src_is_device,
    std::size_t rows,
    std::size_t src_ld,
    std::size_t col0,
    std::size_t ncols,
    DeviceBuffer<double>& d_dst,
    cudaStream_t stream);

#endif  // defined(__CUDACC__) || defined(__CUDA__)

}  // namespace libaoint::gpu::detail
