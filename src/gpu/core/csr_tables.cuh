// SPDX-License-Identifier: Apache-2.0
//
// Bottom-layer compact CSR AO-Hermite tables (`GpuSmallAxisCsr`,
// `GpuAuxSparseEHat`, `GpuPairTopCsrT`) and host/device builders shared between
// `device_tables.cu`, `e_tilde_cache.cu`, and AO-Hermite MD kernels without
// dragging in two-body contraction headers.

#pragma once

#include "core/device_tables.cuh"
#include "core/hermite_e_1d.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace libaoint::gpu::detail {

// Compact shared-memory CSR representation of a single shell axis transform
// `xl_cartesian -> GpuAxisMode` for `0 <= l <= 4` (`dim_out <= 15`, `nnz <= 48`).
struct GpuSmallAxisCsr {
    int l = 0;
    int dim_out = 1;
    int nnz = 1;
    std::uint8_t row_ptr[16]{};
    std::uint8_t lx[48]{};
    std::uint8_t ly[48]{};
    std::uint8_t lz[48]{};
    double val[48]{};
};

// Compact shared-memory sparse 1-centre auxiliary AO-Hermite table `\hat{E}^{(l_P, mode_P)}`
// at unit `half_inv = 1` (`0 <= l_P <= 4`, `dim_out <= 15`, `nnz <= 64`).
struct GpuAuxSparseEHat {
    int l = 0;
    int dim_out = 1;
    int nnz = 1;
    int pure_top_only = 1;
    std::uint8_t row_ptr[16]{};
    std::uint8_t t1[64]{};
    std::uint8_t u1[64]{};
    std::uint8_t v1[64]{};
    std::uint8_t sigma_pow[64]{};
    double val[64]{};
};

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_NOINLINE inline void init_small_axis_csr_serial_device(
    int l,
    GpuAxisMode mode,
    const ::libaoint::detail::GpuFusedTransformTables& ftab,
    GpuSmallAxisCsr& out) noexcept
{
    out.l = l;
    if (l == 0 || mode == GpuAxisMode::xl_cartesian ||
        (l == 1 && mode == GpuAxisMode::uniform_cartesian)) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = 1.0;
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }

    if (mode == GpuAxisMode::uniform_cartesian) {
        const int nc = gpu_ncart(l);
        out.dim_out = nc;
        out.nnz = nc;
        const double* corr = ftab.corr[l].data();
        for (int r = 0; r < nc; ++r) {
            const GpuCcaComp c = gpu_cca_component(l, r);
            out.row_ptr[r] = static_cast<std::uint8_t>(r);
            out.lx[r] = c.lx;
            out.ly[r] = c.ly;
            out.lz[r] = c.lz;
            out.val[r] = corr[r];
        }
        out.row_ptr[nc] = static_cast<std::uint8_t>(nc);
        return;
    }

    const auto& csr =
        (mode == GpuAxisMode::pure_gaussian) ? ftab.csr_gauss[l] : ftab.csr_std[l];
    out.dim_out = csr.dim_out;
    out.nnz = csr.nnz;
    for (int r = 0; r <= csr.dim_out; ++r) {
        out.row_ptr[r] = static_cast<std::uint8_t>(csr.row_ptr[static_cast<std::size_t>(r)]);
    }
    for (int p = 0; p < csr.nnz; ++p) {
        const int col = csr.cols[static_cast<std::size_t>(p)];
        const GpuCcaComp c = gpu_cca_component(l, col);
        out.lx[p] = c.lx;
        out.ly[p] = c.ly;
        out.lz[p] = c.lz;
        out.val[p] = csr.vals[static_cast<std::size_t>(p)];
    }
}

LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_NOINLINE inline void init_aux_sparse_ehat_serial_device(
    const GpuSmallAxisCsr& csr,
    double* __restrict__ e1d_scratch,
    GpuAuxSparseEHat& out) noexcept
{
    const int l = csr.l;
    out.l = l;
    out.dim_out = csr.dim_out;
    build_gen_hermite_e_axis_device(l, 0, /*half_inv=*/1.0, 0.0, 0.0, e1d_scratch);

    int pos = 0;
    int top_only = 1;
    for (int a = 0; a < csr.dim_out; ++a) {
        out.row_ptr[a] = static_cast<std::uint8_t>(pos);
        const int p0 = csr.row_ptr[a];
        const int p1 = csr.row_ptr[a + 1];
        for (int ord = l; ord >= 0; ord -= 2) {
            const auto spow = static_cast<std::uint8_t>((l + ord) >> 1);
            for (int t = ord; t >= 0; --t) {
                for (int u = ord - t; u >= 0; --u) {
                    const int v = ord - t - u;
                    double sum = 0.0;
                    for (int p = p0; p < p1; ++p) {
                        const int ix = csr.lx[p];
                        const int iy = csr.ly[p];
                        const int iz = csr.lz[p];
                        if (ix < t || iy < u || iz < v) continue;
                        const double ex = e1d_scratch[gen_hermite_e_offset(ix, 0, t)];
                        const double ey = e1d_scratch[gen_hermite_e_offset(iy, 0, u)];
                        const double ez = e1d_scratch[gen_hermite_e_offset(iz, 0, v)];
                        sum = std::fma(csr.val[p] * ex, ey * ez, sum);
                    }
                    if (std::abs(sum) > 1e-14 && pos < 64) {
                        out.t1[pos] = static_cast<std::uint8_t>(t);
                        out.u1[pos] = static_cast<std::uint8_t>(u);
                        out.v1[pos] = static_cast<std::uint8_t>(v);
                        out.sigma_pow[pos] = spow;
                        out.val[pos] = sum;
                        if (ord != l) top_only = 0;
                        ++pos;
                    }
                }
            }
        }
    }
    out.row_ptr[csr.dim_out] = static_cast<std::uint8_t>(pos);
    out.nnz = pos;
    out.pure_top_only = top_only;
}

// ---------------------------------------------------------------------------
// Universal Top-Order Separation (`ord = l1 + l2`) Constant Sparse Matrix `C_top`
// For ANY 2-centre shell pair `(l1, mode1, l2, mode2)` (`0 <= l1, l2 <= 4`,
// `1 <= l_pair = l1 + l2 <= 8`), the top Hermite order `q = n_low + q_top`
// (`n_low = nherm(l_pair - 1)`, `0 <= q_top < n_top = ncart(l_pair)`) satisfies:
//   `\tilde{E}^{prim}_{n_low + q_top, ab} = (pp.pref * pp.half_inv^{l_pair}) * C_top[q_top, ab]`
// independent of primitive exponents and shell centres!
// Separating `C_top` shrinks streamed/cached `\tilde{E}` rows by 33%..75% and moves
// top-order AO transformation outside primitive contraction loops.
// ---------------------------------------------------------------------------
inline constexpr int kMaxPairTopAOs = 225;
inline constexpr int kMaxPairTopNnz = 784;
inline constexpr int kMaxMedPairTopAOs = 64;
inline constexpr int kMaxMedPairTopNnz = 448;
inline constexpr int kMaxSmallPairTopAOs = 20;
inline constexpr int kMaxSmallPairTopNnz = 32;

template <int MaxAOs, int MaxNnz>
struct GpuPairTopCsrT {
    int l_pair = 0;
    int dim12 = 1;
    int n_low = 0;
    int n_top = 1;
    int nnz = 0;
    int valid = 0;
    std::uint16_t row_ptr[MaxAOs + 1]{};  // indexed by `ab = 0 .. dim12`
    std::uint8_t q_top[MaxNnz]{};         // `0 .. n_top - 1` (`q_herm = n_low + q_top`)
    double val[MaxNnz]{};
};

using GpuPairTopCsr = GpuPairTopCsrT<kMaxPairTopAOs, kMaxPairTopNnz>;
using GpuMedPairTopCsr = GpuPairTopCsrT<kMaxMedPairTopAOs, kMaxMedPairTopNnz>;
using GpuSmallPairTopCsr = GpuPairTopCsrT<kMaxSmallPairTopAOs, kMaxSmallPairTopNnz>;

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_pair_top_csr_table_index(
    int l1, GpuAxisMode m1, int l2, GpuAxisMode m2) noexcept
{
    return (l1 * 4 + static_cast<int>(m1)) * 20 + (l2 * 4 + static_cast<int>(m2));
}

LIBAOINT_GPU_HOST_DEVICE constexpr int gpu_aux_sparse_ehat_table_index(
    int lp, GpuAxisMode mp) noexcept
{
    return lp * 4 + static_cast<int>(mp);
}

#if defined(__CUDACC__) || defined(__CUDA__)
template <int MaxAOs, int MaxNnz>
__device__ inline void load_pair_top_csr_block_device(
    const GpuMathTablesView& tables,
    int l1,
    GpuAxisMode m1,
    int l2,
    GpuAxisMode m2,
    double extra_scale,
    int tid,
    int nthreads,
    GpuPairTopCsrT<MaxAOs, MaxNnz>& s_out) noexcept
{
    const GpuPairTopCsr& g =
        tables.pair_top_csr[gpu_pair_top_csr_table_index(l1, m1, l2, m2)];
    const int dim12 = g.dim12;
    const int nnz = g.nnz;
    if (tid == 0) {
        s_out.l_pair = g.l_pair;
        s_out.dim12 = dim12;
        s_out.n_low = g.n_low;
        s_out.n_top = g.n_top;
        s_out.nnz = nnz;
        s_out.valid = (g.valid != 0 && dim12 <= MaxAOs && nnz <= MaxNnz) ? 1 : 0;
    }
    for (int i = tid; i <= dim12 && i <= MaxAOs; i += nthreads) {
        s_out.row_ptr[i] = g.row_ptr[i];
    }
    if (extra_scale == 1.0) {
        for (int i = tid; i < nnz && i < MaxNnz; i += nthreads) {
            s_out.q_top[i] = g.q_top[i];
            s_out.val[i] = gpu_ldg(&g.val[i]);
        }
    } else {
        for (int i = tid; i < nnz && i < MaxNnz; i += nthreads) {
            s_out.q_top[i] = g.q_top[i];
            s_out.val[i] = extra_scale * gpu_ldg(&g.val[i]);
        }
    }
}

__device__ inline void load_aux_sparse_ehat_block_device(
    const GpuMathTablesView& tables,
    int lp,
    GpuAxisMode mode_p,
    bool apply_parity_sign,
    int tid,
    int nthreads,
    GpuAuxSparseEHat& s_out) noexcept
{
    const GpuAuxSparseEHat& g =
        tables.aux_sparse_ehat[gpu_aux_sparse_ehat_table_index(lp, mode_p)];
    const int dim_out = g.dim_out;
    const int nnz = g.nnz;
    if (tid == 0) {
        s_out.l = g.l;
        s_out.dim_out = dim_out;
        s_out.nnz = nnz;
        s_out.pure_top_only = g.pure_top_only;
    }
    for (int i = tid; i <= dim_out && i <= 15; i += nthreads) {
        s_out.row_ptr[i] = g.row_ptr[i];
    }
    for (int e = tid; e < nnz && e < 64; e += nthreads) {
        const std::uint8_t t = g.t1[e];
        const std::uint8_t u = g.u1[e];
        const std::uint8_t v = g.v1[e];
        s_out.t1[e] = t;
        s_out.u1[e] = u;
        s_out.v1[e] = v;
        s_out.sigma_pow[e] = g.sigma_pow[e];
        double val = gpu_ldg(&g.val[e]);
        if (apply_parity_sign && (((static_cast<int>(t) + static_cast<int>(u) + static_cast<int>(v)) & 1) != 0)) {
            val = -val;
        }
        s_out.val[e] = val;
    }
}

__device__ inline void load_hermite_tuv_block_device(
    const GpuMathTablesView& tables,
    int nherm_count,
    int tid,
    int nthreads,
    std::uint8_t s_tuv[][3]) noexcept
{
    const std::uint8_t* src = tables.hermite_tuv165;
    for (int h = tid; h < nherm_count; h += nthreads) {
        s_tuv[h][0] = src[3 * h + 0];
        s_tuv[h][1] = src[3 * h + 1];
        s_tuv[h][2] = src[3 * h + 2];
    }
}
#endif

// `top_acc_scratch` must point to at least `45` (`ncart(8)`) doubles (e.g. shared memory)
// so this initializer uses `0 B` local stack!
template <int MaxAOs, int MaxNnz>
LIBAOINT_GPU_HOST_DEVICE LIBAOINT_GPU_NOINLINE inline void init_pair_top_csr_serial_device(
    const GpuSmallAxisCsr& csr1,
    const GpuSmallAxisCsr& csr2,
    double extra_scale,
    double* __restrict__ top_acc_scratch,
    GpuPairTopCsrT<MaxAOs, MaxNnz>& out) noexcept
{
    const int l_pair = csr1.l + csr2.l;
    const int dim1 = csr1.dim_out;
    const int dim2 = csr2.dim_out;
    const int dim12 = dim1 * dim2;
    out.l_pair = l_pair;
    out.dim12 = dim12;
    out.n_low = (l_pair > 0) ? gpu_num_hermite(l_pair - 1) : 0;
    out.n_top = gpu_ncart(l_pair);
    out.nnz = 0;
    out.valid = 0;

    if (l_pair <= 0 || l_pair > 8 || dim12 > MaxAOs) {
        return;
    }

    const int n_top = out.n_top;
    // Closed-form base `((u+v)*(u+v+1))/2 + v` for `t + u + v == l_pair`
    // equals `gpu_hermite_index(t, u, v) - n_low`!
    int pos = 0;
    for (int a = 0; a < dim1; ++a) {
        const int p1_beg = csr1.row_ptr[a];
        const int p1_end = csr1.row_ptr[a + 1];
        for (int b = 0; b < dim2; ++b) {
            const int ab = a * dim2 + b;
            out.row_ptr[ab] = static_cast<std::uint16_t>(pos);
            for (int qt = 0; qt < n_top; ++qt) {
                top_acc_scratch[qt] = 0.0;
            }
            const int p2_beg = csr2.row_ptr[b];
            const int p2_end = csr2.row_ptr[b + 1];
            for (int p1 = p1_beg; p1 < p1_end; ++p1) {
                const int iy = csr1.ly[p1];
                const int iz = csr1.lz[p1];
                const double v1 = csr1.val[p1];
                for (int p2 = p2_beg; p2 < p2_end; ++p2) {
                    const int u = iy + static_cast<int>(csr2.ly[p2]);
                    const int v = iz + static_cast<int>(csr2.lz[p2]);
                    const int qt = ((u + v) * (u + v + 1)) / 2 + v;
                    top_acc_scratch[qt] = std::fma(v1, csr2.val[p2], top_acc_scratch[qt]);
                }
            }
            for (int qt = 0; qt < n_top; ++qt) {
                const double cv = top_acc_scratch[qt];
                if (std::abs(cv) > 1e-15) {
                    if (pos >= MaxNnz) {
                        out.nnz = 0;
                        out.valid = 0;
                        return;
                    }
                    out.q_top[pos] = static_cast<std::uint8_t>(qt);
                    out.val[pos] = extra_scale * cv;
                    ++pos;
                }
            }
        }
    }
    out.row_ptr[dim12] = static_cast<std::uint16_t>(pos);
    out.nnz = pos;
    out.valid = 1;
}

}  // namespace libaoint::gpu::detail
